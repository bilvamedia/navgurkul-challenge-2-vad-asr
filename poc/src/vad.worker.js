/*
 * Silero VAD v5 in a dedicated Web Worker.
 * Runtime: ONNX Runtime Web (WASM EP, single thread -> works without COOP/COEP).
 * Model inputs (verified against silero_vad.onnx v5): input [1,512] f32,
 * state [2,1,128] f32, sr [] i64. Outputs: output [1,1] f32, stateN [2,1,128].
 * Licence of model/runtime: MIT.
 */
let session = null;
let state = null;
let context = null;
let srTensor = null;
let inputName = "input";
let stateName = "state";
let srName = "sr";
let lastMs = 0;

function resetState() {
  state = new Float32Array(2 * 128);
  context = new Float32Array(64); // Silero keeps the last 64 samples as context
}

self.onmessage = async (e) => {
  const msg = e.data;

  if (msg.type === "init") {
    try {
      const t0 = performance.now();
      importScripts(msg.ortUrl); // classic worker
      self.ort.env.wasm.numThreads = msg.numThreads || 1;
      self.ort.env.wasm.simd = true;
      self.ort.env.wasm.wasmPaths = msg.wasmPaths;
      const buf = await (await fetch(msg.modelUrl)).arrayBuffer();
      session = await self.ort.InferenceSession.create(buf, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      inputName = session.inputNames[0];
      stateName = session.inputNames[1];
      srName = session.inputNames[2];
      srTensor = new self.ort.Tensor("int64", BigInt64Array.from([16000n]), []);
      resetState();
      // warm-up (first run allocates kernels and JIT pages)
      const w0 = performance.now();
      await runFrame(new Float32Array(512));
      const warmMs = performance.now() - w0;
      resetState();
      self.postMessage({
        type: "ready",
        initMs: performance.now() - t0,
        warmMs,
        inputs: session.inputNames,
        outputs: session.outputNames,
      });
    } catch (err) {
      self.postMessage({ type: "error", stage: "init", message: String(err && err.stack || err) });
    }
    return;
  }

  if (msg.type === "frame") {
    if (!session) {
      self.postMessage({ type: "error", stage: "frame", id: msg.id, message: "VAD session not initialised" });
      return;
    }
    try {
      const t0 = performance.now();
      const prob = await runFrame(msg.data);
      lastMs = performance.now() - t0;
      self.postMessage({ type: "prob", id: msg.id, prob, ms: lastMs, state: state.slice(0, 4) });
    } catch (err) {
      self.postMessage({ type: "error", stage: "frame", id: msg.id, message: String(err && err.stack || err) });
    }
    return;
  }

  if (msg.type === "reset") {
    resetState();
    self.postMessage({ type: "reset-ok", id: msg.id });
  }
};

async function runFrame(frame) {
  // Model input is [1, 576] = 64-sample context + 512 new samples (v5/v6 contract)
  const inputData = new Float32Array(64 + frame.length);
  inputData.set(context, 0);
  inputData.set(frame, 64);
  const input = new self.ort.Tensor("float32", inputData, [1, inputData.length]);
  const st = new self.ort.Tensor("float32", state, [2, 1, 128]);
  const feeds = {};
  feeds[inputName] = input;
  feeds[stateName] = st;
  feeds[srName] = srTensor;
  const out = await session.run(feeds);
  const prob = out.output.data[0];
  state = new Float32Array(out.stateN.data); // copy out of ORT-owned memory
  context = inputData.slice(inputData.length - 64);
  return prob;
}
