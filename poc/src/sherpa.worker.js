/*
 * Streaming ASR worker: sherpa-onnx (WASM SIMD) + streaming zipformer transducer.
 *
 * Assets (vendored under models/sherpa/, from the official v1.13.7 bundle
 * sherpa-onnx-wasm-simd-v1.13.7-en-asr-zipformer):
 *   sherpa-onnx-asr.js             JS API (createOnlineRecognizer)
 *   sherpa-onnx-wasm-main-asr.js   Emscripten glue
 *   sherpa-onnx-wasm-main-asr.wasm
 *   sherpa-onnx-wasm-main-asr.data  MEMFS image: encoder.onnx (int8),
 *                                   decoder.onnx, joiner.onnx, tokens.txt
 *
 * Model: sherpa-onnx-streaming-zipformer-en-2023-06-21 (LibriSpeech + GigaSpeech),
 * int8 encoder. Licence: Apache-2.0 (sherpa-onnx); model cards on the release page.
 *
 * Classic worker. Messages:
 *   init          { baseUrl, apiUrl, glueUrl, numThreads? } -> ready { initMs, ... }
 *   reset         {} -> reset-ok
 *   feed          { samples: Float32Array @16k, sampleRate } -> result { text, ms, decodeCalls }
 *   finish        {} -> result { text, ms }   (drain pending chunks, final text)
 *
 * No audio leaves the device. Model bytes are loaded from the same origin.
 */
let recognizer = null;
let stream = null;
let moduleReady = null;

function wasmMemoryBytes() {
  try {
    const m = self.Module;
    if (!m) return null;
    const buf = (m.HEAPU8 && m.HEAPU8.buffer) || (m.HEAP8 && m.HEAP8.buffer);
    return buf ? buf.byteLength : null;
  } catch { return null; }
}

self.onmessage = async (e) => {
  const msg = e.data;

  if (msg.type === "mem") {
    self.postMessage({ id: msg.id, type: "mem-ok", wasmMemoryBytes: wasmMemoryBytes() });
    return;
  }

  if (msg.type === "init") {
    try {
      const t0 = performance.now();
      importScripts(msg.apiUrl); // defines OnlineRecognizer / createOnlineRecognizer

      let resolveReady;
      const readyP = new Promise((res) => { resolveReady = res; });
      const base = msg.baseUrl.endsWith("/") ? msg.baseUrl : msg.baseUrl + "/";

      self.Module = {
        locateFile: (path) => new URL(path, base).href,
        setStatus: (s) => {
          if (s) self.postMessage({ type: "status", status: String(s) });
        },
        onRuntimeInitialized: () => resolveReady(),
      };

      const tGlue = performance.now();
      importScripts(msg.glueUrl); // wasm + .data are fetched relative to locateFile
      await readyP;

      const cfg = {
        featConfig: { sampleRate: 16000, featureDim: 80 },
        modelConfig: {
          transducer: {
            encoder: "./encoder.onnx",
            decoder: "./decoder.onnx",
            joiner: "./joiner.onnx",
          },
          paraformer: { encoder: "", decoder: "" },
          zipformer2Ctc: { model: "" },
          nemoCtc: { model: "" },
          toneCtc: { model: "" },
          tokens: "./tokens.txt",
          numThreads: msg.numThreads || 1,
          provider: "cpu",
          debug: 0,
          modelType: "",
          modelingUnit: "cjkchar",
          bpeVocab: "",
        },
        decodingMethod: "greedy_search",
        maxActivePaths: 4,
        enableEndpoint: 1,
        rule1MinTrailingSilence: 2.4,
        rule2MinTrailingSilence: 1.2,
        rule3MinUtteranceLength: 20,
        hotwordsFile: "",
        hotwordsScore: 1.5,
        ctcFstDecoderConfig: { graph: "", maxActive: 3000 },
        ruleFsts: "",
        ruleFars: "",
      };

      const tRec = performance.now();
      recognizer = createOnlineRecognizer(Module, cfg);
      stream = recognizer.createStream();
      self.postMessage({
        type: "ready",
        initMs: performance.now() - t0,
        glueAndDataMs: tRec - tGlue,
        recognizerMs: performance.now() - tRec,
        wasmMemoryBytes: wasmMemoryBytes(),
      });
    } catch (err) {
      self.postMessage({ type: "error", stage: "init", message: String((err && err.stack) || err) });
    }
    return;
  }

  if (msg.type === "reset") {
    try {
      if (recognizer && stream) recognizer.reset(stream);
      self.postMessage({ type: "reset-ok", id: msg.id });
    } catch (err) {
      self.postMessage({ type: "error", stage: "reset", id: msg.id, message: String(err) });
    }
    return;
  }

  if (msg.type === "feed") {
    try {
      const t0 = performance.now();
      stream.acceptWaveform(msg.sampleRate || 16000, msg.samples);
      let decodeCalls = 0;
      while (recognizer.isReady(stream)) {
        recognizer.decode(stream);
        decodeCalls += 1;
      }
      const res = recognizer.getResult(stream);
      self.postMessage({
        type: "result",
        id: msg.id,
        text: (res && res.text ? res.text : "").trim(),
        ms: performance.now() - t0,
        decodeCalls,
      });
    } catch (err) {
      self.postMessage({ type: "error", stage: "feed", id: msg.id, message: String(err) });
    }
    return;
  }

  if (msg.type === "finish") {
    try {
      const t0 = performance.now();
      let decodeCalls = 0;
      while (recognizer.isReady(stream)) {
        recognizer.decode(stream);
        decodeCalls += 1;
      }
      const res = recognizer.getResult(stream);
      self.postMessage({
        type: "result",
        id: msg.id,
        text: (res && res.text ? res.text : "").trim(),
        ms: performance.now() - t0,
        decodeCalls,
        final: true,
      });
    } catch (err) {
      self.postMessage({ type: "error", stage: "finish", id: msg.id, message: String(err) });
    }
    return;
  }
};
