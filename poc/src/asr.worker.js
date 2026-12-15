/*
 * On-device ASR worker: Whisper (tiny.en) via Transformers.js v3.
 * Runs entirely in the browser (WASM EP by default, WebGPU opt-in).
 * No audio leaves the device. Runtime, ORT WASM and weights are vendored
 * under ../models/whisper/ (allowRemoteModels = false), so no network access
 * is needed beyond the local static server.
 */
import { pipeline, env } from "../models/whisper/transformers.min.js";

let asr = null;
let modelId = "whisper-tiny.en";

self.onmessage = async (e) => {
  const msg = e.data;

  if (msg.type === "init") {
    try {
      const t0 = performance.now();
      modelId = msg.modelId || modelId;
      env.allowRemoteModels = false;
      env.allowLocalModels = true;
      env.localModelPath = new URL("../models/whisper/", import.meta.url).href;
      env.useBrowserCache = true;
      // Single-thread WASM keeps the PoC working without cross-origin isolation.
      if (env.backends && env.backends.onnx && env.backends.onnx.wasm) {
        env.backends.onnx.wasm.numThreads = msg.numThreads || 1;
        env.backends.onnx.wasm.wasmPaths = new URL("../models/whisper/", import.meta.url).href;
      }
      asr = await pipeline("automatic-speech-recognition", modelId, {
        dtype: msg.dtype || { encoder_model: "q8", decoder_model_merged: "q8" },
        device: msg.device || "wasm",
        progress_callback: (p) => {
          if (p && p.status === "progress" && p.file) {
            self.postMessage({ type: "progress", file: p.file, loaded: p.loaded, total: p.total });
          }
        },
      });
      self.postMessage({ type: "ready", initMs: performance.now() - t0, modelId, device: msg.device || "wasm" });
    } catch (err) {
      self.postMessage({ type: "error", stage: "init", message: String(err && err.stack || err) });
    }
    return;
  }

  if (msg.type === "transcribe") {
    if (!asr) {
      self.postMessage({ type: "error", stage: "transcribe", id: msg.id, message: "ASR not initialised" });
      return;
    }
    try {
      const t0 = performance.now();
      const englishOnly = /\.en(\b|$)/.test(modelId);
      const opts = {
        chunk_length_s: 30,
        stride_length_s: 5,
        return_timestamps: false,
      };
      // English-only checkpoints reject language/task overrides.
      if (!englishOnly) {
        opts.language = "en";
        opts.task = "transcribe";
      }
      const out = await asr(msg.audio, opts);
      const ms = performance.now() - t0;
      self.postMessage({
        type: "result",
        id: msg.id,
        text: (out && out.text ? out.text : "").trim(),
        ms,
        audioSeconds: msg.audio.length / 16000,
      });
    } catch (err) {
      self.postMessage({ type: "error", stage: "transcribe", id: msg.id, message: String(err && err.stack || err) });
    }
  }
};
