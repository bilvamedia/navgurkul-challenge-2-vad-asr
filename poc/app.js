/*
 * Client-side VAD + ASR demo.
 * Mic -> AudioWorklet (16 kHz) -> 512-sample frames -> Silero VAD worker
 *     -> state machine (pre-roll, hysteresis, endpoint) -> ASR worker -> UI.
 * All inference and all assets stay local: ONNX Runtime, Silero VAD, the
 * sherpa-onnx bundle and Whisper are vendored under ./models/ — the page makes
 * zero external network requests and runs fully offline.
 */
import { VadEngine, percentile, FRAME_MS } from "./src/vad-engine.js";

const ORT_URL = new URL("./models/ort/ort.min.js", import.meta.url).href;
const ORT_WASM = new URL("./models/ort/", import.meta.url).href;
const VAD_MODEL = new URL("./models/silero_vad.onnx", import.meta.url).href; // absolute URL
const SHERPA_BASE = new URL("./models/sherpa/", import.meta.url).href;
const SHERPA_API = new URL("./models/sherpa/sherpa-onnx-asr.js", import.meta.url).href;
const SHERPA_GLUE = new URL("./models/sherpa/sherpa-onnx-wasm-main-asr.js", import.meta.url).href;

const $ = (id) => document.getElementById(id);
const ui = {
  start: $("btnStart"), stop: $("btnStop"), file: $("file"), state: $("state"),
  pbar: $("pbar"), pval: $("pval"), vadCost: $("vadCost"), err: $("err"),
  turns: $("turns"), stats: $("stats"), env: $("env"), speak: $("btnSpeak"),
  clear: $("btnClear"), device: $("device"), asrOn: $("asrOn"), barge: $("barge"),
  engine: $("engine"), live: $("live"),
};

const cfg = () => ({
  threshold: Number($("threshold").value),
  minSilenceMs: Number($("minSilence").value),
  minSpeechMs: Number($("minSpeech").value),
  prerollMs: Number($("preroll").value),
  maxUtteranceMs: Number($("maxUtt").value) * 1000,
});

let session = 0;
let engine = new VadEngine(cfg());
let vadWorker = null, asrWorker = null;
let vadReady = false, asrReady = false, asrLoading = false;
let asrEngine = null; // "stream" (sherpa zipformer) or "whisper" when asrReady
let audioCtx = null, stream = null, workletNode = null;
let frameQueue = [], draining = false, droppedFrames = 0;
let lastVoicedWall = 0, lastSessionReset = performance.now();
let turns = [];
const metrics = { vadFrame: [], endpoint: [], asr: [], e2e: [], onset: [], firstPartial: [] };
// Rolling window of recent VAD frames (1 s) so the streaming ASR can be fed
// the pre-roll + confirmation frames when speech-start fires.
const recentFrames = [];
let lastFrameAudioTs = 0;
let lastFrameWallTs = 0; // performance.now() when that frame was captured (not when it was processed)
let sherpaUtter = null; // streaming-ASR state for the current utterance, null when idle
let captureWanted = false; // user intends the mic to be live (survives visibility pause/resume)
let pausedForVisibility = false;
let lastVadReset = performance.now();

/* ---------------- fault injection (test hook, inert without ?fault=) ----------------
 * ?fault=modelload  first two ASR init attempts fail, the third succeeds (retry ladder)
 * ?fault=oom        first streaming finish throws a RangeError (OOM recovery, maxUtt halved)
 * ?fault=timeout    first streaming finish stalls past withTimeout (TIMEOUT recovery)
 * ?fault=crash      first streaming finish gets a worker error event (WORKER_CRASH recovery)
 * Injected events are appended to window.__faultLog for the test runner.
 */
const FAULT = new URLSearchParams(location.search).get("fault") || "";
const faultsLeft = {
  modelload: FAULT === "modelload" ? 2 : 0,
  oom: FAULT === "oom" ? 1 : 0,
  timeout: FAULT === "timeout" ? 1 : 0,
  crash: FAULT === "crash" ? 1 : 0,
};
const faultLog = [];
window.__faultLog = faultLog;
function faultPoint(name) {
  if (!faultsLeft[name]) return false;
  faultsLeft[name] -= 1;
  faultLog.push({ fault: name, atMs: Math.round(performance.now()) });
  console.warn("[fault] injected:", name);
  return true;
}

/* ---------------- worker plumbing ---------------- */
function makeWorker(url, type = "classic") {
  const w = new Worker(url, { type });
  const pending = new Map();
  let seq = 0;
  // init replies are id-less ("ready" / fatal "error"): settle the pending init
  // __call too, otherwise it dangles until the worker dies and rejects unhandled.
  const settlePending = (type, value) => {
    for (const [id, p] of pending) {
      if (p.type === type) { pending.delete(id); p.resolve(value); }
    }
  };
  w.addEventListener("message", (e) => {
    const m = e.data;
    if (m.id !== undefined && pending.has(m.id)) {
      const { resolve, reject } = pending.get(m.id);
      pending.delete(m.id);
      if (m.type === "error") {
        const err = new Error(`${m.stage || "worker"}: ${m.message}`);
        err.code = m.code || "ASR_ERROR";
        reject(err);
      } else resolve(m);
    } else if (m.type === "ready") {
      settlePending("init", m);
      w.dispatchEvent(new CustomEvent("ready", { detail: m }));
    } else if (m.type === "progress") w.dispatchEvent(new CustomEvent("progress", { detail: m }));
    else if (m.type === "status") w.dispatchEvent(new CustomEvent("status", { detail: m }));
    else if (m.type === "error") {
      // id-less error (e.g. a failed init): surface to `once()` waiters
      settlePending("init", m);
      w.dispatchEvent(new CustomEvent("fatal", { detail: m }));
      fail((m.stage || "worker") + ": " + m.message, m.code || "WORKER_ERROR");
    }
  });
  w.addEventListener("error", (ev) => {
    console.warn("[worker] error event:", ev.message || "(no message)", "pending:", [...pending.values()].map((p) => p.type).join(",") || "none");
    const err = new Error("WORKER_CRASH: " + (ev.message || "worker error"));
    err.code = "WORKER_CRASH";
    for (const { reject } of pending.values()) reject(err);
    pending.clear();
  });
  w.__call = (msg, transfer = []) => new Promise((res, rej) => {
    const id = ++seq;
    pending.set(id, { resolve: res, reject: rej, type: msg.type });
    w.postMessage({ ...msg, id }, transfer);
  });
  return w;
}

function once(target, name, ms, label) {
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      clearTimeout(timer);
      target.removeEventListener(name, onReady);
      target.removeEventListener("fatal", onFatal);
    };
    const onReady = (e) => { cleanup(); resolve(e.detail); };
    const onFatal = (e) => {
      cleanup();
      const d = (e && e.detail) || {};
      reject(new Error(`${label}: ${d.message || "worker reported an error"}`));
    };
    const timer = setTimeout(() => {
      cleanup();
      const err = new Error(label + " timed out");
      err.code = "TIMEOUT";
      reject(err);
    }, ms);
    target.addEventListener(name, onReady, { once: true });
    target.addEventListener("fatal", onFatal, { once: true });
  });
}

async function initVad() {
  vadWorker = makeWorker("./src/vad.worker.js");
  const ready = once(vadWorker, "ready", 90000, "VAD init");
  vadWorker.__call({ type: "init", ortUrl: ORT_URL, wasmPaths: ORT_WASM, modelUrl: VAD_MODEL, numThreads: 1 });
  const r = await ready;
  vadReady = true;
  console.info("[vad] init", r.initMs.toFixed(0), "ms, warm", r.warmMs.toFixed(1), "ms");
}

const sleepMs = (ms) => new Promise((r) => setTimeout(r, ms));

let asrInitPromise = null;

async function initAsrOnce(want) {
  if (faultPoint("modelload")) throw new Error("FAULT injected: ASR init failure");
  if (asrWorker) { try { asrWorker.terminate(); } catch {} }
  asrWorker = null; asrReady = false; asrEngine = null; sherpaUtter = null;
  if (want === "stream") {
    asrWorker = makeWorker("./src/sherpa.worker.js");
    asrWorker.addEventListener("status", (e) => { ui.state.title = "loading ASR: " + e.detail.status; });
    const ready = once(asrWorker, "ready", 300000, "ASR init");
    asrWorker.__call({ type: "init", baseUrl: SHERPA_BASE, apiUrl: SHERPA_API, glueUrl: SHERPA_GLUE, numThreads: 1 });
    const r = await ready;
    console.info("[asr:stream] ready in", r.initMs.toFixed(0), "ms (glue+data", r.glueAndDataMs.toFixed(0), "ms)");
    asrWasmMemoryBytes = r.wasmMemoryBytes ?? null;
  } else {
    asrWorker = makeWorker("./src/asr.worker.js", "module");
    asrWorker.addEventListener("progress", (e) => {
      const p = e.detail;
      if (p.total && p.file) ui.state.title = `${p.file}: ${Math.round(100 * p.loaded / p.total)}%`;
    });
    const ready = once(asrWorker, "ready", 300000, "ASR init");
    asrWorker.__call({ type: "init", device: ui.device.value, numThreads: 1 });
    const r = await ready;
    console.info("[asr] ready in", r.initMs.toFixed(0), "ms");
  }
}

// MODEL_LOAD retry ladder (TDD §6.1): 3 attempts, backoff 0.5 s then 2 s.
function initAsr() {
  if (ui.asrOn.value === "0") return Promise.resolve();
  const want = ui.engine.value;
  if (asrReady && asrEngine === want) return Promise.resolve();
  if (asrInitPromise) return asrInitPromise;
  asrInitPromise = (async () => {
    asrLoading = true;
    let ok = false, lastErr = null;
    const backoff = [500, 2000];
    for (let attempt = 1; attempt <= 3 && !ok; attempt++) {
      try {
        await initAsrOnce(want);
        ok = true;
        if (attempt > 1) console.info("[asr] init succeeded on attempt", attempt);
      } catch (e) {
        lastErr = e;
        console.warn(`[asr] init attempt ${attempt}/3 failed:`, e.message);
        if (asrWorker) { try { asrWorker.terminate(); } catch {} asrWorker = null; }
        if (attempt < 3) await sleepMs(backoff[attempt - 1]);
      }
    }
    asrLoading = false;
    asrInitPromise = null;
    if (!ok) {
      const err = new Error("MODEL_LOAD: " + (lastErr ? lastErr.message : "ASR init failed"));
      err.code = "MODEL_LOAD";
      throw err;
    }
    asrReady = true;
    asrEngine = want;
  })();
  return asrInitPromise;
}

let asrWasmMemoryBytes = null;
let asrRecovering = false;

function classifyAsrError(e) {
  if (e && e.code) return e.code;
  const s = String((e && e.message) || e);
  if (/memory|RangeError|OOM|out of bounds|abort|crash/i.test(s)) return "OOM";
  return "ASR_ERROR";
}

// Restart the ASR worker after an OOM / timeout / crash (TDD §6.1). On OOM the
// max-utterance cap is halved to shrink the next buffer.
function recoverAsr(code, e) {
  console.warn(`[asr] recovery (${code}):`, (e && e.message) || e);
  if (asrRecovering) return;
  asrRecovering = true;
  asrReady = false; asrEngine = null; sherpaUtter = null;
  if (asrWorker) { try { asrWorker.terminate(); } catch {} asrWorker = null; }
  if (code === "OOM") {
    const el = $("maxUtt");
    el.value = String(Math.max(5, Math.floor(Number(el.value) / 2)));
  }
  ui.err.hidden = false;
  ui.err.textContent = `[${code}] ASR worker reset — restarting${code === "OOM" ? " (max utterance halved)" : ""}…`;
  setTimeout(async () => {
    try {
      await initAsr();
      ui.err.hidden = true;
      console.info("[asr] recovered");
    } catch (err) {
      fail(err.message, err.code || "MODEL_LOAD");
    } finally {
      asrRecovering = false;
    }
  }, 300);
}

function withTimeout(p, ms, label) {
  let t;
  const timeout = new Promise((_, rej) => {
    t = setTimeout(() => {
      const e = new Error(`${label} timed out after ${ms} ms`);
      e.code = "TIMEOUT";
      rej(e);
    }, ms);
  });
  return Promise.race([p, timeout]).finally(() => clearTimeout(t));
}

const streamMode = () => asrReady && asrEngine === "stream";

/* ---------------- streaming ASR (sherpa-onnx zipformer) ---------------- */
async function sherpaFeed(data) {
  if (!sherpaUtter || !asrWorker) return;
  try {
    const r = await asrWorker.__call({ type: "feed", samples: data, sampleRate: 16000 });
    if (!sherpaUtter) return;
    sherpaUtter.decodeMs += r.ms || 0;
    sherpaUtter.frames += 1;
    if (r.text && r.text !== sherpaUtter.lastText) {
      if (sherpaUtter.firstPartialMs == null) {
        sherpaUtter.firstPartialMs = Math.max(0, performance.now() - sherpaUtter.startWall);
      }
      sherpaUtter.lastText = r.text;
      ui.live.textContent = r.text;
    }
  } catch (e) {
    console.warn("streaming ASR feed failed:", e.message);
    const code = classifyAsrError(e);
    if (code !== "TIMEOUT") recoverAsr(code, e);
  }
}

async function sherpaStart(ev, tFrameMs, tFrameWallMs) {
  // Anchor the utterance's first voiced frame in wall-clock time using the
  // capture timestamp of the confirming frame — NOT performance.now() at
  // process time, which includes queue/processing lag and inflates the value
  // when the main thread was busy (e.g. while feeding pre-roll).
  const frameWall = tFrameWallMs ?? performance.now();
  const startWall = frameWall - Math.max(0, tFrameMs - ev.audioTs);
  sherpaUtter = { startWall, startAudioTs: ev.audioTs, firstPartialMs: null, lastText: "", decodeMs: 0, frames: 0 };
  ui.live.textContent = "";
  if (!asrWorker) return;
  try { await asrWorker.__call({ type: "reset" }); } catch {}
  const firstTs = ev.audioTs - (ev.preRollFrames || 0) * FRAME_MS;
  for (const r of recentFrames) {
    if (r.audioTs >= firstTs) sherpaFeed(r.data); // posted, not awaited: worker preserves order
  }
}

async function sherpaFinish() {
  const u = sherpaUtter;
  if (!u || !asrWorker) { sherpaUtter = null; ui.live.textContent = ""; return { text: "", decodeMs: 0, firstPartialMs: null }; }
  let text = u.lastText, extra = 0, error = null;
  try {
    if (faultPoint("oom")) throw new RangeError("FAULT injected: out of bounds");
    if (faultPoint("timeout")) await withTimeout(new Promise(() => {}), 1500, "ASR finish (fault)");
    if (faultPoint("crash")) {
      const p = asrWorker.__call({ type: "finish" });
      p.catch(() => {}); // avoid an unhandled rejection between event dispatch and await
      asrWorker.dispatchEvent(new ErrorEvent("error", { message: "FAULT injected: worker crash" }));
      await p;
    }
    // All feed messages were posted before this, so the worker processes them
    // first; the finish result contains the full utterance transcript.
    const r = await withTimeout(asrWorker.__call({ type: "finish" }), 8000, "ASR finish");
    extra = r.ms || 0;
    if (r.text) text = r.text;
    await asrWorker.__call({ type: "reset" });
  } catch (e) {
    error = e;
    console.warn("streaming ASR finish failed:", e.message);
  } finally {
    sherpaUtter = null;
    ui.live.textContent = "";
  }
  return { text, decodeMs: u.decodeMs + extra, firstPartialMs: u.firstPartialMs, error };
}

/* ---------------- UI helpers ---------------- */
function fail(msg, code) {
  ui.err.hidden = false;
  ui.err.textContent = code ? `[${code}] ${msg}` : msg;
  console.error(code ? `[${code}] ${msg}` : msg);
  setState("IDLE");
}

function setState(s) {
  ui.state.textContent = s;
  ui.state.className = "pill " + (s === "IDLE" || s === "PAUSED" ? "idle" : s === "RECOGNISING" ? "proc" : "speech");
}

function addTurn(rec) {
  turns.unshift(rec);
  if (turns.length > 50) turns.pop();
  ui.turns.innerHTML = turns.map((t) => `
    <div class="turn">
      <div class="txt">${t.text ? escapeHtml(t.text) : "<span class='dim'>(no transcript)</span>"}</div>
      <div class="meta">${t.durationMs.toFixed(0)} ms audio · VAD ${t.vadMs.toFixed(2)} ms/frame ·
        ASR ${t.asrMs ? t.asrMs.toFixed(0) + " ms" : "off"}${t.firstPartialMs != null ? " · first partial " + t.firstPartialMs.toFixed(0) + " ms" : ""} ·
        end-to-end ${t.e2eMs ? t.e2eMs.toFixed(0) + " ms" : "—"} ·
        ${t.mode}${t.bargeIn ? " · barge-in" : ""}</div>
    </div>`).join("");
}

const escapeHtml = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function renderStats() {
  const rows = [
    ["VAD frame cost (ms)", metrics.vadFrame],
    ["Onset detect (ms)", metrics.onset],
    ["First partial (ms)", metrics.firstPartial],
    ["Endpoint after last voiced (ms)", metrics.endpoint],
    ["ASR (ms)", metrics.asr],
    ["End-to-end (ms)", metrics.e2e],
  ];
  ui.stats.tBodies[0].innerHTML = rows.map(([name, arr]) => {
    const n = arr.length;
    const p50 = n ? percentile(arr, 50).toFixed(n > 0 && arr[0] < 10 ? 2 : 0) : "—";
    const p95 = n ? percentile(arr, 95).toFixed(n > 0 && arr[0] < 10 ? 2 : 0) : "—";
    return `<tr><td>${name}</td><td>${p50}</td><td>${p95}</td><td>${n}</td></tr>`;
  }).join("");
}

/* ---------------- frame handling ---------------- */
async function drainQueue() {
  if (draining) return;
  draining = true;
  const mySession = session;
  while (frameQueue.length) {
    const f = frameQueue.shift();
    if (!vadReady || mySession !== session) continue;
    let m;
    try {
      m = await vadWorker.__call({ type: "frame", data: f.data });
    } catch (e) {
      fail("VAD frame failed: " + e.message, classifyAsrError(e) === "OOM" ? "OOM" : "VAD_ERROR");
      break;
    }
    metrics.vadFrame.push(m.ms);
    // DOM updates are throttled: per-frame layout work competes with VAD on the main thread.
    const tNow = performance.now();
    if (tNow - lastUiPaint > 80) {
      lastUiPaint = tNow;
      ui.vadCost.textContent = m.ms.toFixed(2) + " ms/frame";
      ui.pbar.style.width = Math.round(m.prob * 100) + "%";
      ui.pval.textContent = m.prob.toFixed(2);
    }

    lastFrameAudioTs = f.audioTs;
    lastFrameWallTs = f.wallTs ?? performance.now();
    recentFrames.push({ data: f.data, audioTs: f.audioTs });
    if (recentFrames.length > 32) recentFrames.shift();
    const evs = engine.pushFrame(f.data, m.prob, f.audioTs);
    let started = false, ended = false;
    for (const ev of evs) {
      if (ev.type === "speech-start") started = true;
      if (ev.type === "utterance-end") ended = true;
      await handleEvent(ev, m, mySession);
    }
    // Feed the streaming decoder without awaiting: the worker processes
    // postMessage FIFO, so ordering is preserved while the VAD frame pump stays
    // independent of decode time (decode RTF ~0.2, well below real time).
    if (!started && !ended && sherpaUtter) sherpaFeed(f.data);
  }
  draining = false;
}

async function handleEvent(ev, m, mySession) {
  if (mySession !== session) return;

  if (ev.type === "speech-start") {
    setState("SPEECH");
    metrics.onset.push(m.ms + FRAME_MS * engine.cfg.confirmFrames);
    if (ui.barge.value === "1" && window.speechSynthesis && speechSynthesis.speaking) {
      speechSynthesis.cancel();
      lastBargeIn = true;
    }
    console.info("[vad] speech-start", ev.audioTs.toFixed(0), "ms");
    if (streamMode()) await sherpaStart(ev, lastFrameAudioTs, lastFrameWallTs);
  }

  if (ev.type === "speech-active") setState("SPEECH");

  if (ev.type === "utterance-end") {
    lastVoicedWall = performance.now() - ev.trailingSilenceMs;
    metrics.endpoint.push(ev.trailingSilenceMs + m.ms);
    setState("RECOGNISING");
    const rec = {
      text: "", durationMs: ev.durationMs, vadMs: m.ms, asrMs: 0,
      e2eMs: 0, mode: sourceMode, bargeIn: lastBargeIn,
    };
    lastBargeIn = false;
    if (streamMode()) {
      const s = await sherpaFinish();
      if (mySession !== session) return;
      rec.text = s.text;
      rec.asrMs = s.decodeMs;
      rec.firstPartialMs = s.firstPartialMs;
      rec.e2eMs = performance.now() - lastVoicedWall;
      if (s.firstPartialMs != null) metrics.firstPartial.push(s.firstPartialMs);
      metrics.asr.push(s.decodeMs);
      metrics.e2e.push(rec.e2eMs);
      rec.mode += ":stream";
      if (s.error) {
        const code = classifyAsrError(s.error);
        rec.text = rec.text ? rec.text + " (ASR finished with error)" : `(ASR error [${code}] — no transcript)`;
        recoverAsr(code, s.error);
      }
    } else if (ui.asrOn.value === "1" && asrReady) {
      try {
        const r = await withTimeout(asrWorker.__call({ type: "transcribe", audio: ev.audio.slice(0) }, []), 20000, "ASR transcribe");
        if (mySession !== session) return;
        rec.text = r.text;
        rec.asrMs = r.ms;
        rec.e2eMs = performance.now() - lastVoicedWall;
        metrics.asr.push(r.ms);
        metrics.e2e.push(rec.e2eMs);
      } catch (e) {
        const code = classifyAsrError(e);
        rec.text = `(ASR error [${code}] — no transcript)`;
        recoverAsr(code, e);
      }
    }
    addTurn(rec);
    renderStats();
    setState("IDLE");
  }

  if (ev.type === "utterance-discarded") {
    if (sherpaUtter) await sherpaFinish(); // reset the streaming decoder without emitting a turn
    setState("IDLE");
    console.info("[vad] discarded", ev.reason, ev.speechMs);
  }
}

let lastBargeIn = false;
let lastUiPaint = 0;
let sourceMode = "mic";

/* ---------------- mic ---------------- */
class Downsampler {
  constructor(inRate, outRate = 16000) {
    this.ratio = inRate / outRate;
    this.buf = new Float32Array(0);
    this.pos = 0;
  }
  push(chunk) {
    const merged = new Float32Array(this.buf.length + chunk.length);
    merged.set(this.buf, 0);
    merged.set(chunk, this.buf.length);
    this.buf = merged;
    const out = [];
    while (Math.floor(this.pos) + 1 < this.buf.length) {
      const i = Math.floor(this.pos), frac = this.pos - i;
      out.push(this.buf[i] * (1 - frac) + this.buf[i + 1] * frac);
      this.pos += this.ratio;
    }
    const consumed = Math.floor(this.pos);
    if (consumed > 0) {
      this.buf = this.buf.slice(consumed);
      this.pos -= consumed;
    }
    return out;
  }
}

const WORKLET_CODE = `
class Tap extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) this.port.postMessage(ch.slice(0));
    return true;
  }
}
registerProcessor('tap', Tap);
`;

async function startMic() {
  ui.err.hidden = true;
  sourceMode = "mic";
  session += 1;
  const mySession = session;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        sampleRate: 16000,
      },
    });
  } catch (e) {
    const g = getUserMediaError(e);
    captureWanted = false;
    ui.start.disabled = false;
    return fail(g.message, g.code);
  }
  captureWanted = true;
  const track = stream.getAudioTracks()[0];
  track.addEventListener("ended", () => {
    // Device unplugged / OS revoked the mic (TDD §6.1 AUDIO_CAPTURE).
    if (mySession !== session) return;
    captureWanted = false;
    stopAll();
    fail("Microphone track ended (device removed or permission revoked). Press Start microphone to retry.", "AUDIO_CAPTURE");
  });

  audioCtx = new AudioContext({ sampleRate: 16000, latencyHint: "interactive" });
  await audioCtx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET_CODE], { type: "application/javascript" })));
  const src = audioCtx.createMediaStreamSource(stream);
  workletNode = new AudioWorkletNode(audioCtx, "tap", { channelCount: 1, numberOfInputs: 1 });
  const mute = audioCtx.createGain();
  mute.gain.value = 0;
  src.connect(workletNode);
  workletNode.connect(mute).connect(audioCtx.destination);

  const ds = new Downsampler(audioCtx.sampleRate);
  let pending = [];
  let samples = 0;
  let audioTs = 0;

  workletNode.port.onmessage = (ev) => {
    if (mySession !== session) return;
    if (audioCtx.sampleRate === 16000) pending.push(...ev.data);
    else pending.push(...ds.push(ev.data));
    while (pending.length >= 512) {
      const frame = new Float32Array(pending.slice(0, 512));
      pending = pending.slice(512);
      if (frameQueue.length > 8) { frameQueue.shift(); droppedFrames += 1; }
      frameQueue.push({ data: frame, audioTs, wallTs: performance.now() });
      audioTs += FRAME_MS;
      samples += 512;
    }
    drainQueue();
  };

  setState("IDLE");
  ui.start.disabled = true;
  ui.stop.disabled = false;
  ui.file.classList.add("dim");
  console.info("[mic] started at", audioCtx.sampleRate, "Hz");
}

function getUserMediaError(e) {
  const map = {
    NotAllowedError: { code: "NOT_ALLOWED", message: "Microphone permission denied (NotAllowedError). Grant permission and retry." },
    PermissionDeniedError: { code: "NOT_ALLOWED", message: "Microphone permission denied. Grant permission and retry." },
    NotFoundError: { code: "AUDIO_CAPTURE", message: "No microphone found (NotFoundError)." },
    NotReadableError: { code: "AUDIO_CAPTURE", message: "Microphone is busy or unreadable (NotReadableError) — close the other app." },
    OverconstrainedError: { code: "AUDIO_CAPTURE", message: "Microphone does not satisfy the requested constraints." },
    SecurityError: { code: "AUDIO_CAPTURE", message: "Mic blocked: page must be served over HTTPS or localhost." },
  };
  return map[e.name] || { code: "AUDIO_CAPTURE", message: "getUserMedia failed: " + e.name + " " + e.message };
}

/* ---------------- file mode ---------------- */
async function runFile(file) {
  stopAll(false);
  captureWanted = false;
  ui.err.hidden = true;
  sourceMode = "file";
  session += 1;
  const mySession = session;
  engine = new VadEngine(cfg());
  frameQueue = [];

  if (!vadReady) await initVad();
  if (ui.asrOn.value === "1" && (!asrReady || asrEngine !== ui.engine.value)) await initAsr();

  const ctx = new AudioContext();
  const buf = await ctx.decodeAudioData(await file.arrayBuffer());
  await ctx.close();
  const off = new OfflineAudioContext(1, Math.ceil(buf.duration * 16000), 16000);
  const s = off.createBufferSource();
  s.buffer = buf;
  s.connect(off.destination);
  s.start();
  const rendered = await off.startRendering();
  const audio = rendered.getChannelData(0);

  setState("SPEECH");
  recentFrames.length = 0;
  for (let i = 0; i + 512 <= audio.length && mySession === session; i += 512) {
    const frame = audio.slice(i, i + 512);
    const m = await vadWorker.__call({ type: "frame", data: frame });
    metrics.vadFrame.push(m.ms);
    ui.pbar.style.width = Math.round(m.prob * 100) + "%";
    ui.pval.textContent = m.prob.toFixed(2);
    lastFrameAudioTs = (i / 16000) * 1000;
    lastFrameWallTs = performance.now();
    recentFrames.push({ data: frame, audioTs: lastFrameAudioTs });
    if (recentFrames.length > 32) recentFrames.shift();
    const evs = engine.pushFrame(frame, m.prob, lastFrameAudioTs);
    let started = false, ended = false;
    for (const ev of evs) {
      if (ev.type === "speech-start") {
        started = true;
        if (streamMode()) await sherpaStart(ev, lastFrameAudioTs, lastFrameWallTs);
      } else if (ev.type === "utterance-end") {
        ended = true;
        lastVoicedWall = performance.now();
        const rec = { text: "", durationMs: ev.durationMs, vadMs: m.ms, asrMs: 0, e2eMs: 0, mode: "file", bargeIn: false };
        if (streamMode()) {
          const s = await sherpaFinish();
          rec.text = s.text;
          rec.asrMs = s.decodeMs;
          rec.e2eMs = s.decodeMs;
          rec.mode = "file:stream";
          metrics.asr.push(s.decodeMs);
          metrics.e2e.push(s.decodeMs);
          if (s.error) {
            const code = classifyAsrError(s.error);
            rec.text = rec.text ? rec.text + " (ASR finished with error)" : `(ASR error [${code}] — no transcript)`;
            recoverAsr(code, s.error);
          }
        } else if (ui.asrOn.value === "1" && asrReady) {
          const r = await asrWorker.__call({ type: "transcribe", audio: ev.audio.slice(0) });
          rec.text = r.text;
          rec.asrMs = r.ms;
          rec.e2eMs = r.ms;
          metrics.asr.push(r.ms);
          metrics.e2e.push(r.ms);
        }
        addTurn(rec);
        renderStats();
      } else if (ev.type === "utterance-discarded" && sherpaUtter) {
        await sherpaFinish();
      }
    }
    if (!started && !ended && sherpaUtter) await sherpaFeed(frame);
  }
  if (sherpaUtter) await sherpaFinish();
  setState("IDLE");
  ui.start.disabled = false;
}

/* ---------------- controls ---------------- */
function stopAll(resetUi = true) {
  session += 1;
  if (resetUi) { captureWanted = false; pausedForVisibility = false; }
  frameQueue = [];
  if (workletNode) { workletNode.port.onmessage = null; workletNode.disconnect(); workletNode = null; }
  if (audioCtx) { audioCtx.close(); audioCtx = null; }
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  if (speechSynthesis) speechSynthesis.cancel();
  engine = new VadEngine(cfg());
  sherpaUtter = null;
  recentFrames.length = 0;
  if (ui.live) ui.live.textContent = "";
  if (vadWorker) vadWorker.__call({ type: "reset" }).catch(() => {});
  if (resetUi) {
    ui.start.disabled = false;
    ui.stop.disabled = true;
    ui.file.classList.remove("dim");
    setState("IDLE");
  }
}

ui.start.addEventListener("click", async () => {
  ui.start.disabled = true;
  ui.status = "loading";
  try {
    await initVad();
    if (ui.asrOn.value === "1") initAsr().catch((e) => fail(e.message, e.code || "MODEL_LOAD"));
    await startMic();
  } catch (e) {
    ui.start.disabled = false;
    fail(e.message, e.code || "INIT_ERROR");
  }
});

ui.stop.addEventListener("click", () => stopAll());
ui.engine.addEventListener("change", async () => {
  if (ui.asrOn.value === "0") return;
  if (asrInitPromise) { try { await asrInitPromise; } catch {} }
  if (asrEngine === ui.engine.value) return;
  asrReady = false; asrEngine = null; sherpaUtter = null;
  if (asrWorker) { try { asrWorker.terminate(); } catch {} asrWorker = null; }
  initAsr().catch((e) => fail(e.message, e.code || "MODEL_LOAD"));
});
ui.file.addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f) runFile(f).catch((err) => fail("file mode: " + err.message, err.code || "FILE_ERROR"));
});
ui.speak.addEventListener("click", () => {
  if (!window.speechSynthesis) return fail("speechSynthesis unavailable in this browser");
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(
    "This is the assistant speaking. It should stop immediately when you start talking, because the voice activity detector reports a speech start to the session controller."
  );
  u.rate = 1;
  speechSynthesis.speak(u);
});
ui.clear.addEventListener("click", () => { turns = []; ui.turns.innerHTML = ""; });

// Long-session hygiene (TDD §6.2): reset recurrent VAD state when idle (60 s),
// with a hard reset at 10 min of a live session even if speech never pauses,
// and drop the rolling metric window so numbers stay representative.
let lastIdleReset = performance.now();
setInterval(() => {
  const now = performance.now();
  if (!vadReady) return;
  if (engine.state === "IDLE" && now - lastIdleReset >= 60000) {
    lastIdleReset = now;
    if (vadWorker) vadWorker.__call({ type: "reset" }).catch(() => {});
  }
  if (now - lastVadReset >= 600000 && engine.state === "IDLE" && !sherpaUtter) {
    lastVadReset = now;
    console.info("[session] 10-min VAD hard reset");
    // Fresh state machine + worker recurrent state; safe because no utterance is in flight.
    engine = new VadEngine(cfg());
    recentFrames.length = 0;
    if (vadWorker) vadWorker.__call({ type: "reset" }).catch(() => {});
  }
  for (const k of Object.keys(metrics)) if (metrics[k].length > 500) metrics[k] = metrics[k].slice(-500);
}, 15000);

// Browser limitation: background tabs throttle timers/AudioWorklet and silently
// stop audio. Pause capture when hidden, resume when visible if the user had it on.
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    if (captureWanted && stream) {
      pausedForVisibility = true;
      stopAll(false);
      ui.stop.disabled = false;
      setState("PAUSED");
      ui.err.hidden = false;
      ui.err.textContent = "[VISIBILITY] Tab hidden — capture paused. Switch back to resume.";
    }
  } else if (pausedForVisibility) {
    pausedForVisibility = false;
    ui.err.hidden = true;
    startMic().catch((e) => fail(e.message, e.code || "AUDIO_CAPTURE"));
  }
});

// Device topology change: hard reset so a swapped mic gets a fresh getUserMedia.
if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
  navigator.mediaDevices.addEventListener("devicechange", () => {
    console.info("[session] devicechange — hard reset");
    const wasCapturing = captureWanted;
    stopAll();
    if (wasCapturing) {
      ui.err.hidden = false;
      ui.err.textContent = "[DEVICE_CHANGE] Audio device changed — capture reset. Press Start microphone to resume.";
    }
  });
}

/* env panel */
const gpu = "gpu" in navigator ? "webgpu-present" : "webgpu-absent";
ui.env.textContent = `${navigator.userAgent} · cores=${navigator.hardwareConcurrency} · crossOriginIsolated=${self.crossOriginIsolated} · ${gpu} · mic=${!!navigator.mediaDevices}`;
