# Challenge 2 — Client-side VAD + speech recognition
## Technical design document

Status: design + a measured PoC (`poc/`). All latency numbers marked **measured** come from `results/bench-results.json` (VAD + batch Whisper) and `results/stream-bench-results.json` (VAD + streaming sherpa-onnx zipformer) on the machine described in `performance-report.md`. Numbers marked **target** are the acceptance gates; **est.** are engineering estimates awaiting measurement.

Pinned runtime: ONNX Runtime Web 1.22.0 (`poc/models/ort/`), `@huggingface/transformers` 3.7.5 + Whisper `tiny.en` q8 (`poc/models/whisper/`), Silero VAD (`poc/models/silero_vad.onnx`, 2,204,103 bytes), sherpa-onnx 1.13.7 WASM SIMD bundle (`poc/models/sherpa/`), Chromium 159 (headless measurement build). All assets are vendored locally — the PoC runs with no network (`results/offline-test.json`).

---

## 1. Requirements and constraints

| Requirement | Value |
|---|---|
| All inference on-device | VAD + ASR in Web Workers; no audio leaves the tab |
| Interactive turn-taking | Speech start detected ≤ 150 ms after true onset; endpoint ≤ 300 ms after the configured silence |
| Conversational ASR latency | first partial ≤ 300 ms, final ≤ 800 ms after endpoint (streaming engine) |
| Long sessions | 30 min continuous, no memory growth, no VAD state drift |
| Devices | Desktop Chrome/Edge; Android Chrome; iOS Safari 16.4+ |
| Network | Fully offline: all runtime/model assets vendored under `poc/models/`; 0 external requests (verified, `results/offline-test.json`) |

The PoC's batch Whisper does **not** meet the conversational ASR target (measured 3.6–6.5 s); it is the plumbing proof and the fallback engine. The streaming sherpa-onnx zipformer, now integrated in the PoC, does meet the conversational target on synthetic fixtures (first partial 0.50–0.66 s after onset, final 515–566 ms after last word — endpointing-dominated); §5 selects the production engine.

---

## 2. Component architecture

```
mic (getUserMedia, 16 kHz, AEC/NS/AGC per config)
  │
  ▼
AudioWorklet "capture"  ── 128-sample render quanta → postMessage
  │
  ▼
Downsampler (device rate → 16 kHz)  ── in worker
  │
  ├──► 512-sample framing (32 ms)
  │        │
  │        ▼
  │    Silero VAD (ORT Web, WASM/WebGPU, stateful)  ── prob per frame
  │        │
  │        ▼
  │    Endpoint state machine + pre-roll ring buffer
  │        │
  │        ├─ speech-start ──► UI (barge-in: stop TTS)
  │        ├─ utterance-end ─► ASR submit (audio in, text out)
  │        └─ discard ──────► log
  │
  └──► pre-roll ring (300 ms) ── only flushed into an utterance on confirm

ASR worker (streaming engine)
  │  partials ──► UI (italic)
  │  final   ──► UI (committed) + turn record with timings
  ▼
Session manager (IDs, cancellation, retry, error mapping)
```

Why the split: VAD must keep running while ASR decodes (a streaming decoder that is busy must not stall frame processing). Two workers, or one worker with two sessions, but **separate message queues** — the PoC uses two workers and that is the simpler contract.

---

## 3. VAD design

### 3.1 Model contract (verified)

| Item | Value |
|---|---|
| Model | Silero VAD v5 (`silero_vad.onnx`), MIT |
| Size | 2,204,103 bytes (2.2 MB) |
| Input | `input` f32 `[1, 576]` = 64-sample context + 512 new samples @ 16 kHz; `state` f32 `[2,1,128]`; `sr` int64 scalar |
| Output | `output` f32 `[1,1]` probability; `stateN` f32 `[2,1,128]` |
| Frame | 512 samples = 32 ms |
| Cost | **measured** p50 1.0–1.3 ms/frame, p95 1.5–2.3 ms, RTF 0.031–0.041, single-thread WASM |

The 64-sample context is not optional: feeding 512 samples without it produced near-zero probabilities in development and no detections at all. This is the single most common integration bug with this model.

### 3.2 Start detection

```
state IDLE:
  p = vad(frame)
  if p ≥ threshold (0.5):
      above += 1
      if above ≥ confirmFrames (2):          # 64 ms of evidence
          emit speech-start
          utterance = preroll + frames_since_onset
          state = SPEECH_ACTIVE
  else:
      above = 0
      push frame into preroll ring (capacity 300 ms, 9–10 frames)
```

- **Pre-roll**: keep 300 ms before the confirm point so the first syllable is not clipped. Measured onset detection lands **120–132 ms after the true boundary** with a 300 ms pre-roll and 2 confirmation frames — i.e. the audio that triggered detection *includes* the onset.
- **Threshold**: 0.5 default; 0.35 negative threshold for hysteresis. Raising to 0.6 cuts false triggers in babble but delays onset by ~30 ms; expose it, do not hardcode.
- **Adaptive floor (implemented in `poc/src/vad-engine.js`)**: while IDLE the engine tracks `noiseFloor` as an EMA of the speech probability (α = 0.02, per-frame probability clamped to 0.6 so a brief speech burst cannot drag it up) and lifts the start threshold to `min(0.75, max(threshold, noiseFloor + 0.15))`. On digital silence the floor stays ≈ 0.02 and the effective threshold stays 0.5; on a 0.45-probability noisy bed the floor converges to 0.45 and the threshold lifts to 0.60, so noise doesn't confirm as speech while real speech (prob > 0.9) still starts within the normal 2 frames. Unit-tested in Node (silence: 0 starts, floor 0.020; 0.45 noise for 30 s: 0 starts, floor 0.450, thr 0.600; speech 0.9 after noise: starts; clean onset audioTs unchanged). `adaptive: false` reverts to a fixed threshold.
- **Noise robustness (measured)**: 0 false starts over 30 s of digital silence (max prob 0.039); no false trigger on pink noise; adaptive-floor regression re-run 2026-12-14 on `f_three` (3 turns, first onset at 1120 ms — unchanged), `e_noisy` (2 turns — unchanged), `g_silence30` (0 starts, max prob 0.039).

### 3.3 End detection

```
state SPEECH_ACTIVE:
  if p < negThreshold (0.35):
      silenceMs += 32
      if silenceMs ≥ minSilenceMs (500–700 default 500):
          emit utterance-end(reason="silence")
  else:
      silenceMs = 0
  if utteranceMs ≥ maxUtteranceMs (30 s):
      emit utterance-end(reason="max-length")
```

Measured endpoint behaviour: `min_silence_duration_ms = 400` split a sentence at an intra-sentence pause into two turns; 500–700 ms produced sentence-level turns on the fixture set (3/3 utterances, both settings). **Endpointing is a product parameter, not a library default.** Recommended: 500 ms for dictation, 650–800 ms for conversational turn-taking, with a max-utterance cap as the backstop.

### 3.4 Noise handling

| Noise | Behaviour | Action |
|---|---|---|
| Stationary (fan, AC) | Silero probability stays low; spectral stationarity | No special handling; optionally enable browser NS |
| Raised stationary floor / babble (café, TV) | Probability floor rises; fixed 0.5 threshold can false-trigger | **Adaptive floor (implemented)**: IDLE EMA of probability lifts the start threshold up to 0.75 (§3.2); manual fallback: threshold 0.6 + 3 confirm frames + browser NS |
| Keyboard clicks | Short spikes, low probability | `minSpeechDuration` 250 ms rejects them after the fact |
| Music | Model may fire on vocals | Accept; mark turns with low mean probability for review |
| Silence / digital zero | No triggers (measured) | None |

Browser DSP (`getUserMedia` constraints: `echoCancellation`, `noiseSuppression`, `autoGainControl`) is used for **capture hygiene** (AEC for barge-in, AGC to avoid a quiet mic), not as the VAD. AGC can lift noise during silence — verify it does not raise the VAD floor above ~0.1 on the target devices.

### 3.5 Tuning parameters (all exposed)

| Param | Default | Range | Effect |
|---|---|---|---|
| `threshold` | 0.5 | 0.3–0.7 | onset sensitivity vs false starts |
| `negThreshold` | 0.35 | 0.2–0.5 | hysteresis for end detection |
| `confirmFrames` | 2 (64 ms) | 1–4 | onset latency vs spikes |
| `minSpeechMs` | 250 | 100–500 | discard coughs/clicks |
| `minSilenceMs` | 500 | 300–900 | endpoint latency vs turn splitting |
| `prerollMs` | 300 | 200–400 | onset clipping |
| `maxUtteranceMs` | 30000 | 10–60 s | memory bound, forced endpoint |
| `adaptive` | true | true/false | learns a background floor while IDLE and lifts the effective start threshold by up to +0.25; disable for fixed-threshold behaviour |

---

## 4. Event flow and session management

### 4.1 State machine

```
IDLE ──speech-start──► SPEECH_ACTIVE ──utterance-end──► RECOGNISING ──final──► IDLE
  ▲                          │                              │
  │                          └──max-utterance──► RECOGNISING│
  │                                                         │
  └──────────────error / abort / cancel─────────────────────┘
```

| State | Entry action | Exits |
|---|---|---|
| IDLE | VAD running, pre-roll filling | `speech-start` |
| SPEECH_ACTIVE | stop TTS (barge-in), start utterance buffer, UI "listening" | `utterance-end` (silence or max) |
| RECOGNISING | submit audio to ASR, show partials | `final`, `error`, `cancel` |
| (terminal) | commit turn or show error affordance | back to IDLE, VAD state preserved |

Transitions carry a `sessionId` (monotonic). Any message with a stale `sessionId` is dropped — this is what prevents a late ASR result from a previous turn appearing in the current one.

### 4.2 Buffering contract

- **Frame size**: 512 samples @ 16 kHz, fixed.
- **Pre-roll ring**: 300 ms, overwritten continuously in IDLE and SPEECH_ACTIVE; flushed into the utterance exactly once at `speech-start`.
- **Utterance buffer**: `preroll + frames` capped at `maxUtteranceMs`; on cap, send what exists and reset.
- **Trailing silence**: keep up to 200 ms after last speech for decoder context; do not send 500+ ms of silence (wastes decoder time, can trigger hallucination in Whisper-class models).
- **Overlap**: none. VAD drops frames while RECOGNISING only if the ASR is single-flight and the product prefers strict turn-taking; otherwise start the next utterance immediately (barge-in during recognition is allowed and cancels the previous result).
- **Transfer**: pass `Float32Array` with `postMessage` transfer list; never structured-clone a copy per frame.

### 4.3 Barge-in

When `speech-start` fires while TTS is playing:
1. call `speechSynthesis.cancel()` (or stop the AudioWorklet source);
2. bump `sessionId`;
3. discard any in-flight ASR result for the prior session;
4. begin capturing.

Measured note: `speechSynthesis.cancel()` can leave a short tail (~50–150 ms) on some browsers; mute the output gain node first, then cancel.

### 4.4 Session reset semantics

- **Turn reset** (normal): keep VAD recurrent state, keep pre-roll; clear utterance buffer; bump `sessionId`.
- **Idle reset**: after 60 s in IDLE, reset VAD state (`reset` message) and clear pre-roll; prevents slow drift in `h`/`c`. *(Implemented: 15 s timer in `poc/app.js`.)*
- **Periodic hard reset**: every 10 min of an active session, when no utterance is in flight (`engine.state === "IDLE" && !sherpaUtter`), build a fresh `VadEngine`, clear `recentFrames` and reset the VAD worker's recurrent state. *(Implemented.)*
- **Hard reset**: on `devicechange`, permission revoke (`track.ended`), or error → stop capture, tear down `AudioContext`/worklet, new session ID, new state. *(Implemented: `devicechange` hard reset with a `[DEVICE_CHANGE]` banner; no auto-restart to avoid a reconnect loop.)*
- **Visibility pause**: on `visibilitychange` → hidden, stop capture (`captureWanted` remembered), state `PAUSED`, banner `[VISIBILITY]`; on visible, re-run the full `startMic()` path (new `getUserMedia`, new `AudioContext`, fresh VAD state). *(Implemented — this is the browser-limit handling for background-tab throttling in §6.4.)*

---

## 5. ASR integration

### 5.1 Engine options (honest comparison)

| Engine | Size | Streaming | Licence | en-IN WER | Notes |
|---|---|---|---|---|---|
| **Web Speech API** | 0 (browser) | yes | browser EULA | unknown | **Not offline by default**: routes audio to cloud on most browsers. Chrome ≥ 139 has `processLocally` + language packs; en-IN pack not listed. Violates the client-side constraint unless Chrome-only + pack present. |
| **Whisper tiny.en / base via Transformers.js** | ~40–75 MB q8 | no (chunked) | MIT (model), Apache-2.0 (lib) | measured RTF 0.95–3.73 here | Proves the pipeline; latency 3.6–6.5 s/utterance in WASM single-thread. Batch/fallback. |
| **Moonshine tiny (streaming)** | ~45 MB int8 [unverified — check] | yes (separate streaming build) | MIT | [unverified — check] | Designed for short utterances, low first-token latency; candidate if WER holds on en-IN. Not benchmarked here. |
| **sherpa-onnx streaming zipformer** | **implemented & measured**: bundle 196 MB (`.wasm` 13 MB + `.data` 183 MB: `en-2023-06-21` int8 encoder ≈ 179 MB + decoder 2 MB + joiner 1 MB); smaller `en-2023-06-26` int8 ≈ 71 MB [verified file sizes; not benchmarked] | yes, with endpointing | Apache-2.0 | **16.6 %** on 28 synthetic en-IN TTS clips (Heera + Ravi; general English 4.2 %, numbers 3.3 %, names 12 %, acronyms 37.5 %, Hinglish 50 %) — human en-IN unmeasured | Mature C++/WASM SIMD, runs in a classic Worker, no COOP/COEP needed. Measured 1 thread: first partial 0.50–0.66 s p50 after onset, final 515–566 ms p50 after last word (endpointing-dominated), decode RTF 0.20–0.26 paced / 0.14–0.54 unpaced; 37/38 words correct on synthetic en-US fixtures; 30-min soak: 402 turns, 0 errors, +0.63 MB JS heap, 512 MB flat WASM heap. See `performance-report.md` §3.2, §3.5, §8. |
| **whisper.cpp (WASM)** | ~40–80 MB | pseudo (sliding window) | MIT | same family as Whisper | Faster than the JS path in some builds; still not true streaming. |

Decision: **sherpa-onnx streaming zipformer for the conversation path (implemented and measured in the PoC), Whisper as the batch/accuracy fallback.** The deciding criterion is first-partial latency, not final WER — a 5 s final is unusable regardless of accuracy. Moonshine stays the alternate if en-IN WER on real speech favours it. Open item: the PoC did not meet the ≤ 300 ms first-partial stretch target (measured 0.50–0.66 s p50); that requires changing the decode chunk semantics / model, not tuning this bundle.

### 5.2 Submit contract

Implemented streaming contract (`poc/src/sherpa.worker.js`, classic Worker):

```ts
// main → asr worker
{ type: "init",   baseUrl, apiUrl, glueUrl, numThreads }        // → { type: "ready", initMs, glueAndDataMs, recognizerMs }
{ type: "feed",   samples: Float32Array /* 512 samples @16 kHz */, sampleRate: 16000 } // → { id, type: "result", text, ms, decodeCalls }
{ type: "finish" }                                               // → { id, type: "result", text, ms, decodeCalls, final: true }
{ type: "reset" }                                                // → { id, type: "reset-ok" }
```

Per utterance the controller: sends `reset` on `speech-start`, feeds the pre-roll + confirmation frames (`ev.audioTs − preRollFrames … current`) then each live frame, and sends `finish` at `utterance-end`. `feed` returns the current partial; on `utterance-discarded` or barge-in the controller calls `finish`+`reset` and drops the result.

Batch contract (Whisper fallback, `poc/src/asr.worker.js`):

```ts
// main → asr worker
{ type: "transcribe", sessionId, audio: Float32Array /* 16 kHz mono */, final: true }
// asr worker → main
{ type: "partial", sessionId, text, tMs }
{ type: "final",   sessionId, text, tMs, audioMs }
{ type: "error",   sessionId, stage, code, message, retryable }
```

The worker must echo `sessionId`; the main thread drops any message whose session is stale. This is the only reliable way to handle cancellation with a worker that cannot be interrupted mid-decode.

### 5.3 Language and domain

- Language is fixed to `en` (or `en-IN` where the engine supports it). Do not auto-detect per utterance: a 2 s clip is not enough evidence, and detection flips on loanwords.
- Domain biasing (names, product terms): only if the engine supports a hotword/context list. Otherwise post-process with a fuzzy lexicon matcher and surface the correction in the UI rather than silently rewriting.
- Punctuation/casing: streaming engines usually emit none; apply a light rule-based punctuation pass at the final, never on partials.

---

## 6. Reliability

### 6.1 Failure taxonomy

| Code | Cause | Detection | Retry | User-visible |
|---|---|---|---|---|
| `NO_SPEECH` | endpoint with empty/low-prob audio | VAD stats + empty transcript | no | "I didn't catch that" |
| `NO_MATCH` | engine returns empty on real audio | empty text, duration > 300 ms | once | repeat prompt |
| `ABORTED` | barge-in / user cancel | sessionId mismatch | no | silent |
| `AUDIO_CAPTURE` | mic unplugged, track ended | `track.onended`, `NotReadableError` | re-acquire device (1×) | "Microphone disconnected" |
| `NOT_ALLOWED` | permission denied | `NotAllowedError` | no (needs gesture/settings) | instructions to enable |
| `MODEL_LOAD` | fetch failure, cache corruption | init rejection | 2× exponential (0.5 s, 2 s), then clear cache key and retry once | "Loading voice model failed" |
| `OOM` | WASM heap exhausted, iOS kill | `RangeError`, tab reload | restart worker, halve max utterance | "Restarted listening" |
| `TIMEOUT` | decode exceeds budget (e.g. 15 s for 30 s audio) | watchdog | once with smaller chunk | "Taking too long" |
| `NETWORK` | only if a cloud path is added | fetch reject | — | **should not exist** under this design; audit for it |

Implemented in `poc/app.js` (demo session controller):

| Mechanism | Where | Behaviour |
|---|---|---|
| `MODEL_LOAD` retry ladder | `initAsr()` / `initAsrOnce()` | 3 attempts, backoff 0.5 s then 2 s; failed attempts terminate the worker before retrying; a failed init message (id-less worker error) now rejects the ready wait immediately instead of waiting for the 300 s timeout; final failure surfaces `[MODEL_LOAD] …` |
| `OOM` recovery | `classifyAsrError()` + `recoverAsr()` | Matches `memory|RangeError|OOM|out of bounds|abort|crash` in worker errors/crash events; terminates and restarts the ASR worker, **halves the `maxUtt` setting (min 5 s)** to shrink the next buffer, banner `[OOM] ASR worker reset — restarting…`, re-init after 300 ms; single-flight via `asrRecovering` |
| `WORKER_CRASH` | `makeWorker` `"error"` listener | Rejects every in-flight `__call` with `code = WORKER_CRASH` so a dead worker cannot hang a turn |
| `TIMEOUT` | `withTimeout()` | Streaming `finish` 8 s, Whisper `transcribe` 20 s; timeout error carries `code = TIMEOUT` and goes through the same recovery path |
| `AUDIO_CAPTURE` | `getUserMediaError()` + `track.ended` | `NotReadableError`/`NotFoundError`/`OverconstrainedError`/`SecurityError` and mid-session track end map to `AUDIO_CAPTURE`; no auto-retry loop — user-facing instruction |
| `NOT_ALLOWED` | `getUserMediaError()` | `NotAllowedError` → `[NOT_ALLOWED]` with grant instructions |
| `VAD_ERROR` | `drainQueue()` catch | VAD frame call failure stops the pump with `[VAD_ERROR]` (or `[OOM]` if the message looks like memory exhaustion) |
| Error codes in UI | `fail(msg, code)` | Banner renders `[CODE] message`; turn text renders `(ASR error [CODE] — no transcript)` and triggers `recoverAsr` |
| `ABORTED` | `sessionId` checks | Stale stream results/events after stop or engine switch are dropped (`mySession !== session`) |

Not implemented from the table: `NO_MATCH` one-shot retry (no second engine pass is run; the turn simply shows "(no transcript)"); "clear cache key and retry once" on persistent `MODEL_LOAD` (the PoC has no Cache API layer — production item).

Verified: `node --check` clean; adaptive-floor + state-machine unit checks in Node; three fixture regressions re-run headless (§3.2); **fault-injection harness `poc/scripts/reliability-test.mjs` (`results/reliability-tests.json`) — 4/4 scenarios pass**: `?fault=modelload` (2 injected init failures → 0.5 s / 2 s ladder → attempt 3 succeeds → file transcribes exactly), `?fault=oom` (`finish` throws "out of bounds" → `OOM` → worker reset, `maxUtt` 30→15 s, next file run exact, 4.55 s recovery), `?fault=timeout` (1.5 s injected stall → `withTimeout` → `TIMEOUT` reset, next run exact, 6.26 s), `?fault=crash` (worker `error` event → `WORKER_CRASH` reset, in-flight finish rejected, next run exact, 4.82 s); **browser-limit handlers exercised headless with Chrome's fake audio device — 5/5 checks pass**: visibility hidden → `PAUSED` + `[VISIBILITY]`, visible → `startMic()` re-ran, `devicechange` → `[DEVICE_CHANGE]` hard reset, track `ended` → `[AUDIO_CAPTURE]` reset. The crash test also exposed and fixed a leak: id-less `ready`/`error` replies left the pending `init` `__call` promise dangling until the next worker death (unhandled rejection); `makeWorker` now settles it. Not covered: a physical mic hot-swap, OS permission revocation, or a real phone background-tab transition (see `performance-report.md` §8.1).

### 6.2 Long sessions (30+ min)

Measured risks and mitigations:

- **VAD state drift**: recurrent state `h/c` accumulates; reset after 60 s idle and after every 10 min of continuous speech. Cheap (one `reset` message), prevents slow probability bias. *(Both implemented in `poc/app.js`: idle reset on the 15 s timer; 10-min hard reset of `engine` + worker when `engine.state === "IDLE" && !sherpaUtter`.)*
- **Buffer growth**: utterance buffers are capped; pre-roll ring is fixed; metric arrays capped at 500 samples (the PoC does this). **Leak test run 2026-12-14** (`poc/soak.html` → `results/soak-results.json`): 30.0 min of looped fixture audio accelerated 2.08× (14.4 wall min), 402 turns, 0 errors, JS heap 3.65 → 4.28 MB (**+0.63 MB**, peak 5.99 MB, gate < 20 MB **pass**), sherpa WASM heap flat at **512 MB**, VAD avg 1.32 ms/frame, decode RTF 0.505. **Process RSS** (`results/mem-probe.json`, OS working set, fresh headless Chrome): idle page 611.7 MB → engines loaded 1,517.0 MB (+905.3 MB, renderer +881.2 MB) → after a 3-turn decode run 1,293.9 MB (+643 MB over idle page; renderer 849.0 MB). Caveat: desktop headless Chrome, accelerated, not a phone.
- **ASR worker heap**: the sherpa WASM heap buffer is a flat 512 MB (measured); no growth over the soak. Restart the worker every N turns (e.g. 200) or on `OOM`; model load from cache is 2.5–2.9 s warm (measured), acceptable at a turn boundary. *(OOM restart implemented; scheduled every-N-turns restart not implemented — the soak shows no growth, so it stays a production option.)*
- **AudioContext drift**: long-running contexts can accumulate scheduling latency; recreate on visibility change if drift > 50 ms.
- **Timer throttling**: background tabs throttle timers to ~1/min; pause capture on `visibilitychange` and resume with a fresh VAD state rather than pretending the pipeline is live.

### 6.3 Interruptions and edge cases

- **User speaks during TTS**: barge-in (§4.3). Kill output first, then cancel.
- **User speaks during recognition**: either queue (strict turn-taking) or cancel the previous recognition (barge-in). Choose one and make it explicit; the PoC cancels.
- **Double `speech-start` without endpoint**: impossible by construction (state machine), but guard anyway — ignore start events while SPEECH_ACTIVE.
- **Mic switch mid-session** (Bluetooth → built-in): `devicechange` event → hard reset; sample rate may change (44.1 vs 48 kHz), and the downsampler must be rebuilt.
- **Permission revoked mid-session**: `track.onended` → AUDIO_CAPTURE path, do not auto-retry in a loop.

### 6.4 Browser limits (verify per version before claiming support)

| Limit | Effect | Handling |
|---|---|---|
| COOP/COEP absent → no `SharedArrayBuffer` | ORT WASM limited to 1 thread, 2–4× slower | Budget single-thread; or ship COOP/COEP headers |
| Safari/iOS memory ceiling | tab kill under long sessions | int8 models, bounded buffers, worker restart |
| Autoplay policy | AudioContext suspended until gesture | unlock on first tap |
| Mic permission lifecycle | per-origin, resets on some browsers | handle `NotAllowedError` with instructions |
| Background tab throttling | timers/messages delayed | pause on hidden, resume on visible |
| WebGPU availability | varies by OS/browser | feature-detect; fall back to WASM; **do not trust the adapter** (see §7.3) |
| Web Speech API cloud routing | audio off-device | excluded unless `processLocally` verified |

---

## 7. Performance

### 7.1 Measured (this machine; see `performance-report.md` for methodology)

| Stage | p50 | p95 | Notes |
|---|---|---|---|
| VAD model inference | 1.0–1.3 ms / 32 ms frame | 1.5–2.3 ms | RTF 0.031–0.041; 0.066 under CPU contention |
| VAD init (warm HTTP cache) | 0.49–0.74 s | — | cold 1.95 s |
| VAD warm-up | 4–10 ms | — | one dummy frame |
| Onset detection | 120–132 ms after true boundary | — | with 300 ms pre-roll |
| Whisper tiny.en q8 WASM (batch) | 3.57–6.51 s / utterance | — | RTF 0.95–3.73 |
| Whisper ASR init | 2.5–2.9 s warm, 7.7 s cold | — | Transformers.js + cache |
| End-to-end, batch (last speech → final text) | 4.09–7.22 s | — | dominated by ASR |
| **Streaming zipformer (sherpa-onnx WASM, 1 thread)** | first partial **0.50–0.66 s** after onset; final **515–566 ms** after last word | first partial ≤ 0.84 s; final ≤ 575 ms (paced runs S1–S4) | final is endpointing-dominated (`endpointToFinal` 2.7–53.5 ms p50) |
| Streaming decode RTF | 0.20–0.26 paced | 0.14–0.54 unpaced across repeats | machine-load sensitive |
| Streaming ASR init (HTTP cache warm) | 1.46–4.16 s | — | 13 MB wasm + 183 MB `.data` MEMFS load + recognizer |
| VAD under streaming ASR | 0.9–1.1 ms / frame | 1.5–1.8 ms | RTF 0.031–0.033 |

### 7.2 Budget (targets for the production engine)

| Stage | Budget | Where it lands |
|---|---|---|
| Capture + downsample | 1–3 ms/frame | worker, amortised |
| VAD | ≤ 3 ms/frame | worker |
| Onset confirmation | 64 ms (2 frames) | inherent |
| Endpoint | 500 ms silence + ≤ 32 ms | product parameter |
| ASR first partial | ≤ 300 ms (stretch; measured 0.50–0.66 s p50 — open item) | streaming engine |
| ASR final | ≤ 800 ms (measured 515–566 ms p50, endpointing included) | streaming engine |
| **Perceived response** | **≤ 1.1 s from last word** | endpoint + final |

### 7.3 WebGPU caveat (measured)

WebGPU on this machine selected a **software adapter** (Intel iGPU via ANGLE) and the q8 Whisper decoder returned corrupted text at 91–94 s per utterance. That is an invalid measurement, not a slow result. Rule: check `adapter.info` / renderer string, refuse to benchmark on a software adapter, and never ship a WebGPU path without a real-device matrix.

### 7.4 Optimisation ladder (apply in order, measure each)

1. Fix the obvious: one worker, transferable buffers, no per-frame DOM writes (an early PoC hit inflated VAD times from DOM style updates).
2. Right-size the model: int8 VAD is already 2.2 MB; ASR int8 before anything else.
3. Choose a streaming engine (biggest single win: seconds → hundreds of ms). **Done: sherpa-onnx streaming zipformer measured — first partial 0.50–0.66 s p50, final 515–566 ms p50, decode RTF 0.20–0.26.**
4. Don't await decode on the VAD frame pump: the bench loop saw 40–129 ms pacing stalls when a decode step ran inline; queue frames to the decoder worker.
5. Model size vs accuracy: `en-2023-06-26` int8 ≈ 71 MB is 125 MB smaller than the measured 196 MB `en-2023-06-21` bundle — A/B latency and WER on en-IN.
6. Endpoint policy (500 ms → 400 ms saves 100 ms, costs over-segmentation) or semantic end-of-turn.
7. Threads: COOP/COEP → WASM threads; measure the 2–4× claim on target hardware.
8. WebGPU only after a hardware-adapter check.
9. Cache: warm the session at idle, pre-load the model on first gesture (removes 1.5–4.1 s warm init from the first turn).

---

## 8. Contracts summary

| Boundary | Contract |
|---|---|
| AudioWorklet → worker | 128-sample f32 blocks, no copies after downsample |
| worker → VAD | 512-sample frames, `state` carried in the worker |
| state machine → ASR | `Float32Array` 16 kHz mono, `sessionId`, ≤ 30 s |
| ASR → UI | partials with `sessionId`, final with timings |
| UI → TTS | barge-in cancels output before the next state |

Every message carries `sessionId`; stale messages are dropped. Every error carries a code from §6.1 and a `retryable` flag.

---

## 9. What the PoC proves and what it does not

Proves: Silero VAD runs at 3–4 % of one core in the browser with an adaptive noise floor; the state machine produces correct sentence-level turns; two on-device ASR engines work end-to-end with no audio leaving the device — batch Whisper tiny.en (3.6–6.5 s/utterance, dictation-grade) and **streaming sherpa-onnx zipformer** (first partial 0.50–0.66 s after onset, final 515–566 ms after last word, endpointing-dominated, decode RTF 0.20–0.26 paced, 37/38 words correct on synthetic en-US fixtures, 16.6 % WER on 28 synthetic en-IN TTS clips). Both are selectable in the interactive demo; `bench-stream.html` measures the streaming path paced to real time. A 30-min accelerated soak runs 402 turns with 0 errors, +0.63 MB JS-heap growth and a flat 512 MB WASM heap; process RSS on desktop headless Chrome is +0.64–0.9 GB over an idle page. Reliability paths (MODEL_LOAD retry ladder, OOM/crash/timeout recovery, visibility pause/resume, devicechange reset, track-ended reset, 10-min reset) pass fault injection and fake-device browser-limit tests (`results/reliability-tests.json`).

Does not prove: mobile or iOS behaviour, human en-IN WER (only synthetic en-IN TTS), real-time long-session stability or RSS on a phone, first partial ≤ 300 ms (measured 0.50–0.66 s p50 — open item), WebGPU behaviour on real hardware, a physical microphone hot-swap or real phone background-tab transition. Those are the M1–M3 items in `performance-report.md` §7 and the open items at the end of §8.1.
