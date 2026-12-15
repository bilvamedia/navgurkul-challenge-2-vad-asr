# PoC — browser-only VAD + speech recognition

A working demo and two automated benchmarks. No audio leaves the browser, and **nothing is fetched from the internet**: Silero VAD, the streaming sherpa-onnx zipformer, ONNX Runtime Web, Transformers.js and the Whisper `tiny.en` q8 weights are all vendored under `models/` (≈ 295 MB; the whole `poc/` folder is ≈ 302 MB, 214 MB zipped). Copy the `poc/` folder to a static server with no outbound access and both engines work. Verified by `scripts/offline-test.mjs`: headless Chrome launched with external DNS disabled (`--host-resolver-rules="MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"`) ran both engines to exact transcripts with **0 external requests** (`../results/offline-test.json`).

**Live copy: https://navgurkul-vad-asr.netlify.app/** — the same `poc/` folder deployed as static files on Netlify (HTTPS, so the microphone works). Netlify only serves bytes; all inference still runs in the visitor's browser. Live verification: `../results/live-netlify-test.json` (headless Chrome against the live origin: stream + Whisper transcripts exact, 0 third-party requests).

---

## Run it

```bash
cd deliverables
python -m http.server 8765
```

| Page | URL |
|---|---|
| Interactive demo (mic or WAV upload, engine selector) | http://127.0.0.1:8765/challenge-2-vad-asr/poc/ |
| Automated harness — VAD + batch Whisper | http://127.0.0.1:8765/challenge-2-vad-asr/poc/bench.html?wav=samples/f_three.wav&onset=1000&minSilence=500 |
| Automated harness — VAD + streaming sherpa-onnx zipformer | http://127.0.0.1:8765/challenge-2-vad-asr/poc/bench-stream.html?wav=samples/f_three.wav&minSilence=500&paced=1 |
| Long-session soak (loop a fixture for N min of audio, sample heap + WASM memory) | http://127.0.0.1:8765/challenge-2-vad-asr/poc/soak.html?wav=samples/f_three.wav&minutes=30&sampleEverySec=30 |
| en-IN WER harness (28 synthetic en-IN TTS clips, `en-in/texts.json`) | http://127.0.0.1:8765/challenge-2-vad-asr/poc/en-in-wer.html |

Headless runner for any of the harness pages (Node ≥ 22, no npm deps — drives Chrome over CDP, writes the JSON result):

```bash
cd deliverables/challenge-2-vad-asr/poc
node scripts/run-harness.mjs "http://127.0.0.1:8765/challenge-2-vad-asr/poc/soak.html?minutes=30" ../results/soak-results.json 40
node scripts/run-harness.mjs "http://127.0.0.1:8765/challenge-2-vad-asr/poc/en-in-wer.html" ../results/en-in-wer.json 12
node scripts/reliability-test.mjs ../results/reliability-tests.json      # fault injection + fake-mic browser limits + RSS
node scripts/mem-probe.mjs ../results/mem-probe.json                    # fresh-Chrome process RSS before/after engine load
node scripts/offline-test.mjs                                              # zero-external-request proof (external DNS blocked) -> ../results/offline-test.json
OFFLINE_REMOTE=1 node scripts/offline-test.mjs ../results/live-netlify-test.json https://navgurkul-vad-asr.netlify.app   # same check against the live HTTPS deploy
```

**Offline use (e.g. at a venue with no internet):** copy the whole `poc/` folder, start any static file server bound to `127.0.0.1` (the page needs a secure context for the mic, and `file://` does not work for ES modules/workers), and open `http://127.0.0.1:8765/challenge-2-vad-asr/poc/`. No CDN, no Hugging Face hub, no npm install. `python -m http.server 8765` is the only dependency.

`reliability-test.mjs` drives `index.html?fault=<modelload|oom|timeout|crash>` (test-only hooks in `app.js`, inert without the query parameter) and then a fake-mic session (`--use-fake-device-for-media-stream --use-fake-ui-for-media-stream`) for the visibility / devicechange / track-ended handlers. `mem-probe.mjs` needs no fault flags. Both launch their own headless Chrome and need the HTTP server above running.

### `bench.html` parameters (all optional)

| Param | Default | Meaning |
|---|---|---|
| `wav` | `samples/b_multi.wav` | fixture path relative to `poc/` |
| `onset` | — | known speech onset in ms, for onset-error calculation |
| `asr` | `1` | `0` = VAD only |
| `device` | `wasm` | `wasm` or `webgpu` (WebGPU needs a real adapter; see caveat) |
| `threshold` | `0.5` | VAD speech probability |
| `minSilence` | `400` | endpoint silence (use 500–700 for sentence turns) |
| `minSpeech` | `250` | discard shorter bursts |
| `preroll` | `300` | audio kept before the confirm point |
| `maxUtt` | `30000` | forced endpoint (ms) |

### `bench-stream.html` parameters (all optional)

| Param | Default | Meaning |
|---|---|---|
| `wav` | `samples/f_three.wav` | fixture path relative to `poc/` |
| `onset` | — | known speech onset in ms (optional; recorded in `__BENCH__`) |
| `minSilence` | `500` | endpoint silence; 500–700 gives sentence-level turns |
| `paced` | `1` | `1` = feed frames at real time (frame *i* at `t0 + i·32 ms`) and report latency metrics; `0` = feed as fast as possible, report compute RTF only (latency fields nulled) |
| `threshold` / `minSpeech` / `preroll` / `maxUtt` | `0.5` / `250` / `300` / `30000` | same meaning as `bench.html` |

On `speech-start` the streaming harness feeds the pre-roll + confirmation frames (`ev.audioTs − preRollFrames … current`) into the decoder before feeding live frames, so word onsets are not clipped. Latencies reported per utterance: **first-partial** (first non-empty partial − utterance first voiced frame), **last-speech → final**, **endpoint → final**, plus decode RTF and pacing lag.

Results are printed and stored on `window.__BENCH__` when `window.__BENCH_DONE__ === true`.

### `soak.html` parameters (all optional)

| Param | Default | Meaning |
|---|---|---|
| `wav` | `samples/f_three.wav` | fixture looped continuously (loops reset the ASR stream and append turns) |
| `minutes` | `30` | target *audio-clock* minutes |
| `asr` | `1` | `0` = VAD only |
| `sampleEverySec` | `30` | audio-clock interval between memory samples |
| `threshold` / `minSilence` / `minSpeech` / `preroll` / `maxUtt` | `0.5` / `500` / `250` / `300` / `30000` | same meaning as `bench.html` |

Runs unpaced (accelerated): each frame is fed as fast as VAD + ASR accept it, so wall time is ~½ of audio time at RTF ≈ 0.5 on this machine. Every sample records `atAudioMin`, `atWallMin`, `jsHeapMB` (`performance.memory.usedJSHeapSize`; launch Chrome with `--enable-precise-memory-info` for exact values — the runner does), `wasmMemMB` (sherpa worker `mem` message reading `Module.HEAPU8.buffer.byteLength`) and cumulative `turns` / `errors`. Result on `window.__SOAK__` when `window.__SOAK_DONE__ === true`: turns, transcript count, errors[], memory baseline (sample at ≥ 2 audio-min) vs last, growth, and the 20 MB gate.

### `en-in-wer.html`

Loads `en-in/texts.json` (28 clips: OneCore `Heera` + `Ravi`, 14 sentences over general / places / numbers / acronyms / Hinglish / domain / long) and runs each clip (prefixed with 0.5 s silence) through the VAD + streaming ASR contract, unpaced, one `VadEngine` per clip. Computes normalised word-level WER per clip, per voice and per category. Result on `window.__WER__` (`__WER_DONE__`). Clips are generated by `scripts/tts-onecore-batch.ps1` (SAPI `SpVoice` pointed at the OneCore voice token category; no system change) and resampled with ffmpeg. **Synthetic TTS, not human en-IN speech** — see `../results/en-in-wer.md`.

### Interactive demo

The settings row has an **engine** selector:

- `sherpa zipformer (streaming, ~182 MB)` — default; live partial transcripts while the user is still speaking.
- `Whisper tiny.en (batch, ~40 MB)` — transcript emitted only after the utterance ends (fallback engine).

Both run in a Web Worker; audio stays in the tab.

---

## What it proves

- **Silero VAD runs in the browser at 3–4 % of one core** (p50 1.0–1.3 ms per 32 ms frame, single-thread WASM, worker round-trip included).
- **The endpoint state machine produces correct sentence-level turns** with pre-roll, confirmation frames and hysteresis; 3/3 utterances on the multi-turn fixture, 0 false starts over 30 s of silence.
- **Onset detection is fast enough not to clip speech**: 120–132 ms after the true boundary, with the onset audio preserved by the 300 ms pre-roll.
- **Streaming on-device ASR is conversation-grade**: sherpa-onnx streaming zipformer (int8, WASM SIMD, 1 thread) gives first partial **496–664 ms p50 (≤ 835 ms p95) after speech onset** and final transcript **515–566 ms p50 after the last word** — of which ~500 ms is the endpointing silence policy and 2.7–53.5 ms is ASR work after the endpoint decision. Decode RTF 0.20–0.26 paced (0.14–0.54 unpaced, load-sensitive).
- **Batch Whisper is dictation-grade, not conversation-grade** — 3.57–6.51 s per utterance, RTF 0.95–3.73 — and is kept only as the plumbing proof and fallback.
- **Accuracy on clean synthetic en-US fixtures**: 11/12 turns exact with the streaming zipformer (single error: `fare` → "FAIR" homophone; "Banjara Hills" correct, where Whisper tiny.en produced "Bangeari Hills"). Not an en-IN WER figure.
- **en-IN WER on 28 synthetic en-IN TTS clips (OneCore Heera + Ravi, 284 words)**: overall **16.6 %** (Heera 15.5 %, Ravi 17.6 %); general English 4.2 %, numbers 3.3 %, long sentence 0 %, place/person names 12 %, real-estate domain 30 %, acronyms 37.5 %, Hinglish 50 %. 31 of 47 errors are vocabulary, 6 proper nouns, 3 orthographic artefacts; VAD/endpointing 0 errors (28/28 clips = 1 turn). Full table: `../results/en-in-wer.md`. Synthetic speech, not human en-IN.
- **Long-session memory**: 30.0 audio-min soak (accelerated 2.08×, 14.4 wall min, 402 turns, 134 loops) — 0 errors, 0 discarded, JS heap 3.65 → 4.28 MB (**+0.63 MB**, peak 5.99 MB, gate < 20 MB pass), sherpa WASM heap flat at **512 MB**, VAD avg 1.32 ms/frame, decode RTF 0.505. `../results/soak-results.json`, `../performance-report.md` §8.
- **Adaptive noise floor does not regress the fixtures**: unit checks in Node (silence → floor 0.020, 0 starts; 0.45 noise → floor 0.450, threshold 0.600, 0 starts; speech 0.9 after noise still starts) and browser re-runs — `f_three` 3 turns / onset 1120 ms (unchanged), `e_noisy` 2 turns (unchanged), `g_silence30` 0 starts, max prob 0.039.
- **Fault-injected reliability — 4/4 scenarios pass** (`results/reliability-tests.json`, `scripts/reliability-test.mjs`): `?fault=modelload` — first two ASR init attempts throw, the 0.5 s / 2 s ladder logs attempts 1–2 failed and succeeds on attempt 3, then the file transcribes exactly; `?fault=oom` — streaming `finish` throws an "out of bounds" RangeError → classified `OOM`, banner `[OOM] ASR worker reset — restarting (max utterance halved)…`, worker restarted, **`maxUtt` 30 → 15 s**, next file run exact (recovery 4.55 s); `?fault=timeout` — injected 1.5 s stall trips `withTimeout` → `TIMEOUT` reset, next run exact (6.26 s); `?fault=crash` — worker `error` event → in-flight `finish` rejected with `WORKER_CRASH` (turn does not hang) → reset, next run exact (4.82 s). The crash test exposed a real leak (id-less `ready`/`error` replies left the pending `init` `__call` dangling until the next worker death → unhandled rejection); fixed in `makeWorker`.
- **Browser-limit handlers — 5/5 checks pass** headless with Chrome's fake audio device: visibility hidden → state `PAUSED` + `[VISIBILITY]` banner; visible → `startMic()` re-ran (`[mic] started` twice) and banner cleared; `devicechange` → `[DEVICE_CHANGE]` hard reset (IDLE, Start enabled); track `ended` → `[AUDIO_CAPTURE]` reset.
- **Runs fully offline — 0 external requests** (`../results/offline-test.json`, `scripts/offline-test.mjs`): headless Chrome with external DNS disabled loaded the page, ran `samples/a_single.wav` through the streaming sherpa-onnx zipformer (`CAN YOU HEAR ME CLEARLY | HELLO`, 11.1 s wall) and then through batch Whisper (`Can you hear me clearly? | Hello.`, 15.0 s wall incl. init): 29 requests total, all to `127.0.0.1`, 0 external, 0 failed. The extra harness pages (`bench.html`, `bench-stream.html`, `soak.html`, `en-in-wer.html`) were smoke-tested against the local assets as well.
- **Live on Netlify — both engines pass from the public URL** (`../results/live-netlify-test.json`): `https://navgurkul-vad-asr.netlify.app/` serves the folder as static files; headless Chrome against the live origin produced `CAN YOU HEAR ME CLEARLY | HELLO` (stream) and `Can you hear me clearly? | Hello.` (Whisper), 0 third-party requests out of 30. `_headers` sets `Cache-Control: public, max-age=86400` on `/models/*` so repeat visits skip revalidating the 295 MB of assets.
- **Process RSS (desktop headless Chrome, `results/mem-probe.json`)**: idle page 611.7 MB total (renderer 205.8 MB) → VAD + streaming zipformer loaded 1,517.0 MB (renderer 1,087.0 MB) → after a 3-turn decode run 1,293.9 MB (renderer 849.0 MB, **+643 MB over idle**). Browser/GPU/utility overhead is flat (~406–445 MB); the delta is all in the renderer hosting the page and its workers.

## What it does not prove

- **Human en-IN WER for any engine.** The en-IN figure above is synthetic TTS (2 voices, read sentences); the en-US fixtures are synthetic TTS. Real human accented speech in a room will be worse.
- **Mobile performance, iOS memory behaviour, or long-session stability on a phone.** The soak ran in headless desktop Chrome, unpaced over a looped fixture. Process RSS was measured on desktop headless Chrome (+0.64–0.9 GB over an idle page), not on a phone.
- **The ≤ 300 ms first-partial stretch target.** Measured 0.50–0.66 s p50; the gap is VAD confirmation + the right-context the chunk-based zipformer consumes before its first token. Needs model-level tuning, not a config flag.
- **WebGPU performance.** The run on this machine used a software adapter and produced corrupted output; it is marked invalid.
- **Multi-threaded ORT.** The page is not cross-origin isolated, so ORT runs 1 thread.
- **A physical microphone hot-swap, OS-level permission revocation, or a real phone background-tab transition.** The visibility / devicechange / track-ended handlers pass headless with Chrome's fake audio device and synthetic events; they have not been run against a physical mic unplug/replug.
- **Fault injection via real resource exhaustion.** `?fault=` injects the same error surfaces the workers produce (init throw, RangeError message, stall past `withTimeout`, worker `error` event); it does not exhaust memory in the WASM heap or kill the worker process from outside.

---

## Files

```
poc/
  index.html            interactive demo (mic + file upload, engine selector)
  bench.html            automated harness — VAD + batch Whisper
  bench-stream.html     automated harness — VAD + streaming sherpa-onnx zipformer
  soak.html             long-session soak (loops a fixture, samples JS heap + WASM heap)
  en-in-wer.html        en-IN WER harness over en-in/texts.json
  styles.css
  _headers              Netlify response headers (long cache for /models/*; ignored by other servers)
  app.js                capture, downsampler, worker wiring, session/UI, stats, reliability
  src/
    vad-engine.js       pure endpoint state machine (no DOM, testable in Node) + adaptive floor
    vad.worker.js       Silero VAD v5 + onnxruntime-web (WASM)
    sherpa.worker.js    streaming sherpa-onnx zipformer (classic worker, WASM SIMD)
    asr.worker.js       Whisper tiny.en via Transformers.js v3 (module worker, batch)
  scripts/
    run-harness.mjs     headless Chrome CDP runner -> JSON (Node >= 22, no deps)
    reliability-test.mjs  fault-injection scenarios + fake-mic browser-limit tests + RSS probe
    mem-probe.mjs       fresh-Chrome process RSS before/after engine load
    offline-test.mjs    runs both engines with external DNS blocked, asserts 0 external requests
    tts-onecore-batch.ps1  synthesise en-in/ clips with OneCore Heera/Ravi via SAPI
  en-in/                  28 en-IN TTS clips (16 kHz mono) + texts.json + manifest.tsv + txt/
  models/
    silero_vad.onnx                     2,204,103 bytes
    ort/                                ONNX Runtime Web 1.22.0 (used by the VAD worker)
      ort.min.js                        357,641 bytes
      ort-wasm-simd-threaded.jsep.mjs   44,677 bytes
      ort-wasm-simd-threaded.jsep.wasm  21,872,216 bytes
    whisper/                            Transformers.js 3.7.5 + bundled ORT WASM + Whisper tiny.en q8
      transformers.min.js               873,307 bytes
      ort-wasm-simd-threaded.jsep.mjs   44,484 bytes
      ort-wasm-simd-threaded.jsep.wasm  21,596,019 bytes
      whisper-tiny.en/
        config.json                     2,197 bytes
        generation_config.json          1,646 bytes
        preprocessor_config.json        339 bytes
        tokenizer.json                  2,405,679 bytes
        tokenizer_config.json           282,662 bytes
        onnx/encoder_model_quantized.onnx            10,124,993 bytes
        onnx/decoder_model_merged_quantized.onnx     30,718,858 bytes
    sherpa/
      sherpa-onnx-asr.js                53,867 bytes (JS API wrapper)
      sherpa-onnx-wasm-main-asr.js      82,688 bytes (Emscripten glue)
      sherpa-onnx-wasm-main-asr.wasm    13,150,239 bytes (13 MB)
      sherpa-onnx-wasm-main-asr.data    190,951,044 bytes (~183 MB MEMFS image:
                                        int8 encoder ~179 MB, decoder ~2 MB,
                                        joiner ~1 MB, tokens.txt)
  samples/                  7 WAV fixtures + 2 intermediate clips (s1, silence1_5) @ 16 kHz mono
```

Third-party assets and licences:

| Asset | Local path | Upstream source | Licence |
|---|---|---|---|
| `silero_vad.onnx` (v5) | `models/silero_vad.onnx` | snakers4/silero-vad | MIT |
| ONNX Runtime Web 1.22.0 (`ort.min.js` + `ort-wasm-simd-threaded.jsep.*`) | `models/ort/` | npm `onnxruntime-web@1.22.0` | MIT |
| Transformers.js 3.7.5 (`transformers.min.js`) + its bundled ORT WASM (`.jsep.mjs` / `.jsep.wasm`) | `models/whisper/` | npm `@huggingface/transformers@3.7.5` | Apache-2.0 |
| `whisper-tiny.en` q8 (encoder 10.1 MB, decoder 30.7 MB, tokenizer + configs) | `models/whisper/whisper-tiny.en/` | HF `onnx-community/whisper-tiny.en` | MIT (model card) |
| sherpa-onnx v1.13.7 WASM SIMD bundle + `streaming-zipformer-en-2023-06-21` | `models/sherpa/` | k2-fsa/sherpa-onnx release (WASM SIMD) | Apache-2.0 (bundle and model) |

Everything is vendored — **no CDN and no Hugging Face hub at runtime**. `asr.worker.js` sets `env.allowRemoteModels = false`, `env.localModelPath = ../models/whisper/` and `env.backends.onnx.wasm.wasmPaths = ../models/whisper/`; `app.js` resolves ONNX Runtime from `models/ort/`. Total assets ≈ 295 MB on disk (decimal: sherpa 204 MB, ORT 22.3 MB, Whisper stack 66.1 MB, VAD 2.2 MB), served from the local static server; the browser HTTP cache / Cache API then keeps reloads cheap. For production, ship the same tree as static assets on the app's own origin (optionally add a service worker for offline-after-first-load).

---

## Measured snapshot (this machine)

Chrome 159 headless, Windows 10, 12 cores, Intel UHD, 1 WASM thread, not cross-origin isolated, 2026-12-14:

| Metric | Value |
|---|---|
| VAD p50 / p95 per frame | 1.0–2.0 ms / 1.5–3.6 ms |
| VAD RTF | 0.031–0.066 |
| Onset error | 120–132 ms |
| False starts in 30 s silence | 0 |
| Streaming ASR first partial (after onset) | 496–664 ms p50, 664–835 ms p95 |
| Streaming ASR last speech → final | 515–566 ms p50, 516–575 ms p95 (endpointing-dominated) |
| Streaming ASR endpoint → final | 2.7–53.5 ms p50, 3.9–63.1 ms p95 |
| Streaming ASR decode RTF | 0.20–0.26 paced (0.14–0.54 unpaced) |
| Streaming ASR init | 1.46–4.16 s warm HTTP cache (13 MB wasm + 183 MB `.data` load + recognizer init) |
| Batch Whisper tiny.en q8 | 3.57–6.51 s per utterance, RTF 0.95–3.73 |
| Whisper init | 2.6 s warm, 7.7 s cold |
| Whisper end-to-end (last speech → final) | 4.09–7.22 s |
| Process RSS, idle page → engines loaded → after decode (`mem-probe.json`) | 611.7 → 1,517.0 → 1,293.9 MB total (renderer 205.8 → 1,087.0 → 849.0 MB) |
| Reliability tests (`reliability-tests.json`) | fault injection 4/4 pass (recovery 4.55 / 6.26 / 4.82 s for OOM / TIMEOUT / WORKER_CRASH; modelload ladder 3rd attempt); browser limits 5/5 pass |
| Offline run with external DNS blocked (`offline-test.json`) | 0 external requests out of 29; stream + Whisper transcripts exact |

Full tables and caveats: `../performance-report.md`. Raw JSON: `../results/bench-results.json` (VAD + Whisper), `../results/stream-bench-results.json` (VAD + streaming), `../results/soak-results.json` (30-min soak), `../results/en-in-wer.json` (en-IN WER), `../results/reliability-tests.json` (fault injection + browser limits), `../results/mem-probe.json` (process RSS), `../results/offline-test.json` (zero-external-request proof), `../results/live-netlify-test.json` (live Netlify deploy verification).

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `protobuf parsing failed` | wrong model URL (an HTML 404 page parsed as ONNX) | model path is resolved from `app.js` as `new URL("./models/silero_vad.onnx", import.meta.url)`; keep the file there |
| Whisper init fails with a model/file error (no network attempt) | a file is missing under `models/whisper/` | `env.allowRemoteModels = false`, so a missing local file throws instead of downloading; restore the whole `models/whisper/` tree (incl. `whisper-tiny.en/onnx/` and both `ort-wasm-simd-threaded.jsep.*` files) |
| `importScripts` failed / `ort.min.js` 404 | `models/ort/` not copied | keep `models/ort/` next to `app.js` (`ORT_URL` / `ORT_WASM` are resolved via `import.meta.url`) |
| `Cannot use import statement outside a module` | ASR worker created as classic | create the Whisper worker with `{ type: "module" }`; the sherpa worker is intentionally classic (`importScripts`) and loads `models/sherpa/*` |
| No VAD detections, probabilities near 0 | frame fed without the 64-sample context | input must be 576 samples (context + frame) |
| `Cannot specify task or language for an English-only model` | `.en` checkpoint with language options | omit `language`/`task` for English-only models |
| Streaming bench hangs after the first utterance | `reset` response not carrying the request `id` | `sherpa.worker.js` must echo `id` in `reset-ok` / reset `error` so the call promise resolves |
| First word of a streaming turn is wrong | pre-roll frames not fed to the decoder | start the feed at `audioTs/32 − preRollFrames`, not at `audioTs/32` |
| `paced=0` shows negative latency | unpaced feed has no real-time meaning | latency fields are nulled when unpaced; only compute RTF is valid |
| Mic button does nothing | insecure context or permission denied | serve over `http://127.0.0.1` or HTTPS; check the permission prompt |
| UI timings inflated | per-frame DOM writes | UI updates are throttled to 80 ms; do not add synchronous layout in the frame loop |

---

## Notes on the demo

- Barge-in: starting speech while TTS is speaking mutes the output and cancels synthesis before the new turn begins.
- Default `min silence ms` in the demo is 500 (400 over-segments sentences on real speech).
- Session guard: every message carries a `sessionId`; stale ASR results are dropped.
- Adaptive noise floor: `VadEngine` learns an EMA (`α = 0.02`, prob clamped to 0.6) of the speech probability while IDLE and lifts the start threshold to `min(0.75, max(threshold, noiseFloor + 0.15))`. `adaptive: false` restores fixed-threshold behaviour. See TDD §3.2.
- Idle reset: after 60 s without speech the VAD state is reset to prevent drift; a hard VAD reset (new engine + worker reset) runs every 10 min when no utterance is in flight.
- Error handling: `MODEL_LOAD` (3 attempts, 0.5 s / 2 s backoff), `OOM` / `WORKER_CRASH` / `TIMEOUT` (terminate + restart ASR worker, halve `maxUtt` on OOM), `AUDIO_CAPTURE` / `NOT_ALLOWED` (mapped `getUserMedia` + `track.ended` errors), `VAD_ERROR`. Banners show `[CODE] message`; error turns show `(ASR error [CODE] — no transcript)`.
- Browser limits: hidden tab → capture paused (`PAUSED`, `[VISIBILITY]` banner) and resumed by re-running `startMic()` on visible; `devicechange` → hard reset with `[DEVICE_CHANGE]` banner (no auto-restart loop).
- Metric cap: per-turn stats keep the last 500 turns.
- Engine switch: changing the engine selector disposes the previous ASR worker and re-initialises the other one; the streaming engine also shows a live partial transcript line.
- Decoder feed in the demo is non-blocking: frames are posted to the ASR worker (FIFO) and not awaited, so the VAD pump never stalls behind a decode step.
- Known harness artefact: `bench-stream.html` awaits the ASR `feed` inline in its frame loop, so a decode step stalls the pump for 50–160 ms (p95 pacing lag 40–59 ms). Production code should queue frames to the decoder worker and not await decode on the VAD path.
- Test hooks: `index.html?fault=modelload|oom|timeout|crash` injects one failure at the matching point and appends to `window.__faultLog`; without the query parameter nothing is injected. Used by `scripts/reliability-test.mjs`, not by the harness pages.
