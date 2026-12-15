# Challenge 2 — Architecture
## Browser-only VAD + ASR pipeline

---

## 1. Components

```mermaid
flowchart LR
  subgraph UI["Main thread"]
    SMG["Session manager<br/>sessionId · cancel · retry<br/>receives VAD events"]
    VIEW["Transcript + turn timings"]
    TTS["TTS output<br/>barge-in target"]
    SMG -->|committed turn| VIEW
    SMG -->|cancel / mute| TTS
  end

  subgraph ASRW["ASR worker"]
    ENG["Streaming sherpa-onnx zipformer<br/>or Whisper batch fallback"]
    PAR["Partials →<br/>live partial"]
    FIN["Final →<br/>committed turn"]
    ENG --> PAR
    ENG --> FIN
  end

  subgraph DEV["Audio capture"]
    MIC["Microphone<br/>getUserMedia 16 kHz, AEC/NS/AGC"] --> AW["AudioWorklet 'capture'<br/>128-sample quanta"] --> DS["Downsampler<br/>device rate → 16 kHz"]
  end

  subgraph VADW["VAD worker"]
    FR["Frame 512 samples<br/>32 ms"] --> SV["Silero VAD v5<br/>ORT Web WASM"] --> SM["Endpoint state machine<br/>IDLE / SPEECH_ACTIVE / RECOGNISING<br/>emits speech-start · utterance-end"]
    PR["Pre-roll ring 300 ms"]
  end

  SMG -->|transcribe| ENG
  DS --> FR
  FR --> PR
```

Rendered: [SVG](diagrams/ch2-01-components.svg) · [PNG](diagrams/ch2-01-components.png)

How to read it: three stacked lanes, each read left → right. Lane 1 = audio capture → VAD worker. Lane 2 = main-thread session manager, which receives the VAD `speech-start` / `utterance-end` events (labelled on the lane-1 state machine and on the session manager) and cancels/mutes TTS on barge-in. Lane 3 = the ASR worker that the session manager drives via `transcribe` and that returns partials and finals. The inter-lane event links are written on the nodes rather than drawn, so Mermaid keeps the lanes separate instead of collapsing everything into one diagonal strip.

Notes:
- VAD and ASR are **separate workers**. VAD must not stall while the decoder runs.
- The pre-roll ring is the only place audio is retained before a turn is confirmed.
- The session manager is the only component allowed to mutate session state; workers hold no session state except the VAD recurrent state (reset on idle) and the sherpa decoder stream (reset on every `speech-start`).

---

## 2. Sequence — speech start, speech, endpoint

```mermaid
sequenceDiagram
  participant M as Mic + Worklet
  participant V as VAD worker
  participant S as State machine (main)
  participant A as ASR worker
  participant U as UI

  M->>V: frame(512)
  V->>V: run(state, context, frame)
  V-->>S: prob, ms
  S->>S: prob ≥ 0.5, above=2 → speech-start
  S-->>U: listening… (flush pre-roll 300 ms)
  S->>S: buffer frames

  loop speech
    M->>V: frame
    V-->>S: prob
    S->>S: prob < 0.35 → silenceMs += 32
  end

  S->>S: silenceMs ≥ 500 → utterance-end
  S-->>U: "recognising…"
  S->>A: transcribe(sessionId, audio, final)
  A-->>S: partial(sessionId, text)
  S-->>U: italic partial
  A-->>S: final(sessionId, text, ms)
  S-->>U: committed turn + latency
```

Rendered: [SVG](diagrams/ch2-02-sequence-vad-batch.svg) · [PNG](diagrams/ch2-02-sequence-vad-batch.png)

The diagram above is the **batch contract** (Whisper fallback). The **streaming contract** (sherpa-onnx zipformer, implemented in `src/sherpa.worker.js`) starts feeding earlier and overlaps decode with speech:

```mermaid
sequenceDiagram
  participant M as Mic + Worklet
  participant V as VAD worker
  participant S as State machine (main)
  participant A as ASR worker (sherpa)
  participant U as UI

  M->>V: frame(k)
  V-->>S: prob
  S->>S: prob ≥ 0.5 ×2 for 2 frames → speech-start<br/>(audioTs = first voiced frame, preRollFrames)
  S->>A: reset() (sessionId++)
  S->>A: feed(preroll … current)   %% audioTs − preRollFrames .. k
  loop speech, every 32 ms frame
    M->>V: frame
    V-->>S: prob
    S->>A: feed(frame)  (queued, not awaited on the VAD path)
    A-->>S: partial(text) → only when non-empty
    S-->>U: live partial
  end
  S->>S: sustained silence ≥ minSilenceMs → utterance-end
  S->>A: finish() → drain remaining decode
  A-->>S: final(text, decodeMs)
  S-->>U: committed turn + firstPartial / endpointToFinal latency
```

Rendered: [SVG](diagrams/ch2-03-sequence-vad-streaming.svg) · [PNG](diagrams/ch2-03-sequence-vad-streaming.png)

Rule: partials are **per utterance** (`reset` on each `speech-start`). The batch contract is kept for the Whisper engine and for ASR benchmarks that submit whole utterances.

---

## 3. Sequence — barge-in

```mermaid
sequenceDiagram
  participant U as User
  participant V as VAD
  participant S as State machine
  participant T as TTS output
  participant A as ASR

  Note over T: assistant speaking
  U->>V: speech
  V-->>S: speech-start
  S->>T: mute gain, cancel()
  S->>S: sessionId++
  S->>A: cancel(prevSession)
  A-->>S: aborted(prevSession) [dropped]
  S-->>U: listening…
```

Rendered: [SVG](diagrams/ch2-04-barge-in.svg) · [PNG](diagrams/ch2-04-barge-in.png)

Rule: output is muted **before** the cancel call; cancel can leave a 50–150 ms tail on some browsers.

---

## 4. Sequence — ASR failure and retry

```mermaid
sequenceDiagram
  participant S as State machine
  participant A as ASR worker
  participant U as UI

  Note over S,A: init / MODEL_LOAD ladder (implemented in poc/app.js)
  S->>A: init()  (attempt 1)
  A-->>S: error/MODEL_LOAD
  S->>S: backoff 500 ms
  S->>A: init()  (attempt 2)
  A-->>S: error/MODEL_LOAD
  S->>S: backoff 2000 ms
  S->>A: init()  (attempt 3)
  A-->>S: error/MODEL_LOAD
  S-->>U: banner "[MODEL_LOAD] ..."

  Note over S,A: runtime recovery (OOM / WORKER_CRASH / TIMEOUT)
  S->>A: feed / finish (streaming) or transcribe (Whisper, 20 s timeout)
  A-->>S: error (code = OOM | WORKER_CRASH | TIMEOUT)
  S->>A: terminate()
  S->>S: on OOM halve maxUtter (min 5 s), wait 300 ms
  S->>A: init() (from cache)
  A-->>S: ready
  S-->>U: "[OOM] ASR worker reset — restarting…" then clear banner
```

Rendered: [SVG](diagrams/ch2-05-failure-retry.svg) · [PNG](diagrams/ch2-05-failure-retry.png)

Only `MODEL_LOAD`, `OOM`, `WORKER_CRASH`, `TIMEOUT`, `AUDIO_CAPTURE` trigger automatic recovery (init ladder or worker restart); `NO_SPEECH`, `ABORTED`, `NOT_ALLOWED` do not. A dead worker rejects all in-flight calls so a turn cannot hang; `AUDIO_CAPTURE`/`NOT_ALLOWED` are surfaced with instructions and require the user to press Start again (no auto-retry loop).

---

## 5. Plain-text fallback

```
CAPTURE
  mic ─► AudioWorklet(128) ─► downsample 16k ─► frame(512)

VAD (worker)                             STATE (main)
  frame ─► Silero ─► prob ─────────────► IDLE
                     │                     │ prob≥0.5 ×2
                     │                     ▼
  preroll(300ms) ────┴────────────────► SPEECH_ACTIVE ──prob<0.35 for 500ms──► RECOGNISING
                                                │                                   │
                                                │ max 30s ──────────────────────────┘
                                                ▼
                                          audio buffer ─► ASR worker ─► partial/final ─► UI
                                                                    └─ error ─► retry policy ─► UI

BARGE-IN
  speech-start while TTS playing ─► mute gain ─► cancel() ─► sessionId++ ─► drop stale results
```

---

## 6. Data formats

| Object | Shape / fields |
|---|---|
| Frame | `Float32Array(512)` @ 16 kHz |
| VAD state | `Float32Array(256)` (`2×1×128`) + `Float32Array(64)` context, kept inside the worker |
| Utterance | `Float32Array(n)` ≤ 30 s × 16 kHz, with `sessionId`, `startTs`, `endTs` |
| Partial | `{sessionId, text, tMs}` |
| Final | `{sessionId, text, tMs, audioMs, engine}` |
| Error | `{sessionId, stage, code, message, retryable}` |

---

## 7. Deployment layout

```
poc/
  index.html          interactive demo (engine selector: stream / whisper)
  bench.html          automated harness — VAD + batch Whisper (URL-parameterised)
  bench-stream.html   automated harness — VAD + streaming zipformer (paced / unpaced)
  soak.html           long-session memory soak harness
  en-in-wer.html      en-IN WER harness (en-in/texts.json)
  src/
    app.js            UI, session manager, state machine wiring
    vad-engine.js     pure state machine (testable without a browser)
    vad.worker.js     Silero + ORT Web
    sherpa.worker.js  sherpa-onnx streaming zipformer (WASM SIMD, classic worker)
    asr.worker.js     Transformers.js Whisper (fallback engine, module worker)
  scripts/
    run-harness.mjs       headless Chrome CDP runner -> JSON
    reliability-test.mjs  ?fault= injection scenarios + fake-mic browser-limit tests + RSS probe
    mem-probe.mjs         fresh-Chrome process RSS before/after engine load
  models/
    silero_vad.onnx   2.2 MB (MIT)
    sherpa/           sherpa-onnx v1.13.7 WASM SIMD bundle + streaming-zipformer-en-2023-06-21
                      (13 MB .wasm + 183 MB .data ≈ 196 MB total, Apache-2.0)
  samples/*.wav
```

Production adds: a service worker for model caching/first-load prefetch, decode queuing so the VAD frame pump never awaits ASR, and COOP/COEP headers if threads are wanted.
