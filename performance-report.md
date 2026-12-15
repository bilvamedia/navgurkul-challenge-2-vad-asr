# Challenge 2 — Performance analysis report

All numbers in this report are **measured** in a real Chromium instance via the automated harnesses (`poc/bench.html` for VAD + batch Whisper, `poc/bench-stream.html` for VAD + streaming sherpa-onnx zipformer) and stored in `results/bench-results.json` and `results/stream-bench-results.json`. Nothing here is estimated except where explicitly marked.

---

## 1. Method

### 1.1 Harness

`poc/bench.html?wav=<fixture>&asr=<0|1>&minSilence=<ms>` drives the same code paths as the interactive demo:

1. VAD worker init (ORT Web WASM, 1 thread) → `initMs`, warm-up `warmMs`.
2. WAV fetched and decoded with `AudioContext.decodeAudioData`, then resampled to 16 kHz with `OfflineAudioContext`.
3. Frames of 512 samples fed **sequentially** (`await` per frame) so per-frame cost is not hidden by pipelining — this is a worst case for throughput and an accurate measure of the VAD's share of a real-time budget.
4. State machine emits `speech-start` / `utterance-end`; each utterance is submitted to the ASR worker.
5. Results written to `window.__BENCH__` and the page.

`poc/bench-stream.html?wav=<fixture>&minSilence=<ms>&paced=<0|1>` replaces step 4 with a **streaming** path: the loop is paced to real time (`paced=1`, default; frame `i` is fed at `t0 + i·32 ms`), on `speech-start` the pre-roll + confirmation frames (`ev.audioTs − preRollFrames … current`) are pushed into the sherpa-onnx streaming decoder, every subsequent frame is fed while the utterance is open, and `finish` drains the decoder at `utterance-end`. Latencies recorded per utterance: **first-partial** (first non-empty partial − utterance first voiced frame), **last-speech→final**, **endpoint→final**. `paced=0` feeds as fast as possible and reports compute RTF only (latency fields are nulled).

Timing source: `performance.now()` (monotonic, sub-ms resolution; cross-origin-isolated is false, so `performance.timeOrigin` only). Per-frame cost measured around the worker round-trip for `runFrame`, i.e. **it includes messaging overhead**, not just ONNX compute.

### 1.2 Environment

| Item | Value |
|---|---|
| Browser | Chrome 159.0.0.0 (Playwright headless) |
| OS | Windows 10 x64 (10.0.26300) |
| CPU | 12 logical cores |
| RAM | 16 GB |
| GPU | Intel UHD Graphics (ANGLE/D3D11, integrated) — no discrete GPU |
| Cross-origin isolated | **false** → ORT WASM limited to 1 thread |
| VAD model | Silero VAD v5, 2,204,103 bytes, WASM EP |
| ASR model (batch) | `onnx-community/whisper-tiny.en`, q8 encoder + q8 merged decoder, Transformers.js, WASM EP |
| ASR model (streaming) | `sherpa-onnx-streaming-zipformer-en-2023-06-21`, int8 encoder, sherpa-onnx v1.13.7 WASM SIMD bundle (`.wasm` 13 MB + `.data` 190,951,044 B ≈ 183 MB; encoder ≈ 179 MB, decoder ≈ 2 MB, joiner ≈ 1 MB), greedy search |
| Measured at | 2026-12-14 (batch and streaming, same machine/browser build) |

This is a **mid-range laptop**, not a phone and not a workstation. Treat it as one point in the matrix, not the matrix.

### 1.3 Fixtures

| Fixture | Length | Content | Purpose |
|---|---|---|---|
| `a_single.wav` | 3.36 s | "Hello. Can you hear me clearly?" | short turns, RTF worst case |
| `b_multi.wav` | 11.45 s | multi-sentence | baseline |
| `c_continuous.wav` | 13.76 s | one long request, 3 sentences | endpointing at 700 ms |
| `d_padded.wav` | 4.86 s | speech with leading/trailing silence | onset, trim |
| `e_noisy.wav` | 4.86 s | speech + pink noise | false triggers |
| `f_three.wav` | 13.45 s | 1 s silence + 3 utterances + 1 s silence | multi-turn, onset error |
| `g_silence30.wav` | 30 s | digital silence | false-start test |

Generated with the Windows SAPI voice at 16 kHz mono, converted with ffmpeg. They are synthetic speech, which matters for the ASR WER discussion (§3.4).

---

## 2. VAD results

| Run | Fixture | p50 ms/frame | p95 ms/frame | max | RTF | init (ms) | warm (ms) |
|---|---|---|---|---|---|---|---|
| A | f_three | 1.1 | 1.9 | 4.3 | 0.036 | 567 | 4.3 |
| B | e_noisy | 1.2 | 2.3 | 4.0 | 0.041 | 563 | 5.7 |
| C | g_silence30 | 1.0 | 1.5 | 3.5 | 0.031 | 562 | 6.3 |
| D | f_three + ASR | 1.3 | 2.7 | — | 0.047 | 675 | 9.6 |
| E | a_single + ASR | 1.2 | 2.4 | — | 0.041 | 581 | 5.1 |
| F | c_continuous + ASR | 2.0 | 3.6 | — | 0.066 | 744 | 5.1 |

Reading:
- **Real-time factor 0.031–0.041** with ASR idle → VAD consumes **3–4 % of one core**. Under concurrent ASR decoding it rises to 2.0 ms p50 / 6.6 % — still comfortably real-time, and this is on 1 thread with a 12-core CPU shared with the ASR worker.
- **p95 ≤ 3.6 ms** worst case incl. worker round-trip. No frame exceeded 4.3 ms.
- **Init** 0.49–0.74 s with the model in the HTTP cache; **cold 1.95 s** (download). Warm-up is 4–10 ms (one dummy frame).
- **Under streaming ASR (bench-stream, paced, runs S1–S4)** the VAD cost is *lower* than under batch Whisper because the streaming decoder does a fraction of the work per frame: p50 0.9–1.1 ms, p95 1.5–1.8 ms, max 2.0–3.5 ms, RTF 0.031–0.033; VAD init 0.21–0.73 s.

### 2.1 Detection correctness

| Check | Result |
|---|---|
| Onset error (frame A) | **+120 ms** after the true boundary |
| Onset error (frame B) | **+132 ms** |
| False starts in 30 s silence | **0** over 937 frames; max probability 0.039 |
| False triggers on pink noise | **0** in run B |
| Utterances detected, f_three | 3/3 |
| Utterances at minSilence 400 | sentence split into 2 turns (over-segmentation) |
| Utterances at minSilence 500/700 | 3/3 sentence-level (run F: 3 instead of 8+ fragments) |

The positive onset error is expected: it is the confirmation delay (2 frames = 64 ms) plus the 32 ms frame quantisation, and the 300 ms pre-roll means the onset audio is still in the utterance. Detection at 120–132 ms with no clipped phoneme satisfies the ≤ 150 ms target.

---

## 3. ASR results

### 3.1 WASM — Whisper tiny.en (batch)

| Run | Utterance audio | ASR ms | RTF | E2E ms | Transcript |
|---|---|---|---|---|---|
| D | 2.37 s | 4,615 | 1.95 | 5,128 | "Hello, can you hear me?" |
| D | 3.94 s | 4,284 | 1.09 | 4,797 | "I need to reschedule my appointment to Thursday afternoon." |
| D | 4.86 s | 4,611 | 0.95 | 5,124 | "My phone number is 98765, extension 2.4." |
| E | 1.06 s | 3,943 | **3.73** | 4,456 | "Hello." |
| E | 1.98 s | 3,575 | 1.80 | 4,088 | "Can you hear me clearly?" |
| F | 5.25 s | 6,511 | 1.24 | 7,218 | "Please book a cab from Bangeari Hills to the airport for 6.30 tomorrow morning." |
| F | 3.26 s | 5,668 | 1.74 | 6,373 | "The driver should call me when he reaches the gate." |
| F | 5.22 s | 5,035 | 0.97 | 5,740 | "If the fare is more than 500 rupees, send me a message first." |

ASR init: **cold 7.7 s** (model download), **warm cache 2.6 s** (session creation + graph optimisation).

Key observation: there is a **fixed cost of ~3.5 s per call** that does not scale with audio length (1.06 s of audio takes 3.9 s; 5.25 s takes 6.5 s). This is Whisper's encoder running over a padded 30 s window plus Transformers.js overhead. Consequences:
- Short turns are disproportionately expensive (RTF 3.73).
- **Chunking shorter than 30 s does not help**; the encoder cost is fixed.
- Batching multiple turns into one call would reduce average cost but destroys turn-taking latency.

### 3.2 WASM SIMD — sherpa-onnx streaming zipformer (the conversational engine)

Harness `poc/bench-stream.html`, real-time paced, `minSilenceMs=500`, config otherwise default (threshold 0.5, minSpeech 250, pre-roll 300). Raw data: `results/stream-bench-results.json`.

| Run | Fixture | Utt. | Decode RTF | First partial p50 / p95 (ms) | Last speech → final p50 / p95 (ms) | Endpoint → final p50 / p95 (ms) | Transcripts |
|---|---|---|---|---|---|---|---|
| S1 | f_three | 3 | 0.225 | 614 / 835 | 515 / 544 | 2.7 / 31.8 | 3/3 exact |
| S2 | b_multi | 3 | 0.196 | 496 / 672 | 517 / 541 | 4.6 / 28.7 | 3/3 exact |
| S3 | c_continuous | 3 | 0.260 | 624 / 664 | 515 / 516 | 3.2 / 3.9 | 37/38 words (2.6 % WER; fare→FAIR) |
| S4 | a_single | 2 | 0.222 | 664 / 743 | 566 / 575 | 53.5 / 63.1 | 2/2 exact |

Init (browser HTTP cache warm): ASR worker init **1.46–4.16 s** (`glueAndDataMs` 0.60–1.37 s to load the 13 MB wasm + 183 MB `.data` MEMFS image, `recognizerMs` 0.84–2.70 s); VAD init 0.21–0.73 s.

Compute RTF without pacing (`paced=0`, same fixture f_three): **0.14–0.54** across repeats (0.14 measured early on a quiet machine, 0.45–0.54 later in the session when the machine was loaded — the box is shared). Per-utterance RTF paced: 0.17–0.27. Feed call cost: p50 0.2 ms/frame, p95 50–83 ms, max 110–157 ms (a decode step lands on that frame).

Reading:
- **First partial arrives 0.4–0.9 s after speech onset** (p50 0.50–0.66 s, p95 ≤ 0.84 s) instead of 3.6–6.5 s *after the utterance ends*. That is the conversational-latency change the recommendation asked for.
- **Last speech → final is endpointing-dominated**: p50 515–566 ms ≈ the 500 ms `minSilenceMs`; the ASR adds only 2–66 ms after the endpoint decision (`endpointToFinal`). Further latency reduction is a product decision on silence threshold, not an ASR problem.
- **Compute is 3–10× cheaper than Whisper batch** (RTF 0.14–0.54 vs 0.95–3.73), single thread, no COOP/COEP. Even the worst loaded run (0.54) is ~2× faster than real time.
- **Pacing lag** in the harness loop: p95 40–59 ms, max 81–129 ms. The harness awaits the ASR feed inline, so the audio pump stalls for the duration of a decode step. In production, keep the VAD frame pump independent of the ASR decode loop (queue frames to the decoder worker and do not await decode on the VAD path) — this is a known harness artefact, not an engine cost.
- **Accuracy** on clean synthetic en-US speech: 11/12 turns exact; the single error is a homophone (`fare` → "FAIR"); "6.30" is verbalised ("six thirty") because no ITN is applied; the Indian place name "Banjara Hills" is correct (Whisper tiny.en produced "Bangeari Hills"). This is *not* an en-IN WER figure.
- **Footprint**: download 196 MB (wasm 13 MB + data 183 MB). The `.data` image is mounted in Emscripten MEMFS; the WASM heap buffer measured **512 MB** (`Module.HEAPU8.buffer.byteLength` read from the worker via the `mem` message) and stayed flat at 512 MB across a 30-min soak (§8). **Process RSS measured** (`results/mem-probe.json`, fresh headless Chrome, OS working set across the browser's process tree): idle page 611.7 MB total (renderer 205.8 MB) → VAD + streaming zipformer loaded 1,517.0 MB total (renderer 1,087.0 MB; **+905.3 MB** total, +881.2 MB renderer) → after a 3-turn decode run with capture stopped 1,293.9 MB total (renderer 849.0 MB; **+643 MB** over the idle page). The 196 MB download understates the resident cost ~3–4× because of the 512 MB WASM heap plus the MEMFS model image. The smaller sibling model `sherpa-onnx-streaming-zipformer-en-2023-06-26` (LibriSpeech only) has verified file sizes of 68 MB (int8 encoder) + 2 MB decoder + 1 MB joiner ≈ 71 MB [verified via HF file listing; not benchmarked]. Earlier drafts of this report quoted "~42 MB int8" — that figure was wrong and is corrected here.
- Pre-roll matters: runs that did not feed the VAD pre-roll into the decoder (recorded before the harness fix, kept in `superseded_runs`) misheard the first word of one turn ("Please" → "LEE'S"); feeding `ev.audioTs − preRollFrames` fixed it.

### 3.3 WebGPU (invalid)

| Run | ASR ms | RTF | Output |
|---|---|---|---|
| G | 93,787 | 88.8 | corrupted tokens |
| G | 91,506 | 46.1 | corrupted tokens |

The adapter was software (Intel iGPU via ANGLE). A 91–94 s decode with garbage output is a broken path, not a slow one. **This run is excluded from all conclusions.** A real-GPU matrix is required before WebGPU can be recommended.

### 3.4 Accuracy observations (not WER)

- Whisper tiny.en: "Banjara Hills" → "Bangeari Hills": proper-noun failure on Indian place names. Expected from a tiny.en model trained mostly on US English. The streaming zipformer got it right.
- Whisper: "extension 24" → "2.4": number formatting.
- WER on the en-US fixtures is not computed here because there is no independent human reference recording; the production WER protocol is in `tdd.md`.

### 3.5 en-IN WER — synthetic en-IN TTS (28 clips, measured)

Harness `poc/en-in-wer.html`, manifest `poc/en-in/texts.json`, same streaming engine/config as §3.2, unpaced. Clips: Windows OneCore voices **Heera** and **Ravi** (en-IN), 14 sentences each covering general English, Indian place/person names, numbers as words, acronyms (UPI/Aadhaar/EMI/GST), Hinglish code-mixed input, real-estate domain terms and one 17-word sentence; 284 reference words. Raw: `results/en-in-wer.json`; full breakdown `results/en-in-wer.md`.

| Slice | Clips | Ref words | Errors | WER | Exact clips |
|---|---|---|---|---|---|
| Overall | 28 | 284 | 47 | **16.6 %** | 10/28 |
| Heera | 14 | 142 | 22 | 15.5 % | 5/14 |
| Ravi | 14 | 142 | 25 | 17.6 % | 5/14 |
| General English | 6 | 48 | 2 | 4.2 % (0 % excluding "to morrow" tokenisation) | 5/6 |
| Numbers as words | 4 | 60 | 2 | 3.3 % ("lakh" → "lac" ×2) | 2/4 |
| Long sentence | 2 | 34 | 0 | 0 % | 2/2 |
| Place / person names | 6 | 50 | 6 | 12.0 % (Hadrabad, Kndabur, Srida, Warangle) | 1/6 |
| Real-estate domain | 2 | 20 | 6 | 30.0 % ("BHK" → "B H K") | 0/2 |
| Acronyms | 4 | 40 | 15 | 37.5 % (UPI/U P I, Aadhaar → "other number", EMI → "E M I", GST → "G SD") | 0/4 |
| Hinglish | 4 | 32 | 16 | 50.0 % (kagaz → CARGAS, khata → QATAR, sentence 12 collapsed) | 0/4 |

Reading:
- **This is not a human en-IN WER.** Two synthesiser voices, read sentences, no noise; it is a lower bound and a category ranking.
- **Layer attribution**: 31 of 47 errors (66 %) are **vocabulary** (acronyms, domain terms, Hinglish) — the audio is decoded correctly but the en-US model has no such words; 6 errors are Indian proper nouns (acoustic/lexicon OOD); 3 are orthographic artefacts (to morrow, lac). **VAD/endpointing contributed 0 errors**: all 28 clips produced exactly one turn.
- Excluding the 3 orthographic artefacts: 44/281 = **15.7 %**.
- It reproduces, in a controlled fixture, the category pattern of the real-mic sessions (`results/mic-test-log.md`): English sentences fine, place names phonetic, Hinglish ~0. The fix for the dominant 66 % is lexical (ITN/post-map, hotword biasing — `hotwordsFile` exists in the worker config and is currently empty; verify the WASM build honours it), not a bigger encoder.

---

## 4. End-to-end latency budget

### 4.1 Batch Whisper (measured, run F, longest turn)

| Stage | Measured | Budget target |
|---|---|---|
| Endpoint (700 ms silence) | 700 ms + ≤ 32 ms frame | product parameter |
| ASR submit + decode | 5,035 ms | ≤ 800 ms (streaming engine) |
| Final → UI | < 16 ms (one paint) | ≤ 32 ms |
| **Last speech → transcript** | **≈ 5.74 s** | **≤ 1.1 s** |

### 4.2 Streaming zipformer (measured, runs S1–S4, paced)

| Stage | Measured (ms) | Budget target |
|---|---|---|
| Onset confirm (VAD) | 64–132 ms after true boundary | ≤ 150 ms |
| Endpoint decision (`minSilenceMs=500`) | 500 ms + ≤ 32 ms frame | product parameter (400–700) |
| First partial after onset, p50 / p95 | **496–664 / 664–835** (worst single turn 835) | ≤ 300 ms (TDD stretch — **missed**); ≤ 1000 ms (conversational) |
| ASR work after endpoint decision, p50 / p95 | **2.7–53.5 / 3.9–63.1** | ≤ 300 ms |
| **Last speech → final, p50 / p95** | **515–566 / 516–575** | **≤ 800 ms** |
| Decode RTF (1 thread, paced) | 0.20–0.26 | ≤ 0.5 |
| Pacing lag p95 in harness loop | 40–59 ms (max 129) | — (harness artefact, see §3.2) |

The batch path is dictation-grade (5.7 s/turn); the streaming path reaches **first partial ≈ 0.5–0.7 s after onset and final ≈ 0.5–0.6 s after the last word**, inside the ≤ 1.1 s budget for last speech → transcript. What remains is the endpointing silence, which is a product parameter; dropping `minSilenceMs` to 400 ms saves 100 ms but over-segments turns (see §2.1). The **≤ 300 ms first-partial target was not met** with the default streaming config (default endpoint rules on, greedy search, 1 thread); the 0.5–0.9 s is the VAD confirmation (64 ms) + the right-context the chunk-based zipformer consumes before it emits its first token. Reducing it means changing the model's decode chunk semantics (not a config flag in this bundle) — out of scope for the PoC and listed as an open item.

VAD contributes ≤ 3 % of the wall clock and ≤ 132 ms of detection delay. It is not the bottleneck and further VAD optimisation has no meaningful effect on perceived latency.

---

## 5. Bottleneck attribution

### 5.1 Batch Whisper (as measured)

| Cost | Share of E2E | Evidence |
|---|---|---|
| ASR fixed encoder window | 60–75 % | 1 s and 5 s utterances both cost 3.5–5 s |
| ASR proportional (decoder tokens) | 20–35 % | longer text → longer decode |
| Endpoint silence policy | 12 % at 700 ms | direct measurement |
| VAD | < 1 % | 2.0 ms/frame under load |
| Messaging / state machine | < 1 % | per-frame round-trip included in VAD numbers |

### 5.2 Streaming zipformer (as measured)

| Cost | Share of "last speech → final" | Evidence |
|---|---|---|
| Endpoint silence policy | **~88 %** at 500 ms | 500 ms of 515–566 ms p50 |
| ASR decode after endpoint | 0.5–12 % | `endpointToFinal` 2.7–53.5 ms p50 |
| VAD | < 1 % | 1.0 ms/frame |
| Why first partial is 0.5–0.9 s after onset | encoder warm-up + right-context the chunk-based zipformer waits for | not decomposed in this run — profile per-chunk decode in M2 |

Per device class, the expected dominant cost:
- **Desktop, WASM 1 thread**: streaming — endpointing dominates perceived latency; batch — ASR encoder.
- **Desktop, WASM 4 threads (COOP/COEP)**: streaming decode RTF probably 2–3× lower [unverified on this hardware]; batch stays above target.
- **Mobile**: decode RTF and memory pressure; VAD remains negligible. Expect 2–4× the desktop numbers [unverified — measure]. The 196 MB model is the risk on low-RAM devices — use the ~71 MB `en-2023-06-26` model or a smaller int8 variant there.
- **Real GPU (WebGPU)**: unknown; the only measurement taken was invalid. Must be measured before it can be claimed as an optimisation.

---

## 6. Optimisation ladder and expected deltas

Applied in order; each entry states what it changes and the evidence/expectation.

| Step | Change | Expected delta | Status |
|---|---|---|---|
| 1 | Keep VAD and ASR in separate workers; transfer buffers; no per-frame DOM writes | already applied; DOM writes had inflated VAD p50 by ~3× in an early build | **done** |
| 2 | int8 ASR (Whisper q8; zipformer int8 encoder) and int8 VAD | VAD is already 2.2 MB; no further gain | **done** |
| 3 | Replace batch Whisper with a **streaming transducer** — measured here with sherpa-onnx streaming zipformer `en-2023-06-21` int8, WASM SIMD, 1 thread (Apache-2.0) | first partial 0.50–0.66 s p50 after onset; last speech → final 515–566 ms p50; RTF 0.20–0.26 paced | **done — measured** (results/stream-bench-results.json); size corrected: 196 MB bundle (not ~42 MB) |
| 3a | Use the smaller `en-2023-06-26` zipformer (LibriSpeech only, int8 ≈ 71 MB) | −125 MB download, same latency class; accuracy on en-IN unmeasured | planned — A/B against 06-21 |
| 3b | Do not await decode on the VAD frame pump (queue to decoder worker) | removes 40–129 ms pacing stalls seen in the harness | **done in the interactive demo** (`poc/app.js`: feed messages are posted, not awaited; worker FIFO preserves order) — file-mode regression check 2/2 correct; live-mic re-test pending. The harness still awaits inline by design, because it measures per-feed cost |
| 4 | Endpoint policy tuning (400–500 ms) or semantic end-of-turn | 500 ms → 400 ms saves 100 ms at the cost of over-segmentation (§2.1); semantic EOU is the real fix | product decision |
| 5 | COOP/COEP + threads | 2–4× on decode [unverified on this hardware]; requires serving headers | planned |
| 6 | WebGPU with a **hardware adapter check** | unknown; do not plan on it | planned, conditional |
| 7 | Warm the session on first user gesture; cache model assets | removes 1.5–4.1 s warm init (and up to ~7 s cold with download) from the first turn | planned (Partial: HTTP cache already warm in measurements) |

Steps 1–3 are reflected in the numbers above. Step 3 is done; steps 3a–3b are the immediate follow-ups; steps 5–6 are upside, not the plan.

---

## 7. Validity, caveats, and the device matrix to fill

### 7.1 What these numbers are not

- **Not mobile.** No Android or iOS device was measured. Safari's WASM performance and memory ceiling are the biggest unknowns; the 196 MB streaming model + 512 MB WASM heap buffer is a real low-RAM-device risk (desktop Chrome RSS measured at +0.64–0.9 GB over an idle page, §8.2; not measured on a phone).
- **Not multi-threaded.** `crossOriginIsolated` was false; all WASM runs used 1 thread. The 2–4× thread claim is from documentation, not measured here.
- **Not real GPU.** The only WebGPU run was invalid.
- **Not human en-IN speech.** Streaming ASR was measured on clean synthetic en-US TTS fixtures (§3.2) and synthetic **en-IN TTS** (OneCore Heera/Ravi, §3.5, 16.6 % WER); human en-IN WER is still unmeasured. The real-mic session in `results/mic-test-log.md` is qualitative only.
- **Not real-time long-session.** The 30-min soak (§8) is unpaced/accelerated over a looped fixture in headless desktop Chrome, not a 30-min live microphone session or a phone. Fault injection and fake-device browser-limit tests (§8.1) ran in headless desktop Chrome; a physical mic hot-swap and phone background-tab transitions were not exercised.
- **Not stable RTF.** Unpaced RTF for the same fixture varied 0.14–0.54 with machine load; latency figures come from the paced runs (S1–S4) taken back-to-back.
- **Synthetic speech fixtures** for the benchmark tables. TTS-generated audio is cleaner than a real microphone in a room; real-world VAD false-positive rates will be higher than 0/30 s. One real-microphone en-IN session (49 + 47 turns, interactive demo, streaming engine) is logged separately in `results/mic-test-log.md`: VAD 0.4–1.3 ms/frame, end-to-end 416–515 ms, English sentences recognised, Indian place names/Hinglish/acronyms mis-recognised as expected from an en-US-trained vocabulary — qualitative only, no WER.

### 7.2 Device matrix (to run at M1–M2 of the production plan)

| Class | Devices | Metrics |
|---|---|---|
| Desktop high | MacBook Pro (M-series), Ryzen 7 + dGPU | p50/p95 VAD, ASR first-partial/final, RTF, memory |
| Desktop mid | this machine (Intel UHD), 8 GB RAM | same |
| Android mid | Pixel 6a / equivalent, Chrome | same + battery, thermal |
| Android low | 4 GB RAM device | same + OOM rate |
| iOS | iPhone 12+, Safari 16.4+ | same + tab-kill rate over 30 min |

Acceptance: on the **mid** class, VAD ≤ 3 ms/frame p95, onset ≤ 150 ms, endpoint ≤ 300 ms after silence setting, ASR first partial ≤ 300 ms, final ≤ 800 ms, 30-min session with < 20 MB memory growth.

### 7.3 Instrumentation to keep

Every turn records: `t_frame`, `t_vad_decision`, `t_onset_confirm`, `t_endpoint`, `t_asr_submit`, `t_first_partial`, `t_final`, plus `vad_ms`, `asr_ms`, `audio_ms`, `sessionId`, `engine`, `deviceClass`. The report is generated from these records, not from screenshots.

---

## 8. Long-session soak, memory, and reliability tests (measured 2026-12-14)

Harness `poc/soak.html` driven headless by `poc/scripts/run-harness.mjs` (Chrome 159 headless, `--enable-precise-memory-info`, Windows 10, 12 cores, Intel UHD, 1 WASM thread). Fixture `samples/f_three.wav` looped continuously; every loop resets the ASR stream and appends new turns. **Unpaced/accelerated**: frames are fed as fast as VAD + ASR accept them (speedup 2.08×, 14.4 wall min for 30.0 audio min). Raw: `results/soak-results.json`; smoke check `results/soak-smoke.json`.

| Metric | Value |
|---|---|
| Audio covered | **30.0 min** (56,250 frames, 134 loops) |
| Wall time | 14.43 min (speedup 2.08×) |
| Turns produced | **402** (134 × 3), all with a non-empty transcript |
| Errors / discarded / max-utterance cuts | **0 / 0 / 0** |
| VAD cost | avg 1.32 ms/frame, RTF 0.041 |
| Streaming ASR decode | 753 s total, RTF **0.505** (unpaced, concurrent with nothing else) |
| JS heap (`performance.memory.usedJSHeapSize`) | baseline (2 audio-min) **3.65 MB** → final **4.28 MB**; peak 5.99 MB; **growth +0.63 MB** over 28 audio-min |
| WASM heap buffer (`Module.HEAPU8.buffer.byteLength`) | **512 MB** at init, flat at 512 MB at every one of 60 samples (growth 0) |
| Gate: JS heap growth < 20 MB | **pass** (+0.63 MB) |

Memory-profile caveats:
- JS heap is the main-thread heap only; the VAD worker's ORT WASM heap and the sherpa worker's JS heap are not included in `performance.memory`. The sherpa worker's WASM heap (the big one) is measured directly and is flat.
- **Process RSS (OS working set)** was measured separately in `results/mem-probe.json` (`poc/scripts/mem-probe.mjs`: fresh headless Chrome, one tab, every `chrome.exe` carrying the run's `--user-data-dir` token, PowerShell `Win32_Process.WorkingSetSize`) — see §8.2. Still desktop headless Chrome; a real-device spot check remains M1–M2 work (§7.2).
- The loop is accelerated, not 30 min of wall-clock time; timer drift and long-lived `AudioContext` behaviour are therefore not exercised. The interactive demo's 10-min VAD hard reset, 60 s idle reset and 500-sample metric caps are the production mitigations (`tdd.md` §4.4, §6.2).
- Looping one 13.45 s fixture with 3 fixed sentences cannot reveal VAD state drift on unseen speech; it does prove bounded memory, zero errors and stable turn production across 402 utterances.

### 8.1 Fault-injection and browser-limit tests (`results/reliability-tests.json`)

Harness `poc/scripts/reliability-test.mjs` (headless Chrome 159, CDP, `--use-fake-device-for-media-stream --use-fake-ui-for-media-stream`). The demo exposes test-only fault hooks via `?fault=<name>` (inert without the query parameter); each scenario triggers the file path (`samples/f_three.wav`) twice — the first run hits the injected fault, the second runs after recovery and must reproduce the 3 baseline transcripts exactly.

| Scenario | Injected fault | Observed | Recovery time | maxUtt after | Run #2 transcripts | Result |
|---|---|---|---|---|---|---|
| `modelload` | first 2 ASR init attempts throw `MODEL_LOAD` | `init attempt 1/3 failed` → 0.5 s → `attempt 2/3 failed` → 2 s → `init succeeded on attempt 3`; file transcribed | scenario total 20.7 s (incl. 2.5 s backoff + engine load + 3-turn decode) | 30 s | exact | **pass** |
| `oom` | streaming `finish` throws `RangeError`-class ("out of bounds") | classified `OOM`; banner `[OOM] ASR worker reset — restarting (max utterance halved)…`; worker re-initialised; failed turn marked `(ASR finished with error)` | 4.55 s | **15 s** | exact | **pass** |
| `timeout` | streaming `finish` stalls past `withTimeout` (1.5 s test budget in place of 8 s) | `ASR finish (fault) timed out after 1500 ms`; classified `TIMEOUT`; banner `[TIMEOUT] ASR worker reset — restarting…` | 6.26 s | 30 s | exact | **pass** |
| `crash` | ASR worker `error` event | `WORKER_CRASH`; banner `[WORKER_CRASH] ASR worker reset — restarting…`; in-flight `finish` rejected, turn does not hang | 4.82 s | 30 s | exact | **pass** |

Browser-limit scenarios (real handlers in `app.js`, Chrome fake audio device, headless — 5.2 s total, all pass):

| Handler | Trigger used in test | Observed |
|---|---|---|
| visibility pause | `visibilitychange` with `document.hidden = true` | state `PAUSED`, banner `[VISIBILITY] Tab hidden — capture paused. Switch back to resume.` |
| visibility resume | `visibilitychange` with `document.hidden = false` | `startMic()` re-ran (`[mic] started` again), banner cleared, Stop enabled, state left `PAUSED` |
| `devicechange` | `navigator.mediaDevices.dispatchEvent(new Event("devicechange"))` | state `IDLE`, banner `[DEVICE_CHANGE] …`, Start enabled / Stop disabled |
| track ended | `track.dispatchEvent(new Event("ended"))` on the captured stream | state `IDLE`, banner `[AUDIO_CAPTURE] Microphone track ended …`, Start enabled / Stop disabled |

**Defect found and fixed by the crash test**: the workers answer `init` with an id-less `ready` (or `error`) message, while `__call()` registered a pending entry keyed by id. That entry was never settled, so every ASR/VAD init leaked one pending promise; on the next worker crash it was rejected with no handler (unhandled rejection, visible as a `Runtime.exceptionThrown`). `makeWorker` now settles pending `init` calls on the id-less `ready`/`error` reply, and the VAD frame / Whisper "not initialised" error replies echo `id` so their `__call` promises settle too. After the fix the crash test shows `pending: finish` only and no unhandled rejection. Fixture regressions re-run after the change: streaming `f_three` 3 exact turns; VAD-only `e_noisy` 2 utterances.

Still not exercised: a physical microphone hot-swap / OS-level permission revocation and a real background-tab transition on a phone (the handlers were driven with Chrome's fake device and synthetic events); real-device RSS.

### 8.2 Process RSS (OS working set — `results/mem-probe.json`)

`poc/scripts/mem-probe.mjs`: fresh headless Chrome (one tab, no other pages), page → load engines → decode `f_three.wav` (3 turns, 8.9 s wall). Working set summed across every `chrome.exe` of that browser instance; per-snapshot process count varies (13 → 22 → 14) as Chrome spawns/retires utility and audio services.

| Snapshot | Total RSS | Renderer RSS | Browser+GPU | Utility | Page JS heap |
|---|---|---|---|---|---|
| Page loaded, engines not started | 611.7 MB | 205.8 MB | 257.1 MB | 138.8 MB | 0.88 MB |
| VAD + streaming zipformer loaded (fake mic on) | 1,517.0 MB | 1,087.0 MB | 259.4 MB | 161.4 MB | 2.91 MB |
| After 3-turn decode run (capture stopped) | 1,293.9 MB | 849.0 MB | 272.2 MB | 163.4 MB | 4.03 MB |

Reading: loading the 196 MB streaming bundle costs **≈0.9 GB** of process memory at load and settles at **≈0.64 GB** above the idle page after a decode pass (renderer +643 MB). Browser + GPU + utility + other processes are flat (~406 → 430 → 445 MB, normal Chrome); the delta is entirely in the renderer that hosts the page and its dedicated workers. This is the concrete evidence for the low-RAM-device risk: a 4 GB Android phone or an iOS tab with a ~1.5 GB ceiling will be tight; the ~71 MB `en-2023-06-26` model (not benchmarked) and/or Whisper tiny.en (~40 MB, batch) are the footprint levers. Numbers are desktop headless Chrome, single-run, working set (includes page cache/JIT warm-up); treat as upper bound.
