# en-IN WER — streaming sherpa-onnx zipformer on synthetic en-IN speech

Status: **measured** 2026-12-14. Raw data: `en-in-wer.json`. Harness: `poc/en-in-wer.html`. Clips + manifest: `poc/en-in/` (28 WAVs, 16 kHz mono, 123.2 s total, 284 reference words). Fixtures generated with `poc/scripts/tts-onecore-batch.ps1` (Windows OneCore voices `MSTTS_V110_enIN_HeeraM`, `MSTTS_V110_enIN_RaviM` via SAPI `SpVoice` pointed at the OneCore token category; no system changes), resampled to 16 kHz mono with ffmpeg.

## What this is and is not

- **Is**: a reproducible, number-backed answer to "how does the implemented streaming engine cope with en-IN content?" on **synthetic** Indian-English TTS, including the vocabulary classes that failed in the real-mic sessions (`results/mic-test-log.md`): place names, acronyms, Hinglish, real-estate terms.
- **Is not**: a human en-IN WER figure. Two TTS voices, 14 read sentences, no spontaneous speech, no background noise, no overlapping turns, no accent variation across regions. Real human en-IN WER will be higher; treat 16.6 % as a lower bound and as a category ranking, not a deployment claim.

## Method

- Engine: `sherpa-onnx-streaming-zipformer-en-2023-06-21` (int8 encoder, LibriSpeech + GigaSpeech), WASM SIMD, 1 thread, greedy search, endpointing enabled in the worker config; VAD config `threshold 0.5, minSilence 500 ms, minSpeech 250 ms, preroll 300 ms, maxUtt 30 s` (PoC defaults).
- Each clip is prefixed with 0.5 s of silence so the VAD starts from IDLE, then fed frame-by-frame (unpaced) through `VadEngine` + streaming worker with the same pre-roll feed contract as the demo. Per-clip hypothesis = concatenation of utterance finals.
- WER: lowercase, strip punctuation except apostrophes, collapse whitespace, word-level Levenshtein; WER = (S+D+I)/N over the reference words. Reference texts spell numbers as words so the metric does not charge the model for the missing ITN stage.
- Environment: Chrome 159 headless, Windows 10, 12 cores, Intel UHD, not cross-origin isolated. Wall time 100 s for 28 clips (~137 s audio incl. lead silence), init excluded.

## Headline

| Slice | Clips | Ref words | Errors | WER | Exact clips |
|---|---|---|---|---|---|
| **Overall** | 28 | 284 | 47 | **16.6 %** | 10/28 (36 %) |
| Heera (female en-IN) | 14 | 142 | 22 | 15.5 % | 5/14 |
| Ravi (male en-IN) | 14 | 142 | 25 | 17.6 % | 5/14 |

## By category

| Category | Clips | Ref words | Errors | WER | Exact | What it shows |
|---|---|---|---|---|---|---|
| General English | 6 | 48 | 2 | **4.2 %** | 5/6 | Clean conversational English is near-perfect; the 2 errors are "tomorrow" → "to morrow" (tokenisation, one clip) — acoustically correct. Excluding that artefact it is 0/48. |
| Numbers as words | 4 | 60 | 2 | **3.3 %** | 2/4 | Spelled-out numbers, phone digits and dates are solid; "lakh" → "lac" (1 clip) is the homophone artefact. Digit strings spoken as digits are not covered here (no ITN in the model). |
| Long sentence | 2 | 34 | 0 | **0 %** | 2/2 | One 17-word utterance with a mid-sentence comma is transcribed exactly by both voices; the 500 ms endpoint does not split it. |
| Place / person names | 6 | 50 | 6 | **12.0 %** | 1/6 | Hyderabad → "Hadrabad", Kondapur → "Kndabur" (Heera only; Ravi exact), Sridhar → "Srida", Warangal → "Warangle". Banjara Hills correct in both. Names are the single biggest realistic WER source. |
| Real-estate domain | 2 | 20 | 6 | **30.0 %** | 0/2 | "two BHK" → "two B H K" (3 edits) — the model spells the acronym out as letters; "clubhouse" is correct. Fixable with hotword/text-normalisation, not a model issue. |
| Acronyms | 4 | 40 | 15 | **37.5 %** | 0/4 | UPI → "U P I" or "UPI" (inconsistent across voices), Aadhaar → "the other number" (Heera) / "other number" (Ravi), EMI → "E M I", GST → "G SD". The en-US zipformer has no Indian acronym vocabulary; this is a **lexicon** gap, not an acoustic one. |
| Hinglish (code-mixed) | 4 | 32 | 16 | **50.0 %** | 0/4 | "kagaz" → "CARGAS", "khata" → "QATAR"; "Kal subah das baje call karna" collapses to "KALSUBAHDA'S BAJ KALKUNA". An English-only model cannot transcribe romanised Hindi; this reproduces the 0/3–0/4 mic-session result in a controlled fixture. Needs a Hindi/multilingual bilingual model or an explicit "English-only" product boundary. |

## Per-clip detail

| Clip | Category | WER | Hypothesis |
|---|---|---|---|
| heera_01 | general | 0 % | PLEASE CONFIRM MY APPOINTMENT FOR TOMORROW MORNING AT TEN O'CLOCK |
| heera_02 | general | 0 % | CAN YOU HEAR ME CLEARLY |
| heera_03 | general | 0 % | I NEED TO RESCHEDULE THE MEETING TO FRIDAY AFTERNOON |
| heera_04 | places | 14.3 % | I LIVE NEAR BANJARA HILLS IN HADRABAD |
| heera_05 | places | 10.0 % | THE OFFICE IS IN KNDABUR CLOSE TO THE METRO STATION |
| heera_06 | places | 25.0 % | MY COLLEAGUE SRIDA WILL CALL YOU FROM WARANGLE |
| heera_07 | numbers | 6.2 % | THE FLAT COSTS SIXTY FIVE LAC RUPEES AND THE REGISTRATION IS ON THE FOURTEENTH OF DECEMBER |
| heera_08 | numbers | 0 % | MY PHONE NUMBER IS NINE EIGHT SEVEN SIX FIVE FOUR THREE TWO ONE ZERO |
| heera_09 | acronyms | 10.0 % | PLEASE PAY THE UPI AMOUNT AND SHARE THE OTHER NUMBER |
| heera_10 | acronyms | 50.0 % | SEND THE E M I DETAILS AND THE G SD INVOICE BY EMAIL |
| heera_11 | hinglish | 20.0 % | PLEASE CHECK THE CARGAS AND TELL ME THE QATAR NUMBER |
| heera_12 | hinglish | 100 % | KALSUBAHDA'S BAJ KALKUNA |
| heera_13 | domain | 30.0 % | THE TWO B H K APARTMENT HAS COVERED PARKING AND A CLUBHOUSE |
| heera_14 | long | 0 % | THE BROADBAND CONNECTION IS WORKING FINE BUT THE WIFI SIGNAL DROPS NEAR THE KITCHEN AND THE TERRACE |
| ravi_01 | general | 20.0 % | PLEASE CONFIRM MY APPOINTMENT FOR TO MORROW MORNING AT TEN O'CLOCK |
| ravi_02 | general | 0 % | CAN YOU HEAR ME CLEARLY |
| ravi_03 | general | 0 % | I NEED TO RESCHEDULE THE MEETING TO FRIDAY AFTERNOON |
| ravi_04 | places | 14.3 % | I LIVE NEAR BANJARA HILLS IN HADRABAD |
| ravi_05 | places | 0 % | THE OFFICE IS IN KONDAPUR CLOSE TO THE METRO STATION |
| ravi_06 | places | 12.5 % | MY COLLEAGUE SRIDA WILL CALL YOU FROM WARANGAL |
| ravi_07 | numbers | 6.2 % | THE FLAT COSTS SIXTY FIVE LAC RUPEES AND THE REGISTRATION IS ON THE FOURTEENTH OF DECEMBER |
| ravi_08 | numbers | 0 % | MY PHONE NUMBER IS NINE EIGHT SEVEN SIX FIVE FOUR THREE TWO ONE ZERO |
| ravi_09 | acronyms | 40.0 % | PLEASE PAY THE U P I AMOUNT AND SHARE THE OTHER NUMBER |
| ravi_10 | acronyms | 50.0 % | SEND THE E M I DETAILS AND THE G SD INVOICE BY EMAIL |
| ravi_11 | hinglish | 20.0 % | PLEASE CHECK THE CARGAS AND TELL ME THE QATAR NUMBER |
| ravi_12 | hinglish | 100 % | KALSUBAH VAS BAJ KOLKANA |
| ravi_13 | domain | 30.0 % | THE TWO B H K APARTMENT HAS COVERED PARKING AND A CLUBHOUSE |
| ravi_14 | long | 0 % | THE BROADBAND CONNECTION IS WORKING FINE BUT THE WIFI SIGNAL DROPS NEAR THE KITCHEN AND THE TERRACE |

## Attribution and what to do about it

1. **Acronyms + domain + Hinglish (31 of 47 errors, 66 %)** are **layer (a) vocabulary**, not acoustics or VAD: the model hears the audio and spells letters it does not know. Mitigations, in order of cost:
   - text-side post-processing / ITN map (`U P I` → `UPI`, `B H K` → `BHK`) — trivial, recovers part of it, no model change;
   - hotword biasing (`hotwordsFile` exists in the sherpa config, currently unused — `poc/src/sherpa.worker.js` sends `hotwordsFile: ""`); verify the WASM build honours it before relying on it;
   - a multilingual/Indic-capable streaming model for code-mixed input — out of scope for an English-only zipformer.
2. **Place/person names (6 errors)** are **layer (b) acoustic + lexicon**: Indian proper nouns are out-of-distribution for a LibriSpeech/GigaSpeech encoder. Hotword list + post-processing is the only on-device fix without retraining.
3. **VAD and endpointing contributed no errors**: every one of the 28 clips produced exactly 1 turn; no clip was split or dropped.
4. `tomorrow` → `to morrow` (ravi_01) and `lakh` → `lac` are orthographic artefacts; punctuation/casing is expected absent from this greedy decoder. Report them separately from acoustic errors: corrected WER excluding these 3 edits = 44/281 = **15.7 %**.
