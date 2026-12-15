# Real-microphone test log — en-IN speaker, streaming engine

First real-microphone session of the interactive PoC (not a fixture run). These are the UI turn cards as displayed, transcribed verbatim from the session console.

| Item | Value |
|---|---|
| Date | 2026-12-14 |
| Page | `poc/index.html` (interactive demo, mic mode, `mic:stream`) |
| Engine | sherpa-onnx streaming zipformer `en-2023-06-21`, int8, WASM SIMD, 1 thread |
| Settings at the time | threshold 0.5, **min silence 400 ms** (old page default), min speech 250 ms, pre-roll 300 ms, max utterance 30 s |
| Speaker | Indian English (Hyderabad), reading the test battery from the demo notes |
| Turns captured | 49 |

---

## 1. What the session shows

| Observation | Figure (from the session) | Verdict |
|---|---|---|
| VAD frame cost | 0.40–1.30 ms/frame | Same as bench (0.9–1.3 ms). Real-mic path adds no measurable VAD cost |
| End-to-end (last speech → final) | 416–420 ms on every turn | Healthy and constant: it equals the 400 ms `min silence` + one 32 ms frame + ASR finalisation (~2–17 ms). Changing `min silence` to 500 moves this to ~520 ms |
| ASR drain (endpoint → final, worker time) | 161–813 ms | Acceptable; the streaming decoder has already done most of the work before the endpoint |
| Live partials | Present on almost every turn | Streaming path works in mic mode; partials update while speaking |
| (no transcript) turns | 2 of 49 (1.0 s and 1.8 s audio) | Expected no-match path for noise/short bursts; ASR ran (219–319 ms) and returned empty — not a hang |
| First partial (UI label) | 75–1232 ms — high variance | **Instrumentation artefact** at the time of this run: the anchor used `performance.now()` when `speech-start` was processed, not the capture time of the frame, so main-thread queueing during pre-roll inflated it. Fixed after this session (see §4). Paced-bench value (496–664 ms p50) is the reference |

### Accuracy by test group

| Group | Examples from this session | Result |
|---|---|---|
| English sentences | "THE DRIVER SHOULD CALL ME WHEN HE REACHES TO THE GATE", "CAN YOU HEAR ME CLEARLY", "PLEASE BOOK A CAB TO BANGARAHILLS TO AIRPORT", "HELLO", "YES" | Recognised. Minor word errors only ("reaches to the gate" was said as such) |
| Indian English phonology (retroflex, dentalised th, v/w) | "THREE THIRTY THREE THIS SATURDAY", "SIX THIRTY TO MORROW", "FOURTEENTH OF DECEMB" | Accent handled when words are in vocabulary. "tomorrow" split into "TO MORROW"; word tails cut ("DECEMB", "THIR") |
| Indian place names | Telangana ✓ · HYDRABAD · BENGALOROO · SECONDRAB · KUNDABUR · S GATTIBOLI · BANGARA HILL / BANDARA HILL / BANGARAHILLS | Acoustically close, orthographically wrong: these names are not in the model's English lexicon. Same class of error as Whisper's "Bangeari Hills" |
| Acronyms / Indian loanwords | "YOPIA" / "YO P A" (UPI) · "OTHER" (Aadhaar) · "LEG" (lakh) · "THE FAIRIES" (the fare is) | Out-of-vocabulary failure — same root cause |
| Hinglish code-mixed | "YOPIA SAFENDERED BEJO" (UPI se five hundred bhejo) · "O CAB VOI LA CO BOLO GET BEHI ALCAL" (cab wale ko bolo gate pe aaye aur call kar dena) · "S MEIRA APPOINTMENT THURSDAY GO SCHEDULED KUR" (mera appointment Thursday ko reschedule karo) | 0/4 intelligible. Expected: model is LibriSpeech + GigaSpeech English-only |
| Digit strings | "NINE EIGHT SIX SIX ZERO FIVE ONE EIGHT TWO NINE" ✓ · fast sequences slip ("UM ABOUT … ONE YEAR TO NINE") | Digits come out as words (no ITN, as documented). Slow, separated digits are recognised reliably |
| Over-segmentation | "FOR SIX THIR" + "UKEB TO AIRPORT"; "BOOK IT FOR" + "OK FOUR SIX THIRTY TO MORROW"; "BOOK" / "A" / "CA" / "B CAB" | Caused by `min silence = 400`. 500–700 gives sentence-level turns (confirmed on fixtures; changed as the page default after this session) |

**Bottom line:** the VAD, endpointing and streaming-ASR plumbing work on a real Indian English microphone input with zero failures. The accuracy misses are vocabulary/lexicon misses of the en-US-trained streaming model — this is the en-IN gap the TDD already flags, now with first real-speaker evidence.

---

## 2. Raw transcript (49 turns, as displayed)

```
YOPIA SAFENDERED BEJO
2912 ms audio · VAD 1.10 ms/frame · ASR 523 ms · first partial 915 ms · end-to-end 418 ms · mic:stream
O CAB VOI LA CO BOLO GET BEHI ALCAL
4352 ms audio · VAD 0.90 ms/frame · ASR 757 ms · first partial 75 ms · end-to-end 418 ms · mic:stream
S MEIRA APPOINTMENT THURSDAY GO SCHEDULED KUR
4032 ms audio · VAD 0.50 ms/frame · ASR 649 ms · first partial 87 ms · end-to-end 418 ms · mic:stream
SEND ME TO LA GROPE'
2304 ms audio · VAD 0.80 ms/frame · ASR 470 ms · first partial 633 ms · end-to-end 418 ms · mic:stream
BANGARA HILL
1664 ms audio · VAD 0.50 ms/frame · ASR 359 ms · first partial 822 ms · end-to-end 417 ms · mic:stream
THREE THIRTY THREE THIS SATURDAY
2976 ms audio · VAD 0.90 ms/frame · ASR 534 ms · first partial 754 ms · end-to-end 418 ms · mic:stream
SEND ME TO GROWTH
2240 ms audio · VAD 0.50 ms/frame · ASR 377 ms · first partial 1010 ms · end-to-end 416 ms · mic:stream
SEND ME TEN LEG RUPEES
2400 ms audio · VAD 1.00 ms/frame · ASR 448 ms · first partial 822 ms · end-to-end 416 ms · mic:stream
PAY BY A YO P A MY OTHER IS LINGER
3616 ms audio · VAD 1.10 ms/frame · ASR 813 ms · first partial 914 ms · end-to-end 418 ms · mic:stream
TELANGANA
1472 ms audio · VAD 1.00 ms/frame · ASR 240 ms · first partial 716 ms · end-to-end 419 ms · mic:stream
BENGALOROO
1632 ms audio · VAD 0.60 ms/frame · ASR 263 ms · first partial 718 ms · end-to-end 416 ms · mic:stream
HYDRABAD
1536 ms audio · VAD 0.40 ms/frame · ASR 260 ms · first partial 630 ms · end-to-end 416 ms · mic:stream
AD HYDRAWAD
1472 ms audio · VAD 0.80 ms/frame · ASR 275 ms · first partial 97 ms · end-to-end 417 ms · mic:stream
SECONDRAB
1632 ms audio · VAD 0.50 ms/frame · ASR 307 ms · first partial 781 ms · end-to-end 416 ms · mic:stream
KUNDABUR
1376 ms audio · VAD 0.80 ms/frame · ASR 217 ms · first partial 539 ms · end-to-end 417 ms · mic:stream
S GATTIBOLI
1920 ms audio · VAD 1.00 ms/frame · ASR 327 ms · first partial 85 ms · end-to-end 417 ms · mic:stream
BANDARA HILL
1632 ms audio · VAD 1.00 ms/frame · ASR 275 ms · first partial 805 ms · end-to-end 419 ms · mic:stream
ER SEND IT TO FLAT FOUR ZERO TWO THIRD FLOOR
3744 ms audio · VAD 1.30 ms/frame · ASR 700 ms · first partial 113 ms · end-to-end 417 ms · mic:stream
FOURTEENTH OF DECEMB
1920 ms audio · VAD 1.00 ms/frame · ASR 300 ms · first partial 728 ms · end-to-end 418 ms · mic:stream
SIX THIRTY TO MORROW
2336 ms audio · VAD 0.60 ms/frame · ASR 421 ms · first partial 784 ms · end-to-end 416 ms · mic:stream
BOOK IT FOR
1536 ms audio · VAD 0.90 ms/frame · ASR 191 ms · first partial 690 ms · end-to-end 418 ms · mic:stream
OK FOUR SIX THIRTY TO MORROW
2944 ms audio · VAD 0.40 ms/frame · ASR 535 ms · first partial 749 ms · end-to-end 417 ms · mic:stream
THE FAIRIES FIVE HUNDRED RUPEES
2592 ms audio · VAD 0.50 ms/frame · ASR 529 ms · first partial 717 ms · end-to-end 418 ms · mic:stream
(no transcript)
1792 ms audio · VAD 0.50 ms/frame · ASR 319 ms · end-to-end 417 ms · mic:stream
NINE EIGHT SIX SIX ZERO FIVE ONE EIGHT TWO NINE
4960 ms audio · VAD 0.70 ms/frame · ASR 792 ms · first partial 913 ms · end-to-end 416 ms · mic:stream
MY PHONE NUMBER IS
1888 ms audio · VAD 0.50 ms/frame · ASR 320 ms · first partial 618 ms · end-to-end 418 ms · mic:stream
FIVE ONE EIGHT TO NINE
2176 ms audio · VAD 1.00 ms/frame · ASR 316 ms · first partial 662 ms · end-to-end 417 ms · mic:stream
NINE EIGHT SIX ZERO
3168 ms audio · VAD 1.10 ms/frame · ASR 523 ms · first partial 615 ms · end-to-end 417 ms · mic:stream
NINE EIGHT UM ABOUT SIX ZERO FIVE ONE YEAR TO NINE
4128 ms audio · VAD 0.80 ms/frame · ASR 662 ms · first partial 710 ms · end-to-end 418 ms · mic:stream
MY PHONE NUMBER IS
1952 ms audio · VAD 1.00 ms/frame · ASR 328 ms · first partial 848 ms · end-to-end 418 ms · mic:stream
THE DRIVER SHOULD CALL ME WHEN HE REACHES TO THE GATE
3808 ms audio · VAD 0.50 ms/frame · ASR 634 ms · first partial 947 ms · end-to-end 416 ms · mic:stream
I NEED RESCHEDULE MY APPOINTMENT
2912 ms audio · VAD 0.90 ms/frame · ASR 485 ms · first partial 614 ms · end-to-end 418 ms · mic:stream
HELLO
1152 ms audio · VAD 0.60 ms/frame · ASR 219 ms · first partial 792 ms · end-to-end 416 ms · mic:stream
AIRPORT
1376 ms audio · VAD 0.70 ms/frame · ASR 196 ms · first partial 851 ms · end-to-end 417 ms · mic:stream
TV OR DO
1376 ms audio · VAD 0.80 ms/frame · ASR 186 ms · first partial 909 ms · end-to-end 416 ms · mic:stream
TWO TWO
992 ms audio · VAD 1.10 ms/frame · ASR 216 ms · first partial 148 ms · end-to-end 418 ms · mic:stream
(no transcript)
1024 ms audio · VAD 0.40 ms/frame · ASR 219 ms · end-to-end 417 ms · mic:stream
B CAB
1152 ms audio · VAD 1.10 ms/frame · ASR 258 ms · first partial 94 ms · end-to-end 419 ms · mic:stream
CA
1056 ms audio · VAD 1.10 ms/frame · ASR 179 ms · first partial 539 ms · end-to-end 418 ms · mic:stream
A
1088 ms audio · VAD 1.00 ms/frame · ASR 161 ms · first partial 637 ms · end-to-end 418 ms · mic:stream
BOOK
1600 ms audio · VAD 1.00 ms/frame · ASR 268 ms · first partial 1232 ms · end-to-end 418 ms · mic:stream
TY BOUQUET CAB TO AIRPORT
2496 ms audio · VAD 0.50 ms/frame · ASR 520 ms · first partial 81 ms · end-to-end 417 ms · mic:stream
FOR SIX THIR
1696 ms audio · VAD 1.20 ms/frame · ASR 417 ms · first partial 885 ms · end-to-end 420 ms · mic:stream
UKEB TO AIRPORT
2336 ms audio · VAD 0.50 ms/frame · ASR 379 ms · first partial 620 ms · end-to-end 417 ms · mic:stream
AND MAKE IT THURSDAY SIX THIRTY A M
3488 ms audio · VAD 0.80 ms/frame · ASR 759 ms · first partial 906 ms · end-to-end 417 ms · mic:stream
PLEASE BOOK A CAB TO BANGARAHILLS TO AIRPORT
3936 ms audio · VAD 0.70 ms/frame · ASR 720 ms · first partial 645 ms · end-to-end 417 ms · mic:stream
YES
1120 ms audio · VAD 0.60 ms/frame · ASR 191 ms · first partial 751 ms · end-to-end 416 ms · mic:stream
CAN YOU HEAR ME CLEARLY
2144 ms audio · VAD 0.90 ms/frame · ASR 300 ms · first partial 627 ms · end-to-end 417 ms · mic:stream
HELLO
1184 ms audio · VAD 1.30 ms/frame · ASR 171 ms · first partial 827 ms · end-to-end 418 ms · mic:stream
```

---

## 3. What this does and does not change in the report

- Adds **real-microphone en-IN evidence** to `performance-report.md` §7.1 ("not en-IN speech" applied only to the fixture benchmarks). It does not produce a WER figure — there is no reference transcript alignment, only qualitative per-group verdicts.
- Confirms the streaming engine's known limits: no Indian-name lexicon, no Hinglish, no ITN.
- Confirms the VAD/endpointing/streaming pipeline is stable on a live mic (49 turns, no crash, no stuck state).

## 4. Changes made after this session

1. **`poc/index.html`** — default `min silence ms` is now **500** (was 400) to stop sentence over-segmentation on real speech.
2. **`poc/app.js`** — first-partial latency is now anchored to the **capture wall timestamp of the confirming frame** (`wallTs` attached in the worklet message handler; `lastFrameWallTs` passed into `sherpaStart`) instead of `performance.now()` at processing time. This removes the main-thread queueing inflation seen in this log (75–1232 ms spread). Residual spread is real: pre-roll can contain soft-speech onset before the threshold crossing, so the decoder may emit an earlier partial.

---

## 5. Run 2 — after the changes (min silence 500, capture-anchored first partial)

Same page/speaker, 47 turns. Raw transcript in §6.

| Observation | Run 1 (400 ms) | Run 2 (500 ms) |
|---|---|---|
| End-to-end | 416–420 ms | **512–515 ms** (expected: +100 ms silence policy) |
| VAD frame cost | 0.40–1.30 ms | 0.40–1.60 ms |
| ASR drain | 161–813 ms | 233–1548 ms (longer turns, same RTF class) |
| First partial | 75–1232 ms (mis-anchored) | 91–1039 ms, most turns 550–990 ms — now capture-anchored and therefore trustworthy |
| Long sentence | split into 2–3 turns | **single turn**: "PLEASE BOOK A CAB FROM BANGARA HILLS TO AIRPORT AND MAKE IT FOR SIX THIRTY TO MORROW MORNING" (7.42 s audio, one utterance, 1548 ms ASR drain) |
| Phone number | digits split across turns | **single turn**, exact: "MY PHONE NUMBER IS NINE EIGHT SEVEN SIX FIVE EXTENSION TWO FOUR" |
| Tail truncation | "FOURTEENTH OF DECEMB" | **"THE FOURTEENTH OF DECEMBER"** — fixed by the longer silence window |
| Place names | all phonetic guesses | **KONDAPUR ✓, BANJARA HILLS ✓**, GATCHIBOLI (Gachibowli), TELANGAN (Telangana), HYDRABAD, CICCANDRA BATH (Secunderabad), DANGALORO (Bengaluru) |
| Hinglish | 0/4 usable | 0/3 usable (marginal: "U P I SAY FIVE HUNDRED VEGO" now hears UPI) |
| Homophones | "THE FAIRIES" | "THE FAIR IS" / "THE FERRY'S" for "the fare is"; "CHICK" for "cheque" |
| New domain (Hyderabad real estate, fast phrases) | not tested | Heavy degradation beyond "HYDRABAD"/"REAL ESTATE" — domain adaptation needed |
| Barge-in | not tested | Speech captured while TTS was speaking; TTS-stop behaviour not verifiable from the transcript |

**Reading:** the endpointing change did exactly what it was meant to — sentence-level turns, longer complete utterances, no tail cuts. The capture-anchored first partial is now a valid number (~0.55–0.99 s typical in mic mode vs 0.50–0.66 s in the paced bench); the remaining gap is decode time spent on the main-thread feed loop, addressed next.

### Change 3 (after run 2)

**`poc/app.js`** — the streaming decoder feed is now **posted, not awaited**, both for pre-roll and for live frames: the worker processes `postMessage` FIFO, so ordering is preserved, while the VAD frame pump no longer stalls behind a decode step (this was ladder item 3b in `performance-report.md`). `sherpaFinish` keeps the utterance state alive until the `finish` result arrives so late feed responses still accumulate `decodeMs`. Verified in file mode (a_single.wav): 2/2 transcripts correct, 0 console errors. The mic-mode effect (expected: first partial closer to the paced-bench 0.5–0.7 s and fewer dropped frames under load) still needs a live re-test.

---

## 6. Raw transcript — Run 2 (47 turns)

Settings: threshold 0.5, **min silence 500 ms**, min speech 250 ms, pre-roll 300 ms, max utterance 30 s.

```
SEE CHANGE AND STREAM IS FOR MID SES
3232 ms audio · VAD 0.50 ms/frame · ASR 639 ms · first partial 911 ms · end-to-end 514 ms · mic:stream
TALK OVER YOURSELF RESH DOT WITH SENTENCE
3488 ms audio · VAD 0.80 ms/frame · ASR 656 ms · first partial 778 ms · end-to-end 513 ms · mic:stream
START SPEAKING WHILE THE DEMONSTITIUS IS TALKING
4224 ms audio · VAD 0.70 ms/frame · ASR 731 ms · first partial 1039 ms · end-to-end 512 ms · mic:stream
U P I SAY FIVE HUNDRED VEGO
2912 ms audio · VAD 0.80 ms/frame · ASR 534 ms · first partial 758 ms · end-to-end 513 ms · mic:stream
CABO LEIKU BOLO GATEWAY I ALKAL CARDENA
4704 ms audio · VAD 0.90 ms/frame · ASR 892 ms · first partial 599 ms · end-to-end 514 ms · mic:stream
O MEIR UP POINTS DECOR RICHE DUNKURO
3872 ms audio · VAD 0.70 ms/frame · ASR 692 ms · first partial 91 ms · end-to-end 514 ms · mic:stream
MEERA APPOINTMENT THURSDAY COURIER SHEDULGARO
3936 ms audio · VAD 0.50 ms/frame · ASR 689 ms · first partial 663 ms · end-to-end 514 ms · mic:stream
THE PRINCIPAL CALLED ABOUT THE CHICK
3232 ms audio · VAD 1.00 ms/frame · ASR 553 ms · first partial 658 ms · end-to-end 513 ms · mic:stream
CAKE GO HOME DON'T WAIT
3008 ms audio · VAD 0.40 ms/frame · ASR 578 ms · first partial 789 ms · end-to-end 513 ms · mic:stream
TOMATO BUTTER BUTTER BOTTLE DAUGHTER
3552 ms audio · VAD 0.70 ms/frame · ASR 712 ms · first partial 744 ms · end-to-end 514 ms · mic:stream
VERY WELL WE WILL WALK TO THE WATER COOLER
3360 ms audio · VAD 0.90 ms/frame · ASR 560 ms · first partial 884 ms · end-to-end 514 ms · mic:stream
THREE THIRTY THREE THIS THURSDAY
3296 ms audio · VAD 0.60 ms/frame · ASR 508 ms · first partial 940 ms · end-to-end 513 ms · mic:stream
SEND ME TO GROVE
2144 ms audio · VAD 0.50 ms/frame · ASR 401 ms · first partial 829 ms · end-to-end 513 ms · mic:stream
SEND ME TEN LEG RUPEES
2752 ms audio · VAD 0.80 ms/frame · ASR 453 ms · first partial 975 ms · end-to-end 514 ms · mic:stream
MY AUTHOR IS LINCOLN
2400 ms audio · VAD 0.50 ms/frame · ASR 492 ms · first partial 562 ms · end-to-end 512 ms · mic:stream
P Y R U P A
2176 ms audio · VAD 0.70 ms/frame · ASR 343 ms · first partial 696 ms · end-to-end 512 ms · mic:stream
TELANGAN
1472 ms audio · VAD 0.50 ms/frame · ASR 281 ms · first partial 551 ms · end-to-end 514 ms · mic:stream
DANGALORO
1664 ms audio · VAD 0.40 ms/frame · ASR 271 ms · first partial 884 ms · end-to-end 512 ms · mic:stream
HYDRABAD
1632 ms audio · VAD 0.60 ms/frame · ASR 340 ms · first partial 562 ms · end-to-end 513 ms · mic:stream
CICCANDRA BATH
1792 ms audio · VAD 0.40 ms/frame · ASR 322 ms · first partial 768 ms · end-to-end 513 ms · mic:stream
KONDAPUR
1504 ms audio · VAD 0.50 ms/frame · ASR 272 ms · first partial 589 ms · end-to-end 513 ms · mic:stream
GATCHIBOLI
1696 ms audio · VAD 0.50 ms/frame · ASR 317 ms · first partial 663 ms · end-to-end 515 ms · mic:stream
BANJARA HILLS
1728 ms audio · VAD 0.50 ms/frame · ASR 378 ms · first partial 756 ms · end-to-end 513 ms · mic:stream
SEND IT TO FLAT FOUR ZERO TWO THIRD FLOOR
4064 ms audio · VAD 1.60 ms/frame · ASR 690 ms · first partial 959 ms · end-to-end 515 ms · mic:stream
THE FOURTEENTH OF DECEMBER
2496 ms audio · VAD 0.90 ms/frame · ASR 437 ms · first partial 855 ms · end-to-end 513 ms · mic:stream
KIT FOR SIX THIRTY TO MORROW
3008 ms audio · VAD 0.80 ms/frame · ASR 497 ms · first partial 936 ms · end-to-end 512 ms · mic:stream
THE FAIR IS FIVE HUNDRED RUPEES
3296 ms audio · VAD 0.70 ms/frame · ASR 629 ms · first partial 691 ms · end-to-end 513 ms · mic:stream
THE FERRY'S FIVE HUNDRED RUPEES
2976 ms audio · VAD 0.50 ms/frame · ASR 548 ms · first partial 451 ms · end-to-end 514 ms · mic:stream
MY PHONE NUMBER IS NINE EIGHT SEVEN SIX FIVE EXTENSION TWO FOUR
6464 ms audio · VAD 0.50 ms/frame · ASR 1179 ms · first partial 781 ms · end-to-end 513 ms · mic:stream
YIDRABAD INVESTMENT PROPERTIES
3264 ms audio · VAD 0.60 ms/frame · ASR 520 ms · first partial 813 ms · end-to-end 514 ms · mic:stream
REAL ESTATE MEDIO TO
2368 ms audio · VAD 1.10 ms/frame · ASR 407 ms · first partial 987 ms · end-to-end 513 ms · mic:stream
LAND INVESTMENT TWO THOUSAND TWENTY FOUR
3520 ms audio · VAD 0.50 ms/frame · ASR 672 ms · first partial 889 ms · end-to-end 513 ms · mic:stream
BEST INVESTMENT OPPORTUNITIES HYDRABOVE LAST
4544 ms audio · VAD 0.40 ms/frame · ASR 823 ms · first partial 842 ms · end-to-end 513 ms · mic:stream
HYDRABAD PROPERTY MARKET
2688 ms audio · VAD 0.50 ms/frame · ASR 516 ms · first partial 632 ms · end-to-end 512 ms · mic:stream
PROPERTY INVESTMENT YRABAD REAL ESTATE DEVELOPMENT HYDRA WORLD
5824 ms audio · VAD 1.00 ms/frame · ASR 1073 ms · first partial 906 ms · end-to-end 515 ms · mic:stream
SADDA SHE WILL BE REAL ESTATE D T C P APPROVED BLOODS
4800 ms audio · VAD 0.60 ms/frame · ASR 961 ms · first partial 869 ms · end-to-end 513 ms · mic:stream
HYDRA BAH REAL ESTATE HE WISH TO MEET THE LAND'S HYDRAWAD MUMBAY HIGHWAY ENGLISHMEN
7040 ms audio · VAD 0.80 ms/frame · ASR 1324 ms · first partial 664 ms · end-to-end 515 ms · mic:stream
THE DRIVER SHOULD CALL ME WHEN HE REACHES THE GATE
3648 ms audio · VAD 0.80 ms/frame · ASR 670 ms · first partial 754 ms · end-to-end 514 ms · mic:stream
THE DRIVER SHOULD CALL ME WHEN HE MATCHES THE GATE
4192 ms audio · VAD 0.60 ms/frame · ASR 835 ms · first partial 771 ms · end-to-end 513 ms · mic:stream
I NEED TO RESCHEDULE MY APPOINTMENT
3328 ms audio · VAD 0.70 ms/frame · ASR 615 ms · first partial 554 ms · end-to-end 513 ms · mic:stream
HELLO
1280 ms audio · VAD 0.50 ms/frame · ASR 254 ms · first partial 512 ms · end-to-end 514 ms · mic:stream
FOR SIX THIRTY
1824 ms audio · VAD 0.90 ms/frame · ASR 272 ms · first partial 705 ms · end-to-end 514 ms · mic:stream
BOUQUET CAP TO THE AIRPORT
2656 ms audio · VAD 0.50 ms/frame · ASR 484 ms · first partial 743 ms · end-to-end 513 ms · mic:stream
PLEASE BOOK A CAB FROM BANGARA HILLS TO AIRPORT AND MAKE IT FOR SIX THIRTY TO MORROW MORNING
7424 ms audio · VAD 0.50 ms/frame · ASR 1548 ms · first partial 458 ms · end-to-end 513 ms · mic:stream
YES
1184 ms audio · VAD 0.50 ms/frame · ASR 233 ms · first partial 691 ms · end-to-end 513 ms · mic:stream
CAN YOU HEAR ME CLEARLY
2240 ms audio · VAD 0.50 ms/frame · ASR 512 ms · first partial 658 ms · end-to-end 513 ms · mic:stream
HELLO
1184 ms audio · VAD 0.60 ms/frame · ASR 240 ms · first partial 810 ms · end-to-end 513 ms · mic:stream
```

