/*
 * Streaming VAD state machine. Framework-free, testable, no timers:
 * every pushFrame() advances the machine and returns zero or more events.
 *
 * States: IDLE -> SPEECH_STARTED -> SPEECH_ACTIVE -> RECOGNISING -> IDLE
 * Hysteresis: a start needs cfg.confirmFrames consecutive frames above
 * threshold; an end needs cfg.minSilenceMs of sub-threshold audio.
 */
export const FRAME_MS = 32; // 512 samples @ 16 kHz

export class VadEngine {
  constructor(opts = {}) {
    this.cfg = {
      threshold: 0.5,
      negThreshold: 0.35,
      confirmFrames: 2,
      minSpeechMs: 250,
      minSilenceMs: 400,
      maxUtteranceMs: 30000,
      prerollMs: 300,
      adaptive: true, // raise the start threshold above a learned background floor
      sampleRate: 16000,
      frameSamples: 512,
      ...opts,
    };
    this.noiseFloor = 0; // EMA of speech probability while IDLE (background level)
    this.state = "IDLE";
    this.preRoll = [];
    this.preRollFrames = Math.ceil(this.cfg.prerollMs / FRAME_MS);
    this.utterance = [];
    this.speechMs = 0;
    this.silenceMs = 0;
    this.aboveCount = 0;
    this.framesSeen = 0;
    this.utteranceStartTs = null; // audio-clock ms of first speech frame
    this.utteranceFrames = 0;
    this.stats = { frames: 0, speechFrames: 0, falseStarts: 0, discarded: 0, maxUtteranceCuts: 0 };
  }

  reset() {
    this.state = "IDLE";
    this.preRoll = [];
    this.utterance = [];
    this.speechMs = 0;
    this.silenceMs = 0;
    this.aboveCount = 0;
    this.utteranceStartTs = null;
    this.utteranceFrames = 0;
  }

  /** Effective start threshold: base threshold, lifted by the learned noise floor (+0.15, capped 0.75). */
  startThreshold() {
    if (!this.cfg.adaptive) return this.cfg.threshold;
    return Math.min(0.75, Math.max(this.cfg.threshold, this.noiseFloor + 0.15));
  }

  /**
   * @param {Float32Array} frame 512 samples @ 16 kHz
   * @param {number} prob Silero speech probability for this frame
   * @param {number} tFrameMs audio-clock timestamp of the frame start
   * @returns {Array<object>} events
   */
  pushFrame(frame, prob, tFrameMs) {
    const events = [];
    this.framesSeen += 1;
    this.stats.frames += 1;
    const voiced = prob >= this.cfg.threshold;
    const quiet = prob < this.cfg.negThreshold;

    if (this.state === "IDLE") {
      // bounded pre-roll
      this.preRoll.push(frame);
      if (this.preRoll.length > this.preRollFrames) this.preRoll.shift();

      // Background-floor estimate: slow EMA of the probability while no speech is
      // confirmed, clamped so a brief speech burst cannot drag it up quickly.
      if (this.cfg.adaptive) {
        this.noiseFloor += (Math.min(prob, 0.6) - this.noiseFloor) * 0.02;
      }
      const startThr = this.startThreshold();
      const startVoiced = prob >= startThr;

      if (startVoiced) {
        this.aboveCount += 1;
        if (this.aboveCount >= this.cfg.confirmFrames) {
          this.state = "SPEECH_STARTED";
          this.speechMs = this.aboveCount * FRAME_MS;
          this.utteranceStartTs = tFrameMs - (this.aboveCount - 1) * FRAME_MS;
          // preRoll already contains every frame up to and including this one
          this.utterance = this.preRoll.slice();
          this.utteranceFrames = this.utterance.length;
          this.silenceMs = 0;
          this.preRoll = [];
          events.push({
            type: "speech-start",
            audioTs: this.utteranceStartTs,
            confirmedAtTs: tFrameMs,
            prob,
            threshold: startThr,
            noiseFloor: this.noiseFloor,
            preRollFrames: Math.max(0, this.utterance.length - this.aboveCount),
          });
        }
      } else {
        this.aboveCount = 0; // any non-voiced frame breaks the confirmation run
      }
      return events;
    }

    // In speech
    this.stats.speechFrames += 1;
    this.utterance.push(frame);
    this.utteranceFrames += 1;
    if (voiced) {
      this.speechMs += FRAME_MS;
      this.silenceMs = 0;
    } else if (quiet) {
      this.silenceMs += FRAME_MS;
    } else {
      // hysteresis band: hold, do not accumulate silence
    }

    if (this.state === "SPEECH_STARTED" && this.speechMs >= this.cfg.minSpeechMs) {
      this.state = "SPEECH_ACTIVE";
      events.push({ type: "speech-active", audioTs: tFrameMs, speechMs: this.speechMs });
    }

    const tooLong = this.speechMs + this.silenceMs >= this.cfg.maxUtteranceMs;
    const ended = this.silenceMs >= this.cfg.minSilenceMs;

    if (ended || tooLong) {
      const audio = concatF32(this.utterance);
      const endTs = tFrameMs - this.silenceMs;
      if (this.speechMs < this.cfg.minSpeechMs) {
        this.stats.discarded += 1;
        events.push({ type: "utterance-discarded", reason: "too-short", speechMs: this.speechMs, audioTs: endTs });
        this.reset();
        return events;
      }
      if (tooLong && !ended) this.stats.maxUtteranceCuts += 1;
      events.push({
        type: "utterance-end",
        reason: ended ? "silence" : "max-duration",
        audio,
        audioStartTs: this.utteranceStartTs,
        audioEndTs: endTs,
        speechMs: this.speechMs,
        trailingSilenceMs: this.silenceMs,
        durationMs: audio.length / 16,
      });
      this.reset();
    }
    return events;
  }
}

export function concatF32(chunks) {
  let n = 0;
  for (const c of chunks) n += c.length;
  const out = new Float32Array(n);
  let o = 0;
  for (const c of chunks) {
    out.set(c, o);
    o += c.length;
  }
  return out;
}

export function percentile(values, p) {
  if (!values.length) return NaN;
  const a = [...values].sort((x, y) => x - y);
  const idx = Math.min(a.length - 1, Math.max(0, Math.ceil((p / 100) * a.length) - 1));
  return a[idx];
}
