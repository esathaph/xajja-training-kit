// Sound out: blocks joined without gaps, and the WAV file.
export const RATE = 24000;
const LEAD = 0.03; // s between "now" and the first block, so that the sound card does not miss its start

/** Blocks of one text, one behind the other to the exact sample. ctx must run at RATE, or the joins would click. */
export class Line {
  gaps = 0; first = null; n = 0; // first: when the first audible sample plays, s on the clock of ctx
  constructor(ctx, ended = () => {}) {
    this.ctx = ctx; this.ended = ended; this.live = new Set();
    this.gain = ctx.createGain(); this.gain.connect(ctx.destination);
    this.t0 = null;
  }
  get ahead() { return this.t0 === null ? 0 : this.t0 + this.n / RATE - this.ctx.currentTime; }
  add(samples) {
    if (this.t0 === null || this.ahead < 0.003) {
      this.gaps += this.t0 !== null;
      this.t0 = Math.ceil((this.ctx.currentTime + LEAD) * RATE) / RATE;
      this.n = 0;
    }
    if (this.first === null) {
      const k = samples.findIndex((x) => Math.abs(x) > 0.01);
      if (k >= 0) this.first = this.t0 + (this.n + k) / RATE;
    }
    const b = this.ctx.createBuffer(1, samples.length, RATE), s = this.ctx.createBufferSource();
    b.copyToChannel(samples, 0);
    s.buffer = b;
    s.connect(this.gain);
    s.onended = () => { this.live.delete(s); this.ended(); };
    s.start(this.t0 + this.n / RATE);
    this.live.add(s);
    this.n += samples.length;
  }
  stop() {
    this.ended = () => {};
    this.gain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.01);
    for (const s of this.live) s.stop(this.ctx.currentTime + 0.06);
  }
}

/** 16-bit mono WAV with a note inside that a computer made the voice. */
export function wav(blocks) {
  const n = blocks.reduce((a, b) => a + b.length, 0), note = "Synthetic speech, made by a computer\0".padEnd(38, "\0");
  const v = new DataView(new ArrayBuffer(44 + 2 * n + 20 + note.length));
  let p = 0;
  const str = (s) => { for (const c of s) v.setUint8(p++, c.charCodeAt(0)); };
  const u32 = (x) => { v.setUint32(p, x, true); p += 4; }, u16 = (x) => { v.setInt16(p, x, true); p += 2; };
  str("RIFF"); u32(v.byteLength - 8); str("WAVEfmt "); u32(16); u16(1); u16(1); u32(RATE); u32(2 * RATE); u16(2); u16(16);
  str("data"); u32(2 * n);
  for (const b of blocks) for (const x of b) u16(Math.round(Math.max(-1, Math.min(1, x)) * 32767));
  str("LIST"); u32(12 + note.length); str("INFOICMT"); u32(note.length); str(note);
  return new Blob([v], { type: "audio/wav" });
}
