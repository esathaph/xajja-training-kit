// const v = await voice_open(voiceBytes[, engineBytes]); v.start(phoneme_ids, tone_ids, syl_pos, speed[, control, seed]); v.next() -> Float32Array (24 kHz, yours to keep) or null.
// const f = v.finish(settings); f(samples) -> [left, right], 20 ms behind; f(null) -> the rest and the room after it. One f for a whole text. Off unless you use it.
// The engine is engine.wasm.gz beside this file, unless its bytes are given.
export const standIn = false;
const near = async () => {
  const url = new URL("engine.wasm.gz", import.meta.url);
  if (url.protocol === "file:") return (await import("node:fs")).readFileSync(url);
  const r = await fetch(url);
  if (!r.ok) throw new Error(`engine.wasm.gz: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
};
export async function voice_open(bytes, wasm) {
  wasm ??= await near();
  if (wasm[0] === 0x1f) wasm = await new Response(new Blob([wasm]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  const x = (await WebAssembly.instantiate(wasm)).instance.exports;
  const lend = (b, use) => { const p = x.mem(b.length) >>> 0; new Uint8Array(x.memory.buffer).set(b, p); const r = use(p); x.drop_mem(p, b.length); return r; };
  const v = lend(bytes, (p) => x.voice_open(p, bytes.length));
  if (!v) throw new Error("voice.bin is damaged");
  return {
    start(phonemes, tones, places, speed = 1, control, seed = 1) {
      if (x.dials(v)) {
        const c = Float32Array.from({ length: x.dials(v) }, (_, i) => control?.[i] ?? 0);
        lend(new Uint8Array(c.buffer), (p) => x.control(v, p, seed));
      }
      const n = phonemes.length, ids = Uint8Array.from({ length: 3 * n }, (_, i) => [phonemes, tones, places][i % 3][(i / 3) | 0]);
      if (!lend(ids, (p) => x.start(v, p, n, speed))) throw new Error("cannot speak this: unknown symbol, over 1024 symbols, or a speed outside 0.25 to 4");
    },
    next() {
      const n = x.next(v);
      return n ? new Float32Array(x.memory.buffer, x.samples(v) >>> 0, n).slice() : null;
    },
    finish(settings) {
      const c = Float64Array.from(settings), f = lend(new Uint8Array(c.buffer), (p) => x.finish_new(p, c.length));
      if (!f) throw new Error("settings of the finish");
      return (samples) => {
        const b = samples ?? new Float32Array(2), n = lend(new Uint8Array(b.buffer, b.byteOffset, b.byteLength), (p) => x.finish_run(f, p, samples ? b.length : 0, !samples));
        const y = new Float32Array(x.memory.buffer, x.finish_samples(f) >>> 0, n), ears = [new Float32Array(n / 2), new Float32Array(n / 2)];
        for (let i = 0; i < n; i++) ears[i & 1][i >> 1] = y[i];
        if (!samples) x.finish_drop(f);
        return ears;
      };
    },
    memory: () => x.memory.buffer.byteLength,
  };
}
