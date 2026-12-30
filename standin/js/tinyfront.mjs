// const say = await open(wasmBytes, wordsBytes); say("สวัสดี") -> {phonemes, tones, places} or {refusal: kind}
// open() also takes a gzip-packed wasm file, which browsers and Node unpack themselves.
export async function open(wasm, words) {
  if (wasm[0] === 0x1f) wasm = await new Response(new Blob([wasm]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  const x = (await WebAssembly.instantiate(wasm)).instance.exports;
  const put = (b) => { const p = x.mem(b.length) >>> 0; new Uint8Array(x.memory.buffer).set(b, p); return p; };
  const p = put(words), data = x.load(p, words.length);
  x.drop_mem(p, words.length);
  if (!data) throw new Error("words.bin is damaged");
  const say = (text) => {
    const b = new TextEncoder().encode(text), q = put(b), r = x.speak(data, q, b.length) >>> 0;
    const head = new DataView(x.memory.buffer).getUint32(r, true), bad = head >= 2 ** 31, n = bad ? head - 2 ** 31 : 3 * head;
    const u = new Uint8Array(x.memory.buffer).slice(r + 4, r + 4 + n), take = (k) => Array.from({ length: head }, (_, i) => u[3 * i + k]);
    x.drop_mem(q, b.length);
    x.drop_mem(r, n + 4);
    return bad ? { refusal: new TextDecoder().decode(u) } : { phonemes: take(0), tones: take(1), places: take(2) };
  };
  say.memory = () => x.memory.buffer.byteLength;
  return say;
}
