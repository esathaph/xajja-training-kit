// Thai text -> WAV file, offline, one thread. Needs Node 18 or newer and nothing else.
//   node example/speak.mjs OUT.wav "สวัสดีครับ" [SPEED 0.25 to 4]
import { readFileSync, writeFileSync } from "node:fs";
import { open } from "../js/tinyfront.mjs"; // text -> sounds and tones
import { read, WHY } from "../js/read.mjs"; // long text -> pieces, and what cannot be read
import { voice_open } from "../js/voice.mjs"; // sounds and tones -> speech
import { RATE, wav } from "../js/sound.mjs"; // speech -> WAV, marked as synthetic

const [out, text, speed = "1"] = process.argv.slice(2);
if (!out || !text?.trim() || !(+speed >= 0.25 && +speed <= 4)) {
  console.error('node example/speak.mjs OUT.wav "Thai text" [speed 0.25 to 4]');
  process.exit(2);
}
const file = (name) => {
  const b = readFileSync(new URL(`../${name}`, import.meta.url));
  if (b.subarray(0, 7).toString() === "version") throw new Error(`${name} is only a Git LFS pointer: run "git lfs pull", or download the file itself`);
  return new Uint8Array(b);
};
const say = await open(file("js/tinyfront.wasm.gz"), file("words/words.bin"));
const voice = await voice_open(file("voice.bin"));

const { pieces, refused, skipped } = read(text, say), blocks = [];
for (const piece of pieces) {
  voice.start(...piece, +speed);
  for (let samples; (samples = voice.next()); ) blocks.push(samples); // 24 kHz, -1 to 1; each block could be played at once
}
for (const [part, why] of refused) console.error(`not read: ${part} (${WHY[why] ?? why})`);
if (skipped.length) console.error(`skipped: ${skipped.join(" ")}`);
if (!blocks.length) {
  console.error("nothing to say");
  process.exit(1);
}
writeFileSync(out, new Uint8Array(await wav(blocks).arrayBuffer()));
console.log(`${out}: ${(blocks.reduce((n, b) => n + b.length, 0) / RATE).toFixed(2)} s`);
process.exitCode = refused.length || skipped.length ? 1 : 0;
