// node node.mjs FOLDER OUT_DIR [REPEAT] < IDS.txt      the web module in Node: same input and output as the program in ../src/main.rs (OUT_DIR "-" writes nothing)
import fs from "node:fs";
import path from "node:path";
const [dir, out, repeat = 1] = process.argv.slice(2), ms = () => performance.now();
const { voice_open } = await import(path.resolve(dir, "voice.mjs"));
let t = ms();
const v = await voice_open(fs.readFileSync(`${dir}/voice.bin`));
console.error(JSON.stringify({ open_ms: +(ms() - t).toFixed(1) }));
fs.readFileSync(0, "utf8").trim().split("\n").forEach((line, k) => {
  const ids = line.trim().split(/\s+/).map(Number), take = (k) => ids.filter((_, i) => i % 3 === k), best = [1e9, 1e9, 1e9];
  let once, all;
  for (let r = 0; r < repeat; r++) {
    all = []; t = ms();
    v.start(take(0), take(1), take(2), 1);
    const now = [ms() - t];
    for (let x; (x = v.next()); all.push(x)) now[1] ??= ms() - t;
    now[2] = ms() - t;
    once ??= now;
    now.forEach((x, i) => (best[i] = Math.min(best[i], x)));
  }
  const y = new Float32Array(all.reduce((n, x) => n + x.length, 0));
  all.reduce((n, x) => (y.set(x, n), n + x.length), 0);
  const f = (x) => +x.toFixed(2);
  console.log(JSON.stringify({ seconds: f(y.length / 24000), start_ms: f(best[0]), first_ms: f(best[1]), all_ms: f(best[2]), once_first_ms: f(once[1]), once_all_ms: f(once[2]), pieces: all.length }));
  if (out !== "-") fs.writeFileSync(`${out}/${k}.f32`, y);
});
console.error(JSON.stringify({ memory_mb: v.memory() / 1e6 }));
