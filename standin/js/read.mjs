// Text -> pieces of ids for the voice, and what had to be left out. say(text) is the front end (tinyfront.mjs).
export async function get(name) {
  const r = await fetch(name);
  if (!r.ok) throw new Error(`${name}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}
export const MAX_TEXT = 5000, MAX_DIGITS = 50;
const MIN = 20, MAX = 110; // symbols in one piece; the training clips have 15 to 159, 95 % of them at most 101
const BOS = 1, EOS = 2, SP = 3, COMMA = 4, STOP = 5, SEMI = 8, PHR = 11; // 5 6 7 = . ? !   8 9 10 = ; : dash

// characters the front end refuses wherever they stand
export const BAD = /[^\t-\r -"$-;?-[\]_-{}~\x85\xa0£¥«\xad°»À-öø-ſ\u0300-\u036fก-ู฿-ํ\u1ea0-\u1ef9\u2000-\u200d–—‘’“”„…\u2028\u2029\u202f\u205f\u2060€\u212a\u3000\ufe0f\ufeff\p{Nd}]/gu;
// and those it reads only beside a number or a Latin letter; tried after a refusal
const LOOSE = /(?<!\p{Nd} ?)[/$%£¥°€฿](?! ?\p{Nd}|ชม|h\b)|ํ(?!า)|(?<![A-Za-zÀ-ſ\u0300-\u036f])[\u0300-\u036f]/gu;
const LONG = new RegExp(`\\p{Nd}{${MAX_DIGITS + 1}}`, "u");
// a space between two words, never beside a number, a dash or ๆ: a cut there cannot change a reading
const GAP = /(?<=[\p{L}\p{M}]) +(?=(?!ๆ)\p{L})|(?<=[?!;]) +/u;

export const WHY = {
  long_number: `ตัวเลขติดกันเกิน ${MAX_DIGITS} หลัก`,
  url_or_email: "เป็นที่อยู่เว็บหรืออีเมล ลองเขียนเป็นคำพูด",
  ambiguous_dash: "ขีดนี้อ่านได้หลายแบบ ลองเขียนเป็นคำ เช่น ถึง หรือ ลบ",
  ambiguous_time: "เวลานี้อ่านได้หลายแบบ ลองเขียนเป็นคำ",
  bad_date: "ไม่มีวันที่นี้ในปฏิทิน",
  bad_time: "ไม่มีเวลานี้",
  ambiguous_abbreviation: "ตัวย่อนี้อ่านได้หลายแบบ ลองเขียนคำเต็ม",
  unknown_abbreviation: "ไม่รู้จักตัวย่อนี้ ลองเขียนคำเต็ม",
  unknown_latin_word: "อ่านคำอังกฤษนี้ไม่ได้ ลองเขียนเป็นอักษรไทย",
  broken_spelling: "สระหรือวรรณยุกต์อยู่ผิดที่",
  repeat_without_word: "ไม้ยมกไม่มีคำอยู่ข้างหน้า",
  no_pronunciation: "ไม่รู้คำอ่านของคำนี้ ลองเขียนตามเสียง",
  unreadable_character: "มีเครื่องหมายที่อ่านไม่ได้",
};
WHY.unknown_symbol = WHY.no_pronunciation;
const EMPTY = new Set(["nothing_to_say", "no_words"]);

/** One reading -> pieces of at most MAX symbols, cut after a sentence, else at a pause, else between words. */
export function split({ phonemes: p, tones, places }) {
  const out = [], end = p.length - 1;
  for (let i = 1; i < end;) {
    let e = end;
    for (let k = i + MIN; k < Math.min(end, i + MAX); k++) if (p[k] >= STOP && p[k] < SEMI) { e = k + 1; break; }
    if (e - i > MAX) {
      const want = i + (end - i) / Math.ceil((end - i) / MAX);
      const near = (ok) => {
        let best = 0;
        for (let k = i + MIN; k <= i + MAX; k++) if (ok(k) && Math.abs(k - want) < Math.abs(best - want)) best = k;
        return best;
      };
      e = near((k) => p[k] === PHR || p[k] === COMMA || (p[k] >= SEMI && p[k] < PHR)) || near((k) => p[k] === SP) || near((k) => places[k] === 0) || i + MAX;
    }
    if (tones.slice(i, e).some((t) => t)) {
      const cut = (a, x, y) => Uint8Array.from([x, ...a.slice(i, e), y]);
      out.push([cut(p, BOS, EOS), cut(tones, 0, 0), cut(places, 3, 3)]);
    }
    i = e;
    while (i < end && places[i] === 3) i++; // the pause at the cut
  }
  return out;
}

/** -> { pieces: [[phoneme ids, tone ids, places]...], refused: [[text, kind]...], skipped: [characters] } */
export function read(text, say) {
  const pieces = [], refused = [], skipped = new Set();
  const drop = (t, what) => t.replace(what, (c) => (skipped.add(c), /\p{M}/u.test(c) ? "" : " "));
  const tell = (t) => {
    if (LONG.test(t)) return { refusal: "long_number" };
    const r = say(t);
    return r.refusal === "unreadable_character" ? say(drop(t, LOOSE)) : r;
  };
  const add = (t) => {
    const r = tell(t);
    if (!r.refusal) pieces.push(...split(r));
    else if (!EMPTY.has(r.refusal)) refused.push([t.trim(), r.refusal]);
  };
  for (const line of drop(text, BAD).split(/[\n\r\x85\u2028\u2029]+/)) {
    const r = tell(line);
    if (!r.refusal) { pieces.push(...split(r)); continue; }
    if (EMPTY.has(r.refusal)) continue;
    let good = ""; // leave out only the words that are refused
    for (const part of line.split(GAP)) {
      const q = tell(part).refusal;
      if (!q) { good += part + " "; continue; }
      if (good) add(good);
      good = "";
      if (!EMPTY.has(q)) refused.push([part.trim(), q]);
    }
    if (good) add(good);
  }
  return { pieces, refused, skipped: [...skipped] };
}
