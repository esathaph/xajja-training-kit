"""make_table.py TEXTS OUT.tsv [--spoken] [--prefix s]: the sentence table that gen.py, qc_small.py and prep.py read.
TEXTS: one sentence per line, or a TSV with a header that has `text` and optionally `id`, `block`, `mood`, `mode`, `strength`, `split`.
--spoken: write เขา (he, she), ไหม (question) and ฉัน as they are said (เค้า, มั้ย, ชั้น): the form the voices with feelings (Kangwan, Anu) learnt. Check the result by eye."""
import argparse, csv, os, sys
H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H + "/../sprint4_tiny/stage0/frontend", H + "/../sprint5_expressive/spoken_forms"]
from thai_frontend import manifest_fields, NormalizeError

COLS = "id n block text teacher_text mood mode strength split".split()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("texts"); p.add_argument("out"); p.add_argument("--spoken", action="store_true"); p.add_argument("--prefix", default="s")
    a = p.parse_args()
    lines = [l for l in open(a.texts, encoding="utf-8-sig").read().split("\n") if l.strip()]
    if "text" in lines[0].split("\t"): rows = list(csv.DictReader(lines, delimiter="\t", quoting=csv.QUOTE_NONE))
    else: rows = [{"text": l} for l in lines]
    if a.spoken: from student_text import student_text
    out, bad = [], 0
    for n, r in enumerate(rows, 1):
        try:
            raw = student_text(r["text"]) if a.spoken else r["text"]
            m = manifest_fields(raw)
        except NormalizeError as e:
            print(f"line {n} left out: {e}"); bad += 1; continue
        row = dict(id=r.get("id") or f"{a.prefix}{n:06d}", n=n, block=r.get("block") or 1, mood=r.get("mood") or "neutral", mode=r.get("mode") or "storyteller",
                   strength=r.get("strength") or "", split=r.get("split") or "", **m)
        out.append(row)
    with open(a.out, "w", encoding="utf8") as f:
        cols = [c for c in COLS if c not in ("strength", "split") or any(r[c] != "" for r in out)]
        f.write("\t".join(cols) + "\n" + "".join("\t".join(str(r[c]) for c in cols) + "\n" for r in out))
    print(f"{a.out}: {len(out)} sentences, {bad} left out")


if __name__ == "__main__": main()
