"""Second half of the preparation, CPU: the folder made by stage1/train/prep.py from the same kept.jsonl -> the same clips with mood, mode, strength, pitch level and range, tilt, and with repaired voicing labels.
  python prep_ctrl.py KEPT.jsonl PREP_DIR OUT [SCRIPT.tsv]          OUT/train_aligned.pt, val_aligned.pt, controls.json (the table for speaking), prep_stats.json (last)
KEPT needs, beside what prep.py reads: "mood" (neutral happy sad excited cold bark), "mode" (storyteller assistant); "strength" (0 to 1.5, 1 = usual) is optional: without it the
column strength of SCRIPT (corpus/build_script.py: 1 light, 2 usual, 3 strong) counts, divided by 2; without both it is 1.
The way of speaking (normal, shout, whisper, soft) comes from the columns drive and made of KEPT (labels.way_of); a whisper clip gets no voiced frame and a constant pitch (labels.flat).
A column `split` (train, val) in SCRIPT decides what is held out, for BOTH students (they read this folder).  Without it the split of prep.py stays; that one draws single lines, and the halves of our lines come back about 3 times.  Exit 0 finished, 2 refused."""
import collections, csv, hashlib, json, os, sys
import train_ctrl as C, labels as L, torch
from common import outside_repo, refuse, save, write_json


def main(argv):
    kept, src, out, *script = argv; out = outside_repo(out); raw = open(kept, "rb").read(); st = json.load(open(src + "/prep_stats.json", encoding="utf8")); sha = lambda b: hashlib.sha256(b).hexdigest()[:16]
    if st["inputs"]["kept"] != sha(raw): refuse(f"{src} was not made from this {kept}")
    key = dict(st["inputs"], ctrl=sha(open(L.__file__, "rb").read() + open(L.tilt_label.__file__, "rb").read()), script=sha(open(script[0], "rb").read()) if script else "-"); ps = out + "/prep_stats.json"
    if os.path.exists(ps):
        if json.load(open(ps, encoding="utf8"))["inputs"] == key: print("PREP_CTRL_DONE (nothing to do)"); return 0
        refuse(f"{out} holds data from other inputs. Use a new folder")
    R = {r["id"]: r for r in map(json.loads, filter(str.strip, raw.decode("utf8").splitlines()))}; rows = list(csv.DictReader(open(script[0], encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE)) if script else []; G = {r["id"]: float(r["strength"]) / 2 for r in rows if r.get("strength")}
    for i, r in R.items(): r["strength"] = float(r.get("strength", G.get(i, 1)))
    bad = [i for i, r in R.items() if r.get("mood") not in L.MOODS or r.get("mode") not in L.MODES or not 0 <= r["strength"] <= 1.5 or r["mood"] != "neutral" and r["strength"] == 0]
    if bad: refuse(f"mood, mode or strength is missing or unknown: {len(bad)} ({' '.join(bad[:5])})")
    S = {k: torch.load(f"{src}/{k}_aligned.pt", weights_only=False) for k in ("train", "val")}; n = collections.Counter()
    ways = collections.Counter()
    for x in S["train"] + S["val"]:
        r = R[x["id"]]; x.update(mood=r["mood"], mode=r["mode"], strength=r["strength"], way=L.way_of(r)); ways[x["way"]] += 1
        if x["way"] == "whisper": x["prosody"] = L.flat(x["prosody"]); continue
        n["voiced"] += int((x["prosody"][:, 1] > .5).sum()); x["prosody"], k = L.repair_voicing(x); n["changed"] += k; n["clips"] += k > 0
    if (V := {r["id"]: r["split"] for r in rows if r.get("split")}):
        X = sorted(S["train"] + S["val"], key=lambda x: x["id"]); bad = [x["id"] for x in X if V.get(x["id"]) not in ("train", "val")]; bad and refuse(f"no split for {len(bad)} clips ({' '.join(bad[:5])})"); S = {k: [x for x in X if V[x["id"]] == k] for k in S}; hours = lambda X: round(sum(x["duration_sec"] for x in X) / 3600, 4)
        if min(map(len, S.values())) == 0: refuse("one side of the split is empty")
        st.update(train=len(S["train"]), val=len(S["val"]), train_hours=hours(S["train"]), val_hours=hours(S["val"]), split="column split of the script", held_out=dict(collections.Counter(x["mood"] for x in S["val"])))
    M = {k: [L.measure(x) for x in X] for k, X in S.items()}; T = L.fit(M["train"], [(x["mood"], x["mode"]) for x in S["train"]], [x["strength"] for x in S["train"]], [x["way"] for x in S["train"]])          # the table is made without the held-out clips
    if gone := sorted({L.group(x["mood"], x["mode"], x["way"]) for k in S for x, m in zip(S[k], M[k]) if m} - set(T["usual"])): refuse(f"held out but never trained: {gone}")
    R1 = {x["id"]: None if x["way"] == "whisper" else L.tilt_label.r1(x["wave_int16"], 24000) for k in S for x in S[k]}          # the treated clip, as prep.py stored it
    for k in S:
        for x in S[k]: x["r1"] = R1[x["id"]]          # student M reads it from here instead of measuring it again in every turn
    T["tilt"] = L.tilt_label.fit([R1[x["id"]] for x in S["train"]], [L.group(x["mood"], x["mode"], x["way"]) for x in S["train"]])
    for k, X in S.items():
        for x, m in zip(X, M[k]): x["control"] = L.of_clip(m, x["mood"], x["mode"], x["strength"], T, x["way"], R1[x["id"]])
    os.makedirs(out, exist_ok=True); [save(X, f"{out}/{k}_aligned.pt") for k, X in S.items()]; write_json(out + "/controls.json", T)
    write_json(ps, dict(st, inputs=key, without_tilt=sum(v is None for v in R1.values()), ways=dict(ways), voicing_repaired=dict(n), too_little_voice=sum(m is None for k in M for m in M[k]), groups=T["clips"], strengths=dict(collections.Counter(f"{x['mood']} {x['strength']:g}" for x in S["train"])))); print(json.dumps(dict(n), indent=None), json.dumps(T["unit"]), T["clips"]); print("PREP_CTRL_DONE"); return 0


if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
