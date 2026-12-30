"""make_data_anu.py OUT --voice KANGWAN.pt --data CTRL_DIR --texts TEXTS [--each 1000]: training data of the small voice Anu. The large voice speaks your sentences; its own symbols, lengths,
pitch, voicing and energy become the labels, so no aligner and no pitch tracker is needed. CPU.
CTRL_DIR = a folder of prep_ctrl.py: its clips (without the whispers) join the data, its dials are copied, and each spoken sentence takes the dials of one of them of the same way of speaking.
TEXTS: one sentence per line; use sentences you may train on. Our recipe: 1,000 sentences for each way of speaking present (neutral, sad, excited, bark, shout).
OUT gets train_aligned.pt, val_aligned.pt, controls.json, prep_stats.json: what train_anu.py reads."""
import argparse, hashlib, json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); S5 = H + "/../sprint5_expressive"
sys.path[:0] = [S5 + "/anu", S5 + "/spoken_forms"]
import numpy as np, torch
import train_anu as Z, prep
from student_text import student_text
from audio import limit
from thai_frontend import phonemize, G2PError, NormalizeError

GROUPS = ("neutral", "sad", "excited", "bark", "shout")
kind = lambda x: x["way"] if x["way"] != "normal" else x["mood"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out"); p.add_argument("--voice", required=True); p.add_argument("--data", required=True); p.add_argument("--texts", required=True); p.add_argument("--each", type=int, default=1000)
    a = p.parse_args(); O = Z.C.common.outside_repo(a.out); os.makedirs(O, exist_ok=True)
    S = {s: [x for x in torch.load(f"{a.data}/{s}_aligned.pt", weights_only=False) if x["way"] != "whisper"] for s in ("train", "val")}
    D = {g: [x["control"] for x in S["train"] if kind(x) == g] for g in GROUPS}; groups = [g for g in GROUPS if D[g]]
    texts = [t for t in open(a.texts, encoding="utf-8-sig").read().split("\n") if t.strip()][:a.each * len(groups)]
    m, _ = Z.C.load(a.voice); m.hush = True; mel = Z.U.SpectralLoss(24000); said = []; no = {}
    for j, t in enumerate(texts):
        h = int(hashlib.sha256(t.encode()).hexdigest()[:12], 16); g = groups[j % len(groups)]; c = D[g][h % len(D[g])]; torch.manual_seed(h % 2 ** 31)
        try: u = phonemize(student_text(t))
        except (G2PError, NormalizeError): no["reading"] = no.get("reading", 0) + 1; continue
        with torch.no_grad():
            P = lambda x: torch.tensor([list(x)]); v = torch.tensor([c], dtype=torch.float32)
            ids = P(u.phoneme_ids), P(u.tone_ids), P(u.syl_pos), torch.tensor([len(u.phoneme_ids)])
            w, d, f = m.synthesize(*ids, voice_ids=v); q, tm = m.encode(*ids, v); fr, fm, _ = m.expand(q, d, tm, v); pr = m.hard_prosody(m.predict_prosody(fr, fm)[1])[0]; n = int(f[0])
            if not 60 <= n <= 1200: no["frames"] = no.get("frames", 0) + 1; continue
            w = limit(w[0, :n * 256].numpy())[0]; M = mel.log_mel(torch.from_numpy(np.asarray(w, np.float32))[None])[0].T[:n].half()
        x = dict(id=f"kw_{j:06d}", text=t, voice="M2", phoneme_ids=torch.tensor(u.phoneme_ids, dtype=torch.int16), tone_ids=torch.tensor(u.tone_ids, dtype=torch.int8), syl_pos=torch.tensor(u.syl_pos, dtype=torch.int8),
                 durations=d[0].to(torch.int16), frames=n, duration_sec=round(n * 256 / 24000, 3), voice_id=0, wave_int16=(np.clip(w, -1, 1) * 32767).astype(np.int16), mel_fp16=M, prosody=pr.float().clone(),
                 control=list(c), mood="neutral" if g == "shout" else g, way="shout" if g == "shout" else "normal")
        prep.check_item(x); said.append(x)
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
    st = json.load(open(a.data + "/prep_stats.json", encoding="utf8"))
    st.update(train=len(S["train"]) + len(said), val=len(S["val"]), inputs=dict(st["inputs"], voice=sha(a.voice), texts=sha(a.texts)))
    Z.C.common.save(S["train"] + said, O + "/train_aligned.pt"); Z.C.common.save(S["val"], O + "/val_aligned.pt")
    Z.C.common.write_json(O + "/controls.json", json.load(open(a.data + "/controls.json"))); Z.C.common.write_json(O + "/prep_stats.json", st)
    print(f"{len(S['train'])} clips of the data folder + {len(said)} spoken by the voice, held out {len(S['val'])}, left out {no}")


if __name__ == "__main__": main()
