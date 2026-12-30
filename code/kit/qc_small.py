"""qc_small.py DIR --text TABLE.tsv [--asr-model DIR_OR_HUB_ID | --no-asr]: a small quality check of the teacher clips of gen.py.
Reads DIR/gen_*.jsonl and DIR/wav, writes DIR/kept/<id>.wav (trimmed, 24 kHz), DIR/kept.jsonl (for prep.py and prep_ctrl.py) and DIR/qc.tsv (every clip with its reasons).
Checks: speech recogniser's letters against the text, length, pause inside, clipping, the teacher's own too-long flag. It does NOT check tones, single wrong sounds, the voice,
or a cut-off last syllable as ours did: listen to a sample of the kept clips yourself. --no-asr skips the recogniser (for tests; the clips are then not checked for wrong words).
`strength` (0 to 1.5) comes from the table column `strength`, taken as it is."""
import argparse, json, math, os, sys
import numpy as np, soundfile as sf
from math import gcd
from scipy.signal import resample_poly
H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H + "/../sprint4_tiny/stage1/synth", H + "/../sprint4_tiny/stage0/frontend"]
from gen import load_done, table
from thai_frontend import normalize_text, NormalizeError


def letters(s):
    try: s = normalize_text(s)
    except NormalizeError: pass
    return "".join(c for c in s.lower() if c.isalnum() or "\u0e00" <= c <= "\u0e7f")


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1): prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def measure(y, sr, silence_db):
    """-> lead, end of speech (s), longest pause inside (s), longest run of full-scale samples"""
    n, h = int(.02 * sr), int(.005 * sr)
    c = np.concatenate([[0], np.cumsum(np.pad(y.astype(np.float64), (n // 2, n)) ** 2)]); i = np.arange(0, len(y), h)
    e = 10 * np.log10((c[i + n] - c[i]) / n + 1e-12); on = np.flatnonzero(e > np.percentile(e, 95) - silence_db)
    pause = max((np.diff(on) - 1).max(initial=0) * .005, 0); run = best = 0
    for v in np.abs(y) >= .999:
        run = run + 1 if v else 0; best = max(best, run)
    return on[0] * .005, min(len(y) / sr, (on[-1] + 1) * .005), float(pause), best


def recogniser(model):
    import torch
    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
    dev = "cuda" if torch.cuda.is_available() else "cpu"; dt = torch.float16 if dev == "cuda" else torch.float32
    proc = AutoProcessor.from_pretrained(model); m = Qwen3ASRForConditionalGeneration.from_pretrained(model, dtype=dt).to(dev).eval()
    def hear(x):
        x = np.pad(x, (0, max(0, 400 - len(x))))
        inp = proc.apply_transcription_request(x, language="Thai", tokenize=True, return_tensors="pt").to(dev)
        for k, v in list(inp.items()):
            if torch.is_floating_point(v): inp[k] = v.to(dt)
        with torch.inference_mode(): out = m.generate(**inp, max_new_tokens=256, do_sample=False)
        return proc.decode(out[0, inp["input_ids"].shape[1]:], return_format="transcription_only").strip()
    return hear


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir"); p.add_argument("--text", required=True)
    p.add_argument("--asr-model", default=os.environ.get("ASR_MODEL", "Qwen/Qwen3-ASR-1.7B-hf")); p.add_argument("--no-asr", action="store_true")
    p.add_argument("--error-rate", type=float, default=.05, help="share of wrong letters allowed (one is always allowed)")
    a = p.parse_args(); O = os.path.abspath(a.dir)
    L = {k: v["value"] for k, v in json.load(open(H + "/../sprint4_tiny/stage1/synth/LIMITS.json", encoding="utf8")).items() if k[0] != "_"}
    T = {r["id"]: r for r in table(a.text)}; G = load_done(O)
    hear = None if a.no_asr else recogniser(a.asr_model)
    os.makedirs(O + "/kept", exist_ok=True); kept = {}; rows = []
    for (i, take), g in sorted(G.items()):
        t = T.get(i)
        if t is None or t["teacher_text"] != g["teacher_text"] or i in kept: continue
        y, sr = sf.read(f"{O}/{g['f']}", dtype="float32")
        if y.ndim > 1: y = y.mean(1)
        lead, end, pause, clip = measure(y, sr, L["silence_db"]); why = []; err = ""
        if g.get("too_long"): why.append("too_long")
        if not L["speech_s"][0] <= end - lead <= L["speech_s"][1]: why.append("length")
        if pause > L["pause_s"]: why.append("pause")
        if clip >= L["clip_run"]: why.append("clipping")
        if hear:
            x = y if sr == 16000 else resample_poly(y, 16000 // gcd(sr, 16000), sr // gcd(sr, 16000)).astype(np.float32)
            ref, hyp = letters(g["teacher_text"]), letters(hear(x)); e = distance(ref, hyp); err = f"{e}/{len(ref)}"
            if e > L["asr_errors_free"] and e > a.error_rate * len(ref): why.append("asr")
        rows.append((i, take, ",".join(why), f"{end - lead:.2f}", err))
        if why: continue
        s, f = max(0., lead - L["keep_lead_s"]), min(len(y) / sr, end + L["keep_tail_s"])
        y = y[int(s * sr):int(math.ceil(f * sr))]
        if sr != 24000: y = resample_poly(y, 24000 // gcd(sr, 24000), sr // gcd(sr, 24000)).astype(np.float32)
        k = min(len(y) // 2, 120); w = np.linspace(0, 1, k, dtype=np.float32)
        if k: y[:k] *= w; y[-k:] *= w[::-1]
        peak = np.abs(y).max(); sf.write(f"{O}/kept/{i}.wav", y if peak < .999 else y * .999 / peak, 24000, subtype="PCM_16")
        row = dict(id=i, take=take, wav=f"kept/{i}.wav", dur=round(len(y) / 24000, 3), teacher_text=g["teacher_text"], text=t["text"], mood=t.get("mood") or "neutral", mode=t.get("mode") or "storyteller")
        if t.get("strength"): row["strength"] = float(t["strength"])
        kept[i] = row
    with open(O + "/qc.tsv", "w", encoding="utf8") as f:
        f.write("keep\tid\ttake\treasons\tspeech_s\terrors\n" + "".join("\t".join(map(str, (int(not r[2]), *r))) + "\n" for r in rows))
    with open(O + "/kept.jsonl", "w", encoding="utf8") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept.values()))
    print(f"kept {len(kept)} of {len({r[0] for r in rows})} sentences" + ("" if hear else " (words NOT checked: --no-asr)"))


if __name__ == "__main__": main()
