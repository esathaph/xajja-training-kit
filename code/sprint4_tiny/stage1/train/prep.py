"""Kept clips -> the arrays the trainer reads (same keys, types and features as upstream v02_prepare_voice.py @ 5a9bbbc, Apache-2.0).
  python prep.py kept.jsonl OUT --text train_text.tsv [--eval-texts FILE] [--val 0.03] [--max-s 840] [--min-kept 95] [--device cuda]      OUT/train_aligned.pt, val_aligned.pt, prep_rows.tsv, prep_stats.json (written last)
kept.jsonl (stage1/synth/qc.py): id, wav (absolute, or relative to the file), text (with the U+200B word marks), optional readings {word index: pronunciation}.
--text: the table the audio was made from. Refused, before the GPU is used: a missing audio file, an id that is not in the table, a text that differs from it, a text that is in the --eval-texts file.
        --text - = no table, for test sets only; --eval-texts still applies.
A long teacher pause between two words becomes a comma in OUR tokens (upstream mark_pauses); a long pause inside a word drops the clip.
Only a Drop leaves a clip out; every other error stops the run.  Exit 0 = finished, 3 = stopped at --max-s, the same command goes on, 2 = refused, 1 = error.
OUT and the inputs stay outside the repository."""
import argparse, collections, csv, glob, hashlib, json, os, sys, time
import numpy as np, torch
import common
from common import FRAME, HOP, SR, Drop, refuse
from align_th import AlignConfig, Aligner
from audio import load
from scipy.signal import resample_poly
from thai_frontend import PHONE_SET, VOWEL_SET, G2PError, NormalizeError, mark_pause, phonemize
MAX_TOKENS, MIN_FRAMES, MAX_FRAMES, PART = 256, 40, 1400, 200          # upstream limits; clips per part file


# ---------------------------------------------------------------- what may enter the training set
def eval_filter(path=None):
    """--eval-texts FILE: one held-out text per line. A training sentence with the same letters as one of them is refused. Without the file nothing is filtered."""
    if not path: print("WARNING: no --eval-texts, so no check that your test sentences stay out of the training set", flush=True); return lambda text: None
    key = lambda s: "".join(c for c in s if c.isalnum() or "\u0e00" <= c <= "\u0e7f")
    E = {key(l) for l in open(path, encoding="utf8") if l.strip()}
    return lambda text: "held-out evaluation text" if key(text) in E else None


def check_rows(rows, table, why):
    """rows of kept.jsonl against the text table and the evaluation filter. Messages name ids, never texts."""
    bad = collections.defaultdict(list); seen = set()
    for r in rows: seen.add(r["id"]) if r["id"] not in seen else bad["the same id twice"].append(r["id"])
    if table != "-":
        T = {t["id"]: t for t in csv.DictReader(open(table, encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE)}
        for r in rows:
            t = T.get(r["id"])
            if t is None: bad["id not in the text table"].append(r["id"])
            elif t["text"] != r["text"] or r.get("teacher_text", t.get("teacher_text")) != t.get("teacher_text"): bad["text differs from the table"].append(r["id"])
    for r in rows:
        if (w := why(r["text"])): bad[w].append(r["id"])
    if bad: refuse("; ".join(f"{k}: {len(v)} ({' '.join(v[:5])}{' ...' if len(v) > 5 else ''})" for k, v in bad.items()))


def label(text, readings=None): return phonemize(text, readings={int(k): v for k, v in (readings or {}).items()} or None)


def align_with_pauses(al, wave, text, readings=None, tries=6):
    """-> utterance, durations, info, commas added. The recogniser runs once; only the tokens change."""
    u = label(text, readings); lp = al.log_probs(wave); added = 0
    if len(u.symbols) > MAX_TOKENS: raise Drop("too many tokens")
    while True:
        try: d, info = al.align(wave, u, lp)
        except Drop as e: raise Drop("alignment failed: " + str(e))
        if info["inner_pauses"]: raise Drop("pause inside a word")
        if not info["bad_sp_pauses"]: return u, d, info, added
        if added == tries: raise Drop("too many unmarked pauses")
        i = info["bad_sp_pauses"][0][0]
        try: v = label(mark_pause(u, i), readings)
        except (G2PError, NormalizeError) as e: raise Drop("comma changed the reading") from e            # the text itself was read above
        if v.symbols != u.symbols[:i] + [","] + u.symbols[i + 1:] or v.tone_ids != u.tone_ids: raise Drop("comma changed the reading")
        u = v; added += 1


class Features:
    """log mel, pitch (FCPE), voicing, energy; copied from upstream extract_acoustics()"""
    def __init__(self, device):
        import torchfcpe
        from tiny_voca.losses import SpectralLoss
        self.dev = device; self.spec = SpectralLoss(SR).to(device); self.fcpe = torchfcpe.spawn_bundled_infer_model(device=device)

    @torch.inference_mode()
    def __call__(self, wave, frames):
        import librosa
        w = np.pad(wave, (0, frames * HOP - len(wave))).astype(np.float32); mel = self.spec.log_mel(torch.from_numpy(w)[None].to(self.dev))[0].T[:frames].cpu().half(); a = torch.from_numpy(resample_poly(w, 2, 3).astype(np.float32))[None, :, None].to(self.dev)
        f = lambda uv: np.atleast_1d(self.fcpe.infer(a, sr=16000, decoder_mode="local_argmax", threshold=0.006, f0_min=50.0, f0_max=600.0, interp_uv=uv, output_interp_target_length=frames).squeeze().cpu().numpy())[:frames].astype(np.float32)
        raw = f(False); full = np.clip(f(True) if (raw > 1).any() else raw, 50.0, 600.0)        # ours: a voiceless whisper has no voiced frame, and the interpolation of torchfcpe then raises IndexError; its pitch becomes the floor
        rms = librosa.feature.rms(y=w, frame_length=1024, hop_length=HOP, center=True, pad_mode="constant")[0, :frames]
        pros = np.stack((np.log(full / 200.0), (raw > 1).astype(np.float32), (np.log(np.maximum(rms, 1e-5)) + 4.0) / 2.0), -1).astype(np.float32)
        return dict(wave_int16=(np.clip(w, -1, 1) * 32767.0).astype(np.int16), mel_fp16=mel, prosody=torch.from_numpy(pros), f0=torch.from_numpy(full))


def check_item(x):
    """everything the trainer relies on"""
    n, f = len(x["phoneme_ids"]), x["frames"]; d = x["durations"].long(); sil = x["tone_ids"] == 0; ph = torch.tensor([i for i, s in enumerate(__import__("thai_frontend").SYMBOLS) if s in PHONE_SET])
    assert n == len(x["tone_ids"]) == len(x["syl_pos"]) == len(d) and int(d.sum()) == f == len(x["mel_fp16"]) == len(x["prosody"]) == len(x["wave_int16"]) // HOP, "lengths"
    assert torch.equal(~sil, torch.isin(x["phoneme_ids"].long(), ph)) and int(d[~sil].min()) >= 1 and int(x["tone_ids"].max()) <= 5, "tokens"
    assert all(torch.isfinite(x[k].float()).all() for k in ("mel_fp16", "prosody")), "not finite"


def build(rows, root, device, log=print, tools=None):
    """-> items, table of (id, result, score, commas, frames). A clip is left out for a Drop only, and that is counted by name."""
    al, feat = tools or (Aligner(device), Features(device)); items, table = [], []
    for r in rows:
        try:
            w, _ = load(r["wav"] if os.path.isabs(r["wav"]) else os.path.join(root, r["wav"])); u, d, info, commas = align_with_pauses(al, w, r["text"], r.get("readings"))
            if not MIN_FRAMES <= info["frames"] <= MAX_FRAMES: raise Drop("clip length")
            x = dict(id=r["id"], text=r["text"], voice="M2", phoneme_ids=torch.tensor(u.phoneme_ids, dtype=torch.int16), tone_ids=torch.tensor(u.tone_ids, dtype=torch.int8), syl_pos=torch.tensor(u.syl_pos, dtype=torch.int8), durations=torch.tensor(d, dtype=torch.int16),
                     frames=info["frames"], duration_sec=round(len(w) / SR, 3), voice_id=0, **feat(w, info["frames"])); check_item(x); items.append(x); table.append((r["id"], "ok", info["score"], commas, info["frames"]))
        except Drop as e: table.append((r["id"], str(e), "", "", ""))
        except Exception as e: raise RuntimeError(f"clip {r['id']}: {type(e).__name__}, which is no reason to leave a clip out") from e
    return items, table


def voicing(items):
    """share of vowel frames that the pitch tracker calls unvoiced, by tone (upstream tiny-voca warns: such labels make the student drop creaky vowels)"""
    c = collections.defaultdict(lambda: [0, 0]); V = {__import__("thai_frontend").SYMBOL_TO_ID[s] for s in VOWEL_SET}
    for x in items:
        e = x["durations"].long().cumsum(0).tolist()
        for p, t, b, n in zip(x["phoneme_ids"].tolist(), x["tone_ids"].tolist(), e, x["durations"].tolist()):
            if p in V: v = x["prosody"][b - n:b, 1]; c[t][0] += int((v < .5).sum()); c[t][1] += n
    return {t: round(100 * a / b, 1) for t, (a, b) in sorted(c.items())}


def inputs(a, rows_bytes):
    """what the result depends on, apart from the code of this folder"""
    f = lambda b: hashlib.sha256(b).hexdigest()[:16]
    return dict(kept=f(rows_bytes), table="-" if a.text == "-" else f(open(a.text, "rb").read()), val=a.val, frontend=common.frontend_hash(), align=AlignConfig().__dict__)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("manifest"); ap.add_argument("out"); ap.add_argument("--text", required=True, help="text table, or - for test sets"); ap.add_argument("--val", type=float, default=.03, help="share (< 1, but at least 64 clips as upstream) or number of clips; never more than a fifth")
    ap.add_argument("--eval-texts", help="held-out texts, one per line: none of them may be in the training set"); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--max-s", type=int, default=0); ap.add_argument("--min-kept", type=float, default=95, help="refuse if fewer percent of the clips align (gate of PLAN_DRAFT 4.4)"); ap.add_argument("--check", action="store_true", help="only the checks of the inputs, no GPU: exit 0 if finished with them, 3 if there is work, 2 refused"); a = ap.parse_args(argv)
    t = time.time(); out = common.outside_repo(a.out); raw = open(a.manifest, "rb").read(); key = inputs(a, raw); ps = out + "/prep_stats.json"
    if os.path.exists(ps):
        old = json.load(open(ps, encoding="utf8")).get("inputs")
        if old == key:
            if not a.check: [os.remove(p) for p in glob.glob(out + "/part_*.pt*")]          # left by a kill at the very end
            print("PREP_DONE (nothing to do)", flush=True); return 0
        refuse(f"{out} holds data from other inputs ({', '.join(k for k in key if (old or {}).get(k) != key[k])}). Use a new folder: a run may depend on the old one")
    try: rows = [json.loads(l) for l in raw.decode("utf8").splitlines() if l.strip()]
    except ValueError as e: refuse(f"{a.manifest} cannot be read: {e}")
    if not rows: refuse("no clips in " + a.manifest)
    root = os.path.dirname(os.path.abspath(a.manifest)); gone = [r["id"] for r in rows if not os.path.isfile(os.path.join(root, r["wav"]))]
    if gone: refuse(f"{len(gone)} audio files are missing ({' '.join(gone[:5])} ...)")
    check_rows(rows, a.text, eval_filter(a.eval_texts))
    if a.check: return 3
    os.makedirs(out, exist_ok=True); tools = None; parts = []
    for k in range(0, len(rows), PART):                     # finished parts survive a stop
        p = f"{out}/part_{k // PART:04d}.pt"; s = torch.load(p, weights_only=False) if os.path.exists(p) else None
        if s is None or s["inputs"] != key:
            if a.max_s and time.time() - t > a.max_s: print("PREP_PART", k, "of", len(rows), flush=True); return 3
            tools = tools or (Aligner(a.device), Features(a.device)); items, table = build(rows[k:k + PART], root, a.device, tools=tools); s = dict(inputs=key, items=items, table=table); common.save(s, p); print(f"{k + len(table)}/{len(rows)} {time.time() - t:.0f} s", flush=True)
        parts.append(s)
    items, table = [x for s in parts for x in s["items"]], [x for s in parts for x in s["table"]]
    with open(out + "/prep_rows.tsv", "w", encoding="utf8") as f: f.write("id\tresult\tscore\tcommas\tframes\n" + "\n".join("\t".join(map(str, r)) for r in table) + "\n")
    if 100 * len(items) < a.min_kept * len(rows): refuse(f"only {len(items)} of {len(rows)} clips align, PLAN 4.4 asks for {a.min_kept:g} %: {dict(collections.Counter(r[1] for r in table if r[1] != 'ok').most_common(5))}; see {out}/prep_rows.tsv. To go on all the same: --min-kept")
    if len(items) < 5: refuse("fewer than 5 clips survived: " + str(collections.Counter(r[1] for r in table).most_common(5)))
    n = min(int(a.val) if a.val >= 1 else max(64, int(len(items) * a.val)), len(items) // 5); perm = np.random.default_rng(20261129).permutation(len(items)); val, train = [items[i] for i in perm[:n]], [items[i] for i in perm[n:]]
    h = lambda X: round(sum(x["duration_sec"] for x in X) / 3600, 4); tones = collections.Counter()
    for x in train: tones.update(t for t, s in zip(x["tone_ids"].tolist(), x["syl_pos"].tolist()) if s == 1)
    st = dict(rows=len(rows), kept=len(items), kept_percent=round(100 * len(items) / len(rows), 1), train=len(train), val=len(val), train_hours=h(train), val_hours=h(val), dropped=dict(collections.Counter(r[1] for r in table if r[1] != "ok")), clips_with_added_commas=sum(bool(r[3]) for r in table), syllables_per_tone=dict(sorted(tones.items())), unvoiced_vowel_frames_percent=voicing(items),
              text_table=os.path.basename(a.text), frontend=common.frontend_hash(), frontend_parts=common.frontend_parts(), align=AlignConfig().__dict__, inputs=key, seconds_this_turn=round(time.time() - t, 1))
    common.save(train, out + "/train_aligned.pt"); common.save(val, out + "/val_aligned.pt")
    common.write_json(ps, st); [os.remove(p) for p in glob.glob(out + "/part_*.pt*")]; print(json.dumps(st, ensure_ascii=False, indent=1))
    print("PREP_DONE", flush=True); return 0


if __name__ == "__main__": sys.exit(main())
