"""Teacher synthesis of one block of train_text.tsv, VoxCPM2 clone of a fixed voice (settings of stage0/pilot/gen.py: prompt + reference, cfg 2.0, 10 steps, normal spelling).
  python gen.py --text train_text.tsv --block 1 --out DIR --model DIR_OR_HUB_ID --ref ref.wav --ref-text ref.txt [--batch 4] [--workers 3] [--limit 40] [--max-s 1100]
  python gen.py ... --take 1 --only-dropped DIR/qc.tsv      another seed, only for the sentences of which qc.py kept no clip
Resumable: run the same command again.  Exit 0 = block finished, 3 = stopped at --max-s, 1 = error.  Writes DIR/wav/<id>.wav (take 1: <id>.t1.wav; 48 kHz) and DIR/gen_<worker>.jsonl.
A sentence is done when a row with the same id, take, teacher_text and settings exists; a changed teacher_text is made again.  Clips of sentences that left the table stay here: qc.py leaves them out.
--batch 1 is the unchanged voxcpm call; --batch N > 1 uses batch_teacher.py.  Needs voxcpm 2.0.3 only (no Thai packages), so it also runs on a Colab VM."""
import argparse, csv, glob, hashlib, json, os, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); REV = "7936080b41163874f38610f46f438e2c0757f9fd"


def seed_of(id, take=0): return int(hashlib.sha256(f"{take}:{id}".encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def read_rows(path):
    out = []
    for l in open(path, encoding="utf8"):
        try: out.append(json.loads(l))
        except json.JSONDecodeError: pass                                # a line cut by a kill: that sentence is made again
    return out


def load_done(out):
    """{(id, take): newest row whose wav exists}"""
    d = {}
    for f in sorted(glob.glob(out + "/gen_*.jsonl")):
        for r in read_rows(f):
            k = r["id"], r.setdefault("take", 0)
            if os.path.exists(f"{out}/{r['f']}") and r["t"] >= d.get(k, r)["t"]: d[k] = r
    return d


def table(path): return csv.DictReader(open(path, encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE)


def pick(a):
    """the chosen sentences of the text table; gen.py and qc.py must choose the same ones"""
    R = [r for r in table(a.text) if not a.block or int(r["block"]) in a.block][a.skip:][:a.limit or None]; ids = [r["id"] for r in R]; assert len(set(ids)) == len(ids); return R


def choose_args(A): A("--block", type=int, nargs="*", default=[1], help="no number = all blocks"); A("--skip", type=int, default=0); A("--limit", type=int, default=0)


def todo(a):
    R = pick(a); done = load_done(a.out)
    if a.only_dropped: Q = list(table(a.only_dropped)); lost = {q["id"] for q in Q} - {q["id"] for q in Q if q["keep"] == "1"}; R = [r for r in R if r["id"] in lost]
    ok = lambda r: (d := done.get((r["id"], a.take))) and d["teacher_text"] == r["teacher_text"] and d["key"] == a.key
    return [r for i, r in enumerate(R) if i % a.workers == a.worker and not ok(r)]


def revision(model):
    """of a local folder: as noted by the hub download, else a hash of its config; a hub id is always loaded at REV"""
    if not os.path.isdir(model): return REV
    note, name = model + "/.cache/huggingface/download/config.json.metadata", os.path.basename(os.path.realpath(model))
    if os.path.exists(note): return open(note).readline().strip()
    return name if re.fullmatch("[0-9a-f]{40}", name) else "c" + hashlib.sha256(open(model + "/config.json", "rb").read()).hexdigest()


def in_repo(p):
    p = os.path.abspath(p)
    while p != "/":
        if os.path.exists(p + "/.git"): return True
        p = os.path.dirname(p)
    return False


def work(a):
    import numpy as np, torch, soundfile as sf
    from voxcpm import VoxCPM
    t0 = time.time(); items = todo(a); log = open(f"{a.out}/gen_{a.worker}.jsonl", "a", encoding="utf8"); log.write("\n" * (log.tell() > 0)); RT = open(a.ref_text, encoding="utf8").read()
    if not items: print("GEN_DONE nothing to do"); return 0
    if not os.path.isdir(a.model): from huggingface_hub import snapshot_download; a.model = snapshot_download(a.model, revision=REV)
    import tqdm, voxcpm.model.voxcpm2 as v2; v2.tqdm = lambda x, **k: x       # one progress bar per sentence fills the log
    vox = VoxCPM.from_pretrained(a.model, load_denoiser=False, optimize=a.batch == 1); sr = vox.tts_model.sample_rate; kw = dict(reference_wav_path=a.ref, prompt_wav_path=a.ref, prompt_text=RT, cfg_value=2.0, inference_timesteps=10, retry_badcase_ratio_threshold=1.0); gen = lambda s: torch.Generator("cuda").manual_seed(s)
    if a.batch == 1: vox.generate(text="ทดสอบระบบ", cfg_value=2.0, inference_timesteps=10); vox.generate(text="ทดสอบระบบ", **kw)
    else:
        from batch_teacher import BatchTeacher, TRIES
        bt = BatchTeacher(vox, a.ref, RT, a.batch)
        for _ in range(3): bt(["ทดสอบระบบ"] * a.batch, [gen(0)] * a.batch)                    # compile and record
        big = 32 * a.batch; items = [r for i in range(0, len(items), big) for r in sorted(items[i:i + big], key=lambda r: bt.n_tokens(r["teacher_text"]))]     # like lengths together, file order in the large
    t1 = time.time(); audio = n = 0; print(f"load {t1 - t0:.0f} s, {len(items)} to do", flush=True)
    for i in range(0, len(items), a.batch):
        if a.max_s and time.time() - t0 > a.max_s: print("GEN_PART", n, flush=True); return 3
        J = items[i:i + a.batch]; t = time.time(); S = [seed_of(r["id"], a.take) for r in J]
        if a.batch == 1: torch.manual_seed(S[0]); torch.cuda.manual_seed_all(S[0]); W = [(np.asarray(vox.generate(text=J[0]["teacher_text"], **kw)), False)]
        else:
            G = [gen(s) for s in S]; W = bt([r["teacher_text"] for r in J], G)
            for _ in range(TRIES - 1):                                                   # too long: again with the next noise of the same generator, as voxcpm does
                bad = [k for k, w in enumerate(W) if w[1]]
                if not bad: break
                for k, w in zip(bad, bt([J[k]["teacher_text"] for k in bad], [G[k] for k in bad])): W[k] = w
        for r, s, (w, bad) in zip(J, S, W):
            f = f"wav/{r['id']}{f'.t{a.take}' if a.take else ''}.wav"; sf.write(f"{a.out}/{f}.tmp", w, sr, format="WAV", subtype="PCM_16"); os.replace(f"{a.out}/{f}.tmp", f"{a.out}/{f}"); audio += len(w) / sr; n += 1
            log.write(json.dumps(dict(id=r["id"], take=a.take, n=int(r["n"]), f=f, teacher_text=r["teacher_text"], text=r["text"], seed=s, too_long=bool(bad), audio=round(len(w) / sr, 3), wall=round((time.time() - t) / len(J), 3), batch=a.batch, key=a.key, t=time.time()), ensure_ascii=False) + "\n")
        log.flush()
    w = time.time() - t1; print(f"GEN_DONE clips {n} audio {audio:.1f} s wall {w:.1f} s = {audio / w:.2f} audio s per s (load {t1 - t0:.0f} s apart) peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True); return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = p.add_argument
    for k in ("text", "out", "model", "ref", "ref-text"): A("--" + k, required=True)
    choose_args(A); A("--take", type=int, default=0, help="another take = another seed and another file"); A("--only-dropped", metavar="QC_TSV", help="only sentences of which this qc.tsv keeps no clip")
    A("--batch", type=int, default=1); A("--workers", type=int, default=1); A("--worker", type=int, default=-1, help=argparse.SUPPRESS); A("--max-s", type=float, default=0); a = p.parse_args()
    for k in ("text", "out", "ref", "ref_text", "only_dropped"): setattr(a, k, getattr(a, k) and os.path.abspath(os.path.expanduser(getattr(a, k))))
    a.model = os.path.expanduser(a.model); h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
    if in_repo(a.out): sys.exit("--out is inside a git repository: texts and audio must stay outside")
    if a.only_dropped and not a.take: sys.exit("--only-dropped needs --take 1 or higher: the same take gives the same clip again")
    os.makedirs(a.out + "/wav", exist_ok=True); a.key = f"voxcpm2-{revision(a.model)[:8]} cfg2.0 steps10 take{a.take} ref {h(a.ref)} {h(a.ref_text)}"
    if a.workers == 1: a.worker = 0
    if a.worker >= 0: sys.exit(work(a))
    P = [subprocess.Popen([sys.executable, *sys.argv, "--worker", str(k)]) for k in range(a.workers)]; rc = [q.wait() for q in P]; print("workers", rc); sys.exit(1 if any(r not in (0, 3) for r in rc) else max(rc))


if __name__ == "__main__": sys.path.insert(0, HERE); main()
