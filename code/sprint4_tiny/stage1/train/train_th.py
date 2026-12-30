"""One Thai voice, TinyVoca-Vi recipe. Model, losses, batching, schedules and the optimiser step are those of upstream voxcpm_train_2voice.py @ 5a9bbbc
(imported where possible, the step copied; Apache-2.0). Ours: Thai symbols, n_voices=1, n_tones=6, exact RESUME, sizes S and M, head-only mode, plain export.

  python train_th.py --data DIR --out DIR [--size S|M] [--steps 26000] [--max-s 840] [--keep 3]     run the same command again to go on: exit 0 done, 3 stopped at --max-s, 2 refused
  python train_th.py --head-only ...        waveform head alone on true mel + pitch (upstream voxcpm_oracle.py; use --steps 14000 --gan-start 4000 --gan-ramp 2000)
  python train_th.py --export CKPT --out DIR      ONNX fp32 and fp16, compared with PyTorch, timed on one CPU thread; stops if the front end has changed (--any-frontend: only warns)
OUT/log.jsonl = training, OUT/val.jsonl = held-out loss at every checkpoint (read both with curves.py)."""
import argparse, glob, hashlib, importlib.util, json, math, os, random, sys, time, types
import numpy as np, torch
from torch import nn
import common


def _upstream():
    """The upstream script imports packages for its Vietnamese evaluation; the missing ones are replaced by empty modules while it loads."""
    fake = []
    for n in ("jiwer",):
        if importlib.util.find_spec(n) is None: sys.modules[n] = types.ModuleType(n); fake.append(n)
    s = importlib.util.spec_from_file_location("vi_train", common.UP + "/tiny-voca-vi/scripts/voxcpm_train_2voice.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); [sys.modules.pop(n) for n in fake]; return m


U = _upstream(); SIZES = {"S": dict(vocos_dim=192, vocos_hidden=384, vocos_layers=4), "M": dict(vocos_dim=320, vocos_hidden=960, vocos_layers=6),      # M = wider waveform head only (DESIGN_REVIEW 2)
         "XS": dict(channels=80, feedforward=256, predictor_channels=64, vocos_dim=96, vocos_hidden=192, vocos_layers=4),            # 1.08M, every part narrower, same depth (QUEUE 26)
         "XXS": dict(channels=64, feedforward=192, predictor_channels=48, vocos_dim=80, vocos_hidden=160, vocos_layers=4),           # 0.75M
         "XXSV": dict(channels=64, feedforward=192, predictor_channels=48, vocos_dim=112, vocos_hidden=256, vocos_layers=4)}         # XXS with a wider waveform head: what still fits a 1 MB package at 4 bits
SEED = 20261129


def config(size): return U.ViModelConfig(n_voices=1, voices=("M2",), n_tones=6, vocoder_type="hn_vocos", vocos_fft=1024, **SIZES[size])


class HeadOnly(nn.Module):
    """upstream Oracle: mel + pitch/voicing/energy of the teacher -> linear layer -> the waveform head"""
    CROP = 160
    def __init__(self, c):
        super().__init__(); self.c = c; self.proj = nn.Linear(83, c.channels); self.vocoder = U.TinyVocaVi(c).vocoder; self.spectral = U.SpectralLoss(c.sample_rate)

    def wave(self, mel, pros, lengths, phase=None):
        c = self.c; h = self.proj(torch.cat(((mel - c.mel_mean) / c.mel_scale, pros), -1)); mask = torch.arange(mel.shape[1], device=mel.device)[None] < lengths[:, None]
        return self.vocoder(h, lengths, mask, f0=(200.0 * torch.exp(pros[..., 0])).clamp(c.f0_min, c.f0_max), voicing_prob=pros[..., 1], phase=phase)

    def objective(self, b, _):
        n = b["frame_lengths"]; w = self.wave(b["mel"], b["prosody"], n, 2 * math.pi * torch.rand(len(n), device=n.device)); st, ml = self.spectral(w, b["wave"], n * self.c.hop); r = 2 * st + 10 * ml
        return r, r, w, dict(stft=float(st.detach()), mel=float(ml.detach()))


class CropBatcher:
    """16 random windows of 160 frames from clips longer than that"""
    def __init__(self, items, seed): self.items = [x for x in items if x["frames"] > HeadOnly.CROP]; self.rng = random.Random(seed); self._batches = []
    def next_batch(self):
        out = []
        for x in self.rng.choices(self.items, k=16):
            s = self.rng.randrange(x["frames"] - HeadOnly.CROP); e = s + HeadOnly.CROP; z = torch.zeros(1, dtype=torch.long)
            out.append(dict(phoneme_ids=z, tone_ids=z, syl_pos=z, durations=z, voice_id=0, frames=HeadOnly.CROP, mel_fp16=x["mel_fp16"][s:e], prosody=x["prosody"][s:e], wave_int16=x["wave_int16"][s * common.HOP:e * common.HOP]))
        return out


class Taught(nn.Module):
    """The upstream objective plus feature distillation from a larger finished voice (frozen, no dropout): encoder, prosody and acoustic features, each through a linear layer that exists only
    in training. The teacher gets the same tokens, true durations and the same pitch/voicing/energy condition as the student in that step."""
    PARTS = ("encoder", "prosody_stack", "acoustic_stack")
    def __init__(self, c, ckpt, weight):
        super().__init__(); self.inner = U.TrainingWrapper(c); self.weight = weight; s = torch.load(ckpt, map_location="cpu", weights_only=False); tc = U.ViModelConfig.from_dict(s["config"])
        t = U.TinyVocaVi(tc); t.load_state_dict(s["model"]); self.__dict__["teacher"] = t.eval().requires_grad_(False)          # not registered: neither saved nor trained
        self.lift = nn.ModuleDict({k: nn.Linear(c.channels, tc.channels) for k in self.PARTS}); self.__dict__["seen"] = {}; m = self.inner.model
        for k in self.PARTS: getattr(m, k).register_forward_hook(lambda mod, i, o, k=k: self.seen.__setitem__(k, o))
        m.prosody_projection.register_forward_hook(lambda mod, i, o: self.seen.__setitem__("cond", i[0].detach()))

    @property
    def model(self): return self.inner.model

    def _apply(self, fn, *a, **k): self.teacher._apply(fn, *a, **k); return super()._apply(fn, *a, **k)

    def objective(self, batch, teacher_prob):
        loss, recon, wave, m = self.inner.objective(batch, teacher_prob); t = self.teacher
        with torch.no_grad():
            h, tok = t.encode(batch["phoneme_ids"], batch["tone_ids"], batch["syl_pos"], batch["token_lengths"], batch["voice_ids"]); f, frm, _ = t.expand(h, batch["durations"], tok, batch["voice_ids"])
            p = t.prosody_stack(f, frm); a = t.decode(p, self.seen["cond"].to(p.dtype), frm)
        d = {k: U.masked_mean((self.lift[k](self.seen[k]).float() - y.float()).abs().mean(-1), mask) for k, y, mask in zip(self.PARTS, (h, p, a), (tok, frm, frm))}; self.seen.clear()
        return loss + self.weight * sum(d.values()), recon, wave, dict(m, **{"like_" + k.split("_")[0]: float(v.detach()) for k, v in d.items()})


class Run:
    """Everything that must survive a stop: weights, both optimisers, step, GAN scale, batch queue and all random states."""
    def __init__(self, a, items, device):
        self.a, self.dev = a, device; torch.manual_seed(SEED); self.c = config(a.size); self.step, self.scale = 0, 1.0
        self.system = (HeadOnly(self.c) if a.head_only else Taught(self.c, a.distil, a.distil_weight) if a.distil else U.TrainingWrapper(self.c)).to(device).train(); self.critics = U.Discriminators(periods=(2, 3, 5, 7, 11), resolutions=((1024, 256),)).to(device)
        self.opt = torch.optim.AdamW(self.system.parameters(), lr=a.lr, betas=(.8, .99), weight_decay=.01); self.copt = torch.optim.AdamW(self.critics.parameters(), lr=3e-4, betas=(.8, .99), weight_decay=0.0)
        self.batcher = CropBatcher(items, SEED) if a.head_only else U.MultiVoiceBucketBatcher(items, max_frames=a.batch_frames, max_batch=16, seed=SEED); self.index = {id(x): i for i, x in enumerate(items)}

    KEYS = ("size", "steps", "gan_start", "gan_ramp", "lr", "warmup", "teacher_hold", "teacher_ramp", "batch_frames", "head_only")      # the recipe; changing one in the middle is refused
    def recipe(self): return recipe(self.a)

    def save(self, path, data_id):
        s = dict(step=self.step, recipe=self.recipe(), data=data_id, system=self.system.state_dict(), critics=self.critics.state_dict(), opt=self.opt.state_dict(), copt=self.copt.state_dict(), scale=self.scale,
                 batches=self.batcher._batches, py=self.batcher.rng.getstate(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if self.dev == "cuda" else None)
        common.save(s, path)

    def load(self, path, data_id):
        s = torch.load(path, map_location="cpu", weights_only=False)
        for k, new in (("recipe", self.recipe()), ("data", data_id)):
            if s[k] != new: common.refuse(f"{path} was made with another {k}: {s[k]} != {new}")
        self.system.load_state_dict(s["system"]); self.critics.load_state_dict(s["critics"]); self.opt.load_state_dict(s["opt"]); self.copt.load_state_dict(s["copt"]); self.step, self.scale = s["step"], s["scale"]
        self.batcher._batches = s["batches"]; self.batcher.rng.setstate(s["py"]); torch.set_rng_state(s["cpu"])
        if s["cuda"] is not None and self.dev == "cuda": torch.cuda.set_rng_state(s["cuda"])

    def one(self):
        """one optimiser step, as in the upstream loop -> dict of floats"""
        a, c, S, C = self.a, self.c, self.system, self.critics; self.step += 1; step = self.step; amp = lambda: torch.amp.autocast(self.dev, dtype=torch.bfloat16, enabled=self.dev == "cuda"); lr = U.lr_schedule(step, a.lr, a.warmup, a.steps)
        for g in self.opt.param_groups: g["lr"] = lr
        batch = U.collate_batch(self.batcher.next_batch(), c.hop, self.dev); tp = U.teacher_schedule(step, a.teacher_hold, a.teacher_ramp); self.opt.zero_grad(set_to_none=True)
        with amp(): loss, recon, wave, m = S.objective(batch, tp)
        d = 0.0
        if step >= a.gan_start:
            fake, real, index = U.crops(wave, batch["wave"], batch["frame_lengths"] * c.hop, 8192, 1); self.copt.zero_grad(set_to_none=True)
            with amp(): dl = U.discriminator_loss(C(real), C(fake.detach()))
            dl.backward(); nn.utils.clip_grad_norm_(C.parameters(), 10.0); self.copt.step(); d = float(dl); C.requires_grad_(False)
            try:
                with amp():
                    with torch.no_grad(): rf = C(real)
                    adv, fm = U.generator_gan_loss(rf, C(fake)); gan = adv + 30.0 * fm
                g = step - a.gan_start + 1
                if g == 1 or g % 20 == 0:
                    rg = torch.autograd.grad(recon, wave, retain_graph=True)[0].gather(1, index); gg = torch.autograd.grad(gan, wave, retain_graph=True)[0].gather(1, index); self.scale = float((a.critic * min(1.0, g / max(a.gan_ramp, 1)) * rg.norm() / gg.norm().clamp_min(1e-12)).clamp(max=2000.0))
                (loss + self.scale * gan).backward()
            finally: C.requires_grad_(True)
        else: loss.backward()
        nn.utils.clip_grad_norm_(S.parameters(), 10.0); self.opt.step(); loss = float(loss)
        if not math.isfinite(loss): raise SystemExit(f"loss is not finite at step {step}")
        return dict(step=step, loss=loss, **m, d=d, lr=lr, frames=int(batch["frame_lengths"].sum()), padded=int(batch["mel"].shape[0] * batch["mel"].shape[1]))


def start_from(r, path):
    """--init FILE: weights (and critics, if the file has them) of a finished voice; optimisers, step count and batch order start anew"""
    s = torch.load(path, map_location="cpu", weights_only=True)
    common.same_frontend(s.get("frontend"), s.get("frontend_parts"), path, stop=False)
    r.system.load_state_dict({**{"model." + k: v for k, v in s["model"].items()}, **s.get("heads", {})})
    if s.get("critics"): r.critics.load_state_dict(s["critics"])
    print(f"started from {os.path.basename(path)} (step {s.get('step')}, critics {'loaded' if s.get('critics') else 'new'})", flush=True)


def data_id(items, frontend):
    """Which data a run belongs to. The hash covers every label (tokens, tones, places in the syllable, durations), the voice, and the mel, pitch, voicing, energy and audio samples."""
    h = hashlib.sha256()
    for x in items:
        h.update(json.dumps([x["id"], x["voice"], x["voice_id"], x["frames"], list(x["mel_fp16"].shape), list(x["prosody"].shape), len(x["wave_int16"])]).encode())
        for k in ("phoneme_ids", "tone_ids", "syl_pos", "durations"): h.update(np.asarray(x[k], np.int64).tobytes() + b"|")
        for k in ("mel_fp16", "prosody", "wave_int16"): h.update(np.ascontiguousarray(np.asarray(x[k])))          # about 0.15 s per hour of audio
    return dict(clips=len(items), frames=sum(x["frames"] for x in items), first=items[0]["id"], frontend=frontend, labels=h.hexdigest()[:16])


@torch.no_grad()
def validate(r, items):
    """Held-out loss without a gradient, always on the same batches with the same random numbers; weights as they are (the recipe has no EMA), dropout off, pitch and voicing of
    the MODEL into the decoder (as in training from step 9,500 on), so all checkpoints compare. The random states of training are put back.  -> means weighted by frames"""
    S, tot, n, t = r.system, {}, 0, time.perf_counter(); batches, cur = [], []
    for x in sorted(items, key=lambda x: (x["frames"], x["id"])):
        if cur and (len(cur) == 16 or x["frames"] * (len(cur) + 1) > r.a.batch_frames): batches.append(cur); cur = []
        cur.append(x)
    batches.append(cur)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if r.dev == "cuda" else []):
        torch.manual_seed(SEED); S.eval()
        try:
            for b in batches:
                b = U.collate_batch(b, r.c.hop, r.dev); f = int(b["frame_lengths"].sum()); n += f
                with torch.amp.autocast(r.dev, dtype=torch.bfloat16, enabled=r.dev == "cuda"): loss, _, _, m = S.objective(b, 0.0)
                for k, v in dict(loss=float(loss), **m).items(): tot[k] = tot.get(k, 0.0) + v * f
        finally: S.train()
    return dict(step=r.step, **{k: round(v / n, 5) for k, v in tot.items()}, clips=len(items), frames=n, s=round(time.perf_counter() - t, 2))


def recipe(a):
    """what a run was made with; the later options only appear when they are used, so earlier runs keep their recipe"""
    r = {k: getattr(a, k) for k in Run.KEYS}
    if a.critic != .7: r["critic"] = a.critic
    if a.distil: r.update(distil=os.path.basename(os.path.dirname(os.path.abspath(a.distil))) + "/" + os.path.basename(a.distil), distil_weight=a.distil_weight)
    return r


def finished(a):
    """does OUT hold a finished run of this recipe? (needs neither the data nor the GPU)"""
    f = a.out + "/TRAIN_DONE.json"
    if not os.path.exists(f): return False
    d = json.load(open(f)); return d["recipe"] == recipe(a) and d["prep"] == prep_stats(a.data).get("inputs")


def prep_stats(d): p = d + "/prep_stats.json"; return json.load(open(p, encoding="utf8")) if os.path.exists(p) else {}


def train(a):
    if a.check: return 0 if finished(a) else 3
    out = common.outside_repo(a.out); os.makedirs(out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"; torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True; t0 = time.time()
    items = torch.load(a.data + "/train_aligned.pt", weights_only=False); st = prep_stats(a.data); fh, fp = st.get("frontend"), st.get("frontend_parts")      # the front end that made the labels
    common.same_frontend(fh, fp, "the set of labels", stop=False); va = a.data + "/val_aligned.pt"; val = torch.load(va, weights_only=False) if os.path.exists(va) else []
    did = data_id(items, fh); r = Run(a, items, dev); last = out + "/last.pt"
    if os.path.exists(last): r.load(last, did); print("resumed at step", r.step, flush=True)
    elif a.init: start_from(r, a.init)
    if not val: print("WARNING: no val_aligned.pt, so no held-out loss", flush=True)
    log = common.append_log(out + "/log.jsonl"); vlog = common.append_log(out + "/val.jsonl"); net = r.system if a.head_only else r.system.model; print(f"size {a.size}: {sum(p.numel() for p in net.parameters() if p.requires_grad):,} parameters, head {sum(p.numel() for p in net.vocoder.parameters()):,}; {len(items)} clips, {sum(x['duration_sec'] for x in items) / 3600:.2f} h, front end {fh}", flush=True)
    t = time.perf_counter(); acc = []; milestone = lambda s: s % a.milestone == 0 or s == a.steps
    def checkpoint():
        common.save(dict(config=r.c.to_dict(), model=net.state_dict(), step=r.step, frontend=fh, frontend_parts=fp, head_only=a.head_only, size=a.size, recipe=r.recipe(), data=did), f"{out}/ckpt_{r.step:06d}.pt")
        for f in sorted(glob.glob(out + "/ckpt_*.pt"))[:-a.keep] if a.keep else (): os.remove(f)
        if val: v = validate(r, val); vlog.write(json.dumps(v) + "\n"); vlog.flush(); print("held out", v, flush=True)
    def stop(code):
        r.save(last, did); log.close(); vlog.close()
        if code == 0: common.write_json(out + "/TRAIN_DONE.json", dict(recipe=r.recipe(), data=did, prep=st.get("inputs"), step=r.step))
        print("TRAIN_DONE" if code == 0 else "TRAIN_PART", r.step, flush=True); return code
    while r.step < a.steps:
        m = r.one(); now = time.perf_counter(); m["s"] = now - t; t = now; acc.append(m)
        if r.step % a.log_every == 0 or r.step == a.steps:
            row = {k: round(float(np.mean([x[k] for x in acc])), 5) for k in acc[0]}; row.update(step=r.step, s=round(float(np.median([x["s"] for x in acc])), 5)); log.write(json.dumps(row) + "\n"); log.flush(); acc = []
            if r.step % (a.log_every * 10) == 0: print(row, flush=True)
        if milestone(r.step): checkpoint(); t = time.perf_counter()
        if r.step % a.save_every == 0: r.save(last, did); t = time.perf_counter()
        if a.stop_at == r.step or (a.max_s and time.time() - t0 > a.max_s and r.step < a.steps): return stop(3)
    if dev == "cuda": print("peak GPU memory GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
    return stop(0)


# ---------------------------------------------------------------- export
IN = ["phoneme_ids", "tone_ids", "syl_pos", "voice_id", "speed", "pitch_shift", "pause"]


def feed(u, speed=1.0): return dict(phoneme_ids=np.array([u.phoneme_ids], np.int64), tone_ids=np.array([u.tone_ids], np.int64), syl_pos=np.array([u.syl_pos], np.int64), voice_id=np.array([0], np.int64), speed=np.array([speed], np.float32), pitch_shift=np.zeros(1, np.float32), pause=np.ones(1, np.float32))


def export(ckpt, out, min_pause=False, any_frontend=False, text="สวัสดีครับ วันนี้อากาศดีมาก"):
    import onnx, onnxruntime as ort
    from pathlib import Path
    from thai_frontend import phonemize
    out = common.outside_repo(out); s = torch.load(ckpt, map_location="cpu", weights_only=False)
    if s.get("head_only"): common.refuse("a head-only checkpoint has no text side; listen to it with render.py")
    common.same_frontend(s.get("frontend"), s.get("frontend_parts"), ckpt, stop=not any_frontend); os.makedirs(out, exist_ok=True); m = U.TinyVocaVi(U.ViModelConfig.from_dict(s["config"])).eval(); m.load_state_dict(s["model"]); e = U.TinyVocaViExportable(m, min_pause=min_pause).eval()
    x = feed(phonemize(text)); a = tuple(torch.from_numpy(x[k]) for k in IN); dyn = {k: {1: "tokens"} for k in ("phoneme_ids", "tone_ids", "syl_pos", "durations")}; dyn["audio"] = {1: "samples"}; f32, f16 = out + "/fp32.onnx", out + "/fp16.onnx"
    with torch.no_grad(): torch.onnx.export(e, a, f32, input_names=IN, output_names=["audio", "durations"], dynamic_axes=dyn, opset_version=17, do_constant_folding=True, dynamo=False)
    g = onnx.load(f32); onnx.helper.set_model_props(g, {"frontend": str(s.get("frontend")), "frontend_parts": json.dumps(s.get("frontend_parts")), "step": str(s["step"]), "size": str(s.get("size")), "sample_rate": str(common.SR)}); onnx.save(g, f32)      # the graph is not touched; fp16 inherits the notes
    U.convert_v02_fp16_storage(Path(f32), Path(f16)); res = dict(ops_dft="DFT" in {n.op_type for n in onnx.load(f16).graph.node}, step=s["step"])
    for name, f in (("fp32", f32), ("fp16", f16)):
        ses = session(f); res[name] = dict(mb=round(os.path.getsize(f) / 1e6, 2), cases=[])
        for t in (text, "ราคาเท่าไร", "เขาบอกว่าพรุ่งนี้ฝนอาจจะตกหนัก แต่เราก็ยังต้องออกเดินทางตามเวลาเดิม"):       # other lengths than the one that was traced
            x = feed(phonemize(t)); au, d = ses.run(None, {i.name: x[i.name] for i in ses.get_inputs()})
            with torch.no_grad(): pa, pd = e(*[torch.from_numpy(x[k]) for k in IN])
            T = []
            for _ in range(7): q = time.perf_counter(); ses.run(None, {i.name: x[i.name] for i in ses.get_inputs()}); T.append(time.perf_counter() - q)
            res[name]["cases"].append(dict(seconds=round(au.shape[1] / 24000, 2), durations_equal=bool(np.array_equal(d, pd.numpy())), peak=round(float(pa.abs().max()), 3), max_diff=round(float(np.abs(au - pa.numpy()).max()), 5) if au.shape == tuple(pa.shape) else None, mel_diff=mel_gap(au[0], pa[0].numpy()), ms=round(1000 * float(np.median(T)), 1), rtf=round(float(np.median(T)) / (au.shape[1] / 24000), 4)))
    json.dump(res, open(out + "/export.json", "w"), indent=1); print(json.dumps(res, indent=1)); return res


def mel_gap(a, b):
    """mean difference of log mels (natural log). fp16 rounding shifts the pitch a little, so the phase runs away and samples cannot be compared."""
    n = min(len(a), len(b)); f = U.SpectralLoss(24000).log_mel; return round(float((f(torch.from_numpy(a[None, :n].copy())) - f(torch.from_numpy(b[None, :n].copy()))).abs().mean()), 4)


def session(path):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1; return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def check_onnx(ses, path, any_frontend=False):
    """the voice file must have been trained with the front end that is about to feed it"""
    d = ses.get_modelmeta().custom_metadata_map; return common.same_frontend(d.get("frontend"), json.loads(d.get("frontend_parts", "null")), path, stop=not any_frontend)


def say(ses, u, speed=1.0):
    """-> wave (24 kHz), frames per token"""
    x = feed(u, speed); a, d = ses.run(None, {i.name: x[i.name] for i in ses.get_inputs()}); return a[0], d[0]


def args(argv=None):
    p = argparse.ArgumentParser(); p.add_argument("--data"); p.add_argument("--init", help="checkpoint to start from (checkpoints/*.pt); ignored once OUT/last.pt exists"); p.add_argument("--out", required=True); p.add_argument("--size", choices=SIZES, default="S"); p.add_argument("--head-only", action="store_true"); p.add_argument("--export"); p.add_argument("--min-pause", action="store_true"); p.add_argument("--any-frontend", action="store_true", help="export although the front end has changed"); p.add_argument("--check", action="store_true", help="no work: exit 0 if this run is finished, else 3")
    p.add_argument("--milestone", type=int, default=6000, help="checkpoint and held-out loss every N steps and at the end"); p.add_argument("--keep", type=int, default=0, help="keep the newest N checkpoints (0 = all)")
    for k, v in dict(steps=26000, gan_start=12000, gan_ramp=2500, warmup=1000, teacher_hold=3500, teacher_ramp=6000, batch_frames=4800, save_every=1000, log_every=20, max_s=0, stop_at=0).items(): p.add_argument("--" + k.replace("_", "-"), type=int, default=v)
    p.add_argument("--lr", type=float, default=4e-4); p.add_argument("--critic", type=float, default=.7, help="gradient norm of the critics' loss over that of the spectral loss")
    p.add_argument("--distil", help="checkpoint of a larger finished voice: its inner features guide this one"); p.add_argument("--distil-weight", type=float, default=2.0); p.add_argument("--cpu", action="store_true"); return p.parse_args(argv)


if __name__ == "__main__":
    a = args()
    if a.export: export(a.export, a.out, a.min_pause, a.any_frontend)
    else: sys.exit(train(a))
