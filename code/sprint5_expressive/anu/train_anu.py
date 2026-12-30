"""train_anu.py --data DIR --out DIR --size HN159 [--round-from 18000] [options of ../../sprint4_tiny/stage1/train/train_th.py]: Anu from zero. Loop, exact resume, held-out loss and turns are train_th.py's.
Text side: upstream's losses + pitch movement over 1 and 4 frames (kome-tts). Sound side: trial 2's (spectral energy distance on two noise draws, 2008.01160; pieces of 128 frames; six old critics and three on log spectra), three pieces per clip before the critics, one with them.
From --round-from on the network speaks and learns with rounded numbers (net_anu.BITS), so that the finished file IS what was trained.   load(CKPT) opens it for speak.py and the pages."""
import json, math, os, sys, types
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); V = sys.argv; sys.argv = V[:1]
import torch, net_anu as A, train_sharp as S, speak as SP
sys.argv = V
from torch import nn
from torch.nn import functional as F
C, T, U, N = A.C, A.T, A.U, A.N; INNER, MARGIN, FM, HEAR = S.INNER, 28, S.FM, 500; ROUND = 18000; SP_ID = N.SP; T.SIZES = {**T.SIZES, **{k: dict(channels=n["d"], feedforward=n["ff"], predictor_channels=n["d"], vocos_dim=n["d"], vocos_hidden=n["ff"], dropout=0.0) for k, n in A.NETS.items()}}
_collate = U.collate_batch; U.collate_batch = lambda items, hop, dev: _collate([N.drop_sp(x) for x in items], hop, dev)


class System(nn.Module):
    pair, pieces = S.N.Wrapper.pair, S.Wrapper.pieces; windows = 3
    def __init__(s, c, name): super().__init__(); s.model = A.Anu(c, A.NETS[name]); s.mel_head = nn.Linear(c.channels, c.n_mels); s.spectral = U.SpectralLoss(c.sample_rate)
    def objective(s, b, tp):
        with torch.amp.autocast(b["mel"].device.type, enabled=False):          # small network, and pitch needs the precision
            m, c, v, p, dur = s.model, s.model.config, b["voice_ids"], b["prosody"], b["durations"]; mean, sd = U.masked_mean, U.masked_std; h, tm = m.encode(b["phoneme_ids"], b["tone_ids"], b["syl_pos"], b["token_lengths"], v); o = m.duration(h, tm); there = dur > 0
            ld = mean((o[..., 0] - torch.log1p(dur.float())).square(), tm & there); lp = mean(F.binary_cross_entropy_with_logits(o[..., 1], there.float(), reduction="none"), tm & (b["tone_ids"] == 0)); fr, fm, n = m.expand(h, dur, tm, v); ph, own = m.predict_prosody(fr, fm); lf, tf, tv = own[..., 0], p[..., 0], p[..., 1]; sung = fm * tv
            lpit = mean((lf - tf).abs(), fm * (tv + .1 * (1 - tv))); spread = mean((sd(lf, sung) - sd(tf, sung)).abs(), (sung.sum(1) >= 10).float()); lv = mean(F.binary_cross_entropy_with_logits(own[..., 1], tv, reduction="none"), fm); le = mean((own[..., 2] - p[..., 2]).abs(), fm)
            move = sum(mean(((lf[:, k:] - lf[:, :-k]) - (tf[:, k:] - tf[:, :-k])).abs(), sung[:, k:] * sung[:, :-k]) for k in (1, 4))
            true = torch.rand(len(n), device=n.device) < tp; a = m.decode(ph, torch.where(true[:, None, None], p, m.hard_prosody(own.detach())), fm); ml = mean((s.mel_head(a) - (b["mel"] - c.mel_mean) / c.mel_scale).abs().mean(-1), fm)
            L, K = min(INNER, int(n.min())), s.windows if s.training else 1; st = (torch.rand(len(n), K, device=n.device) * (n[:, None] - L + 1)).long(); at = st[..., None] + torch.arange(-MARGIN, L + MARGIN, device=n.device); keep = (at >= 0) & (at < n[:, None, None]); W = at.shape[-1]
            g = lambda x: s.pieces(x, at, keep); hid, f0, vo, k = g(a), g(m.frequency(tf)[..., None])[..., 0].clamp_min(c.f0_min), g(p[..., 1:2])[..., 0], keep.flatten(0, 1); ln = torch.full((len(hid),), W, device=n.device); ph0 = 2 * math.pi * torch.rand(len(hid), device=n.device); m.ctl["v"] = v.repeat_interleave(K, 0)
            say = lambda: m.vocoder(hid, ln, k, f0=f0, voicing_prob=vo, phase=ph0)[:, MARGIN * c.hop:(MARGIN + L) * c.hop]; w, w2 = say(), say(); i = (st[..., None] * c.hop + torch.arange(L * c.hop, device=n.device)).flatten(1); y = b["wave"].gather(1, i).view(-1, L * c.hop); q = torch.full((len(w),), L * c.hop, device=n.device)
            s1, m1 = s.spectral(w, y, q); s2, m2 = s.spectral(w2, y, q); s3, m3 = s.pair(w, w2, q); recon = (s1 + s2) + 5 * (m1 + m2) - .5 * (2 * s3 + 10 * m3); b["real"] = y
            loss = ld + lp + 3 * lpit + 2.5 * spread + 4 * move + lv + le + 2 * ml + recon
        return loss, recon, w, {k: float(x.detach()) for k, x in dict(dur=ld, pitch=lpit, spread=spread, move=move, voicing=lv, energy=le, melhead=ml, stft=s1, mel=m1, score=(m1 + m2) / 2 - m3 / 2).items()}


class Run(T.Run):
    def __init__(s, a, items, device):
        s.a, s.dev = a, device; torch.manual_seed(T.SEED); s.c = T.config(a.size); s.step, s.scale = 0, 1.0; s.system = System(s.c, a.size).to(device).train(); s.critics = U.Discriminators(periods=(2, 3, 5, 7, 11), resolutions=((1024, 256),)); s.critics.networks.extend([S.LogSpec(*r) for r in ((512, 128), (1024, 256), (2048, 512))]); s.critics.to(device)
        s.opt = torch.optim.AdamW(s.system.parameters(), lr=a.lr, betas=(.8, .99), weight_decay=.01); s.copt = torch.optim.AdamW(s.critics.parameters(), lr=3e-4, betas=(.8, .99), weight_decay=0.0); s.batcher = U.MultiVoiceBucketBatcher(items, max_frames=a.batch_frames, max_batch=16, seed=T.SEED)
        print(f"{a.size}: {sum(p.numel() for p in s.system.model.parameters()):,} numbers, counted file {A.packed(s.system.model):,} bytes", flush=True)
    def one(s):
        a, Y, D = s.a, s.system, s.critics; s.step += 1; step = s.step; hear, judge = step >= a.gan_start - HEAR, step >= a.gan_start; Y.windows = 1 if hear else 3; Y.model.round(step >= ROUND); lr = U.lr_schedule(step, a.lr, a.warmup, a.steps); amp = lambda: torch.amp.autocast(s.dev, dtype=torch.bfloat16, enabled=s.dev == "cuda")
        for g in s.opt.param_groups: g["lr"] = lr; g["weight_decay"] = 0.0 if step >= ROUND else .01
        b = U.collate_batch(s.batcher.next_batch(), s.c.hop, s.dev); s.opt.zero_grad(set_to_none=True); loss, recon, wave, m = Y.objective(b, U.teacher_schedule(step, a.teacher_hold, a.teacher_ramp)); real = b["real"]; d = adv = fm = 0.0
        if hear:
            s.copt.zero_grad(set_to_none=True)
            with amp(): dl = U.discriminator_loss(D(real), D(wave.detach()))
            dl.backward(); nn.utils.clip_grad_norm_(D.parameters(), 10.0); s.copt.step(); d = float(dl)
        if judge:
            D.requires_grad_(False)
            try:
                with amp():
                    with torch.no_grad(): rf = D(real)
                    adv, fm = U.generator_gan_loss(rf, D(wave)); gan = adv + FM * fm
                g = step - a.gan_start + 1
                if g == 1 or g % 20 == 0: rg, gg = (torch.autograd.grad(x, wave, retain_graph=True)[0].norm() for x in (recon, gan)); s.scale = float((a.critic * min(1.0, g / max(a.gan_ramp, 1)) * rg / gg.clamp_min(1e-12)).clamp(max=2000.0))
                (loss + s.scale * gan).backward()
            finally: D.requires_grad_(True)
        else: loss.backward()
        nn.utils.clip_grad_norm_(Y.parameters(), 10.0); s.opt.step(); loss = float(loss)
        if not math.isfinite(loss): raise SystemExit(f"loss is not finite at step {step}")
        return dict(step=step, loss=loss, **m, d=d, adv=float(adv), fm=float(fm), scale=s.scale, lr=lr, frames=int(b["frame_lengths"].sum()), padded=wave.numel() // s.c.hop)
    def load(s, *k): super().load(*k); s.system.model.round(s.step >= ROUND)


_recipe, _load = T.recipe, C.load
def load(ckpt):
    s = torch.load(ckpt, map_location="cpu", weights_only=False); r = s["recipe"]
    if "anu" not in r: return _load(ckpt)
    m = A.Anu(C.CtrlConfig.from_dict(s["config"]), r["net"]); m.load_state_dict(s["model"])
    if s["step"] >= r["round_from"] and not s.get("hard"): A.BITS.update(r["bits"]); A.harden(m.round())
    m.vocoder.voiced_cut = float(r.get("voiced_cut", 0)); return m.eval(), s["config"]["controls"]
C.load = load; _synth = SP.synth
def nosp(u): k = [i for i, p in enumerate(u.phoneme_ids) if p != SP_ID]; return types.SimpleNamespace(**{n: [getattr(u, n)[i] for i in k] for n in ("phoneme_ids", "tone_ids", "syl_pos")})
SP.synth = lambda m, u, *a, **k: _synth(m, nosp(u) if isinstance(m, A.Anu) else u, *a, **k)


def main(argv):
    global ROUND
    if "--round-from" in argv: i = argv.index("--round-from"); ROUND = int(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    a = T.args(argv); T.Run = Run; T.recipe = lambda a: dict(_recipe(a), anu=1, net=A.NETS[a.size], bits=A.BITS, round_from=ROUND, pieces=[3, 1, INNER], fm=FM)
    if a.head_only or a.distil or a.export: C.common.refuse("not made for this")
    C.table(a.data); return T.train(a)


if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
