"""train_sharp.py --data DIR --out DIR --start RUN_DIR [options of train_th.py]: trial 2 of PLAN.md. Goes on from trial 1; the same parts are trained (text half frozen). New:
1. the spectral loss and the critics work on the same pieces: WINDOWS pieces of INNER frames per clip. Before, the critics saw one piece of 32 frames of a clip (mean 487 frames), the pull to the average saw all of it.
   The acoustic stack still reads the whole sentence; only the waveform head is cut, with a margin wider than its reach (3 + 4 x 3 frames), so a piece sounds as in the whole clip.
2. three more critics on LOG spectra, 512 / 1024 / 2048 points (fast detail / between / the valleys between harmonics); the old six go on.
3. feature matching 10 instead of 30: it is one more pull to one given recording; 10 = the proportion of HiFi-GAN's sums."""
import math, os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import torch, train_clean as N
from torch import nn
from torch.nn import functional as F
T, U, C = N.T, N.U, N.C; L_ = sys.modules[U.SpectralLoss.__module__]; INNER, MARGIN, WINDOWS, FM = 128, 20, 1, 10.0


class LogSpec(L_.SpectrogramDiscriminator):
    """the upstream critic, but it reads the logarithm: a valley 30 dB down counts as much as a peak"""
    def forward(self, wave):
        x = (L_.magnitude(wave, self.fft, self.hop, self.window).clamp_min(1e-4).log().transpose(1, 2)[:, None] + 4) / 3; f = []
        for l in self.layers: x = F.leaky_relu(l(x), .1); f.append(x)
        return self.output(x), f


class Wrapper(N.Wrapper):
    def __init__(self, c, start):
        C.Wrapper.__init__(self, c); self.model.vocoder = N.NoisyHead(c); start and self.load_state_dict(torch.load(start + "/last.pt", map_location="cpu", weights_only=False)["system"]); [p.requires_grad_(n.split(".")[0] in N.PARTS) for n, p in self.model.named_parameters()]
    def pieces(self, x, at, keep):
        """[B, T, ...] -> [B * WINDOWS, W, ...]; frames outside the clip are 0"""
        B, K, W = at.shape; y = x[torch.arange(B, device=x.device)[:, None, None], at.clamp(0, x.shape[1] - 1)]; return (y * keep.reshape(B, K, W, *[1] * (x.dim() - 2))).flatten(0, 1)
    def sharp(self, b):
        """-> loss of the picture + spectral loss, that of one draw (graph to wave), wave, real wave, numbers; waves are the inner pieces"""
        m, c = self.model, self.model.config; v, p = b["voice_ids"], b["prosody"]
        with torch.no_grad(): h, tm = m.encode(b["phoneme_ids"], b["tone_ids"], b["syl_pos"], b["token_lengths"], v); fr, fm, n = m.expand(h, b["durations"], tm, v); ph, own = m.predict_prosody(fr, fm); own = own.float()
        true = torch.rand(len(n), device=n.device) < N.TRUE; a = m.decode(ph, torch.where(true[:, None, None], p, m.hard_prosody(own)).to(ph.dtype), fm); ml = U.masked_mean((self.mel_head(a).float() - (b["mel"] - c.mel_mean) / c.mel_scale).abs().mean(-1), fm)
        L = min(INNER, int(n.min())); s = (torch.rand(len(n), WINDOWS, device=n.device) * (n[:, None] - L + 1)).long(); at = s[..., None] + torch.arange(-MARGIN, L + MARGIN, device=n.device); keep = (at >= 0) & (at < n[:, None, None]); W = at.shape[-1]
        g = lambda x: self.pieces(x, at, keep); hid, f0, vo, k = g(a), g(m.frequency(p[..., 0])[..., None])[..., 0].clamp_min(c.f0_min), g(p[..., 1:2])[..., 0], keep.flatten(0, 1); ln = torch.full((len(hid),), W, device=n.device); ph0 = 2 * math.pi * torch.rand(len(hid), device=n.device)
        cut = lambda w: w[:, MARGIN * c.hop:(MARGIN + L) * c.hop]; say = lambda: cut(m.vocoder(hid, ln, k, f0=f0, voicing_prob=vo, phase=ph0)); w, w2 = say(), say(); i = (s[..., None] * c.hop + torch.arange(L * c.hop, device=n.device)).flatten(1); y = b["wave"].gather(1, i).view(-1, L * c.hop); q = torch.full((len(w),), L * c.hop, device=n.device)
        s1, m1 = self.spectral(w, y, q); s2, m2 = self.spectral(w2, y, q); s3, m3 = self.pair(w, w2, q); f = lambda x: float(x.detach()); recon = (s1 + s2) + 5 * (m1 + m2) - .5 * (2 * s3 + 10 * m3)
        return 2 * ml + recon, recon, w, y, dict(stft=f(s1), mel=f(m1), pair=f(m3), score=f((m1 + m2) / 2 - m3 / 2), melhead=f(ml))


class Run(T.Run):
    def __init__(self, a, items, device):
        super().__init__(a, items, device); torch.manual_seed(T.SEED); s = torch.load(N.START + "/last.pt", map_location="cpu", weights_only=False) if N.START else None; self.system = Wrapper(self.c, N.START).to(device).train()
        s and self.critics.load_state_dict(s["critics"]); self.critics.networks.extend([LogSpec(*r) for r in ((512, 128), (1024, 256), (2048, 512))]); self.critics.to(device); self.copt = torch.optim.AdamW(self.critics.parameters(), lr=3e-4, betas=(.8, .99), weight_decay=0.0)
        self.opt = torch.optim.AdamW([p for p in self.system.parameters() if p.requires_grad], lr=a.lr, betas=(.8, .99), weight_decay=.01)
    def one(self):
        a, S, D = self.a, self.system, self.critics; self.step += 1; step = self.step; amp = lambda: torch.amp.autocast(self.dev, dtype=torch.bfloat16, enabled=self.dev == "cuda"); lr = U.lr_schedule(step, a.lr, a.warmup, a.steps)
        for g in self.opt.param_groups: g["lr"] = lr
        b = U.collate_batch(self.batcher.next_batch(), self.c.hop, self.dev); self.opt.zero_grad(set_to_none=True); self.copt.zero_grad(set_to_none=True)
        with amp(): loss, recon, wave, real, m = S.sharp(b); dl = U.discriminator_loss(D(real), D(wave.detach()))
        dl.backward(); nn.utils.clip_grad_norm_(D.parameters(), 10.0); self.copt.step(); adv = fm = 0.0
        if step >= a.gan_start:          # before it only the critics learn from the critics
            D.requires_grad_(False)
            try:
                with amp():
                    with torch.no_grad(): rf = D(real)
                    adv, fm = U.generator_gan_loss(rf, D(wave)); gan = adv + FM * fm
                g = step - a.gan_start + 1
                if g == 1 or g % 20 == 0: rg, gg = (torch.autograd.grad(x, wave, retain_graph=True)[0].norm() for x in (recon, gan)); self.scale = float((a.critic * min(1.0, g / max(a.gan_ramp, 1)) * rg / gg.clamp_min(1e-12)).clamp(max=2000.0))
                (loss + self.scale * gan).backward()
            finally: D.requires_grad_(True)
        else: loss.backward()
        nn.utils.clip_grad_norm_(S.parameters(), 10.0); self.opt.step(); loss = float(loss)
        if not math.isfinite(loss): raise SystemExit(f"loss is not finite at step {step}")
        return dict(step=step, loss=loss, **m, d=float(dl), adv=float(adv), fm=float(fm), scale=self.scale, lr=lr, frames=int(b["frame_lengths"].sum()), padded=wave.numel() // self.c.hop)


def main(argv):
    N.START = None
    if "--start" in argv: i = argv.index("--start"); N.START = os.path.abspath(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    a = T.args(argv)
    if not (N.START or a.init): C.common.refuse("give --start RUN_DIR or --init CHECKPOINT")
    T.Run = Run; T.recipe = lambda a: dict(N._recipe(a), clean="trial2", start=os.path.basename(N.START or "init"), true=N.TRUE, pieces=[WINDOWS, INNER], fm=FM)
    if a.head_only or a.distil or a.export: C.common.refuse("not made for this")
    C.table(a.data); return T.train(a)


if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
