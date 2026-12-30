"""train_clean.py --data DIR --out DIR --start RUN_DIR [options of train_th.py]: trial 1 of PLAN.md. Goes on from a finished student (i): text half frozen, sound half (acoustic_stack, prosody_projection, vocoder) trained with a noise input,
the spectral energy distance and the critics. Loop, exact resume, held-out loss and turns are train_th.py's.   load(CKPT) opens old and new voices."""
import math, os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H + "/../student_ctrl")
import torch, train_ctrl as C
from torch import nn
from torch.nn import functional as F
T, U = C.T, C.U; mod = sys.modules[C.Old.__module__]; pulse_train = mod.pulse_train; Head = mod.HNVocosHead; START = None; PARTS = ("acoustic_stack", "prosody_projection", "vocoder"); TRUE = .5


class NoisyHead(Head):
    """HNVocosHead.forward (Apache-2.0, tiny-voca-vi) + white noise of unit power, its spectrum shaped by one more layer"""
    voiced_cut = 0.0          # speaking only: dB taken off the noise in voiced frames (0 = as trained); travels in the checkpoint recipe
    def __init__(self, c): super().__init__(c); self.noise_head = nn.Linear(c.vocos_dim, self.bins); nn.init.zeros_(self.noise_head.weight); nn.init.constant_(self.noise_head.bias, -7.0)
    def stft(self, x, n): return torch.stft(x.float(), self.fft, self.hop, window=self.window, center=True, pad_mode="constant", return_complex=True)[..., :n]
    def forward(self, hidden, lengths, mask=None, f0=None, voicing_prob=None, phase=None, noise=None):
        n = hidden.shape[1]; samples = n * self.hop; audible = torch.arange(samples, device=hidden.device)[None] < (lengths * self.hop)[:, None]; last = (lengths - 1).clamp_min(0)[:, None]
        p = pulse_train(f0.float().gather(1, torch.minimum(torch.arange(n, device=f0.device)[None], last)), self.sample_rate, self.hop, self.harmonic_limit, phase)
        if voicing_prob is not None: p = p * self._upsample_gate(voicing_prob)
        h = self.stft(p * audible, n); z = self.stft(torch.randn(len(hidden), samples, device=hidden.device) if noise is None else noise, n) / self.window.square().sum().sqrt()
        m = 1.0 if mask is None else mask[:, None, :]; hidden = hidden if mask is None else hidden * mask[..., None]
        x = (self.in_proj(hidden.transpose(1, 2)) + self.harm_proj((torch.cat((h.real, h.imag), 1) * .05).to(hidden.dtype))) * m
        for b in self.blocks: x = (x + b["pw2"](F.gelu(b["pw1"](b["norm"](b["dw"](x).transpose(1, 2))))).transpose(1, 2)) * m
        x = self.final_norm(x.transpose(1, 2)); a, b, r, q = (v.transpose(1, 2) for v in self.head(x).float().split(self.bins, -1)); mag = lambda v: torch.exp(v.clamp(-12.0, 4.0))
        noise = mag(self.noise_head(x).float().transpose(1, 2)); noise = noise * 10 ** (-self.voiced_cut / 20 * voicing_prob.float()[:, None, :n]) if self.voiced_cut and voicing_prob is not None else noise
        s = (h * torch.polar(mag(a), b) + torch.polar(mag(r), q) + z * noise) * self.spec_mask
        return torch.istft(F.pad(s, (0, 1), mode="replicate"), self.fft, self.hop, window=self.window, center=True, length=samples) * audible


class Wrapper(C.Wrapper):
    def __init__(self, c, start):
        super().__init__(c); old = torch.load(start + "/last.pt", map_location="cpu", weights_only=False)["system"] if start else None; self.model.vocoder = NoisyHead(c)
        if start: r = self.load_state_dict(old, strict=False); assert set(r.missing_keys) == {"model.vocoder.noise_head.weight", "model.vocoder.noise_head.bias"} and not r.unexpected_keys, r
        [p.requires_grad_(n.split(".")[0] in PARTS) for n, p in self.model.named_parameters()]
    def train(self, mode=True): super().train(mode); [m.train(mode and n in PARTS) for n, m in self.model.named_children()]; return self
    def pair(self, a, b, n):
        """distance of two made sounds: the log parts of SpectralLoss"""
        S, tot = self.spectral, 0.0
        for fft, hop in S.resolutions:
            p, t = (U_mag(x, fft, hop, getattr(S, f"window_{fft}")).clamp_min(1e-5).log() for x in (a, b)); k = (torch.arange(p.shape[-1], device=p.device)[None] * hop < n[:, None]).float()[:, None]; tot = tot + ((p - t).abs() * k).sum() / (k.sum() * p.shape[1]).clamp_min(1)
        p, t = S.log_mel(a), S.log_mel(b); k = (torch.arange(p.shape[-1], device=p.device)[None] * S.mel[1] < n[:, None]).float()[:, None]; return tot / len(S.resolutions), ((p - t).abs() * k).sum() / (k.sum() * p.shape[1]).clamp_min(1)
    def objective(self, b, _):
        m, c = self.model, self.model.config; v = b["voice_ids"]; p = b["prosody"]
        with torch.no_grad(): h, tm = m.encode(b["phoneme_ids"], b["tone_ids"], b["syl_pos"], b["token_lengths"], v); fr, fm, n = m.expand(h, b["durations"], tm, v); ph, own = m.predict_prosody(fr, fm); own = own.float()
        true = torch.rand(len(n), device=n.device) < (TRUE if self.training else 0.0); a = m.decode(ph, torch.where(true[:, None, None], p, m.hard_prosody(own)).to(ph.dtype), fm)
        ml = U.masked_mean((self.mel_head(a).float() - (b["mel"] - c.mel_mean) / c.mel_scale).abs().mean(-1), fm); phase = 2 * math.pi * torch.rand(len(n), device=n.device); say = lambda: m.vocoder(a, n, fm, f0=m.frequency(p[..., 0]), voicing_prob=p[..., 1], phase=phase)
        w, w2 = say(), say(); s1, m1 = self.spectral(w, b["wave"], n * c.hop); s2, m2 = self.spectral(w2, b["wave"], n * c.hop); s3, m3 = self.pair(w, w2, n * c.hop); f = lambda x: float(x.detach())
        recon = (s1 + s2) + 5 * (m1 + m2) - .5 * (2 * s3 + 10 * m3); return 2 * ml + recon, recon, w, dict(stft=f(s1), mel=f(m1), pair=f(m3), score=f((m1 + m2) / 2 - m3 / 2), melhead=f(ml))


U_mag = sys.modules[U.SpectralLoss.__module__].magnitude


class Run(T.Run):
    def __init__(self, a, items, device):
        super().__init__(a, items, device); torch.manual_seed(T.SEED); self.system = Wrapper(self.c, START).to(device).train(); 
        if START: s = torch.load(START + "/last.pt", map_location="cpu", weights_only=False); self.critics.load_state_dict(s["critics"]); self.copt.load_state_dict(s["copt"]); self.scale = s["scale"]
        self.opt = torch.optim.AdamW([p for p in self.system.parameters() if p.requires_grad], lr=a.lr, betas=(.8, .99), weight_decay=.01)


_recipe, _load = T.recipe, C.load
def load(ckpt):
    s = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "clean" not in s["recipe"]: return _load(ckpt)
    c = C.CtrlConfig.from_dict(s["config"]); m = C.Voice(c); m.vocoder = NoisyHead(c); m.load_state_dict(s["model"]); m.vocoder.voiced_cut = float(s["recipe"].get("voiced_cut", 0)); return m.eval(), s["config"]["controls"]
C.load = load


def main(argv):
    global START; 
    if "--start" in argv: i = argv.index("--start"); START = os.path.abspath(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    a = T.args(argv)
    if not (START or a.init): C.common.refuse("give --start RUN_DIR or --init CHECKPOINT")
    T.Run = Run; T.recipe = lambda a: dict(_recipe(a), clean="trial1", start=os.path.basename(START or "init"), true=TRUE)
    if a.head_only or a.distil or a.export: C.common.refuse("not made for this")
    C.table(a.data); return T.train(a)


if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
