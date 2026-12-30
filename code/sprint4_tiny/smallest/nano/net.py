"""The small Thai voices of smallest/PLAN.md (sizes A, B, C): symbols -> token blocks -> lengths -> frames -> frame blocks -> pitch, voicing, spectrum numbers -> fixed harmonics + noise.
Published parts: ConvNeXt blocks (2201.03545; for sound Vocos 2306.00814), fixed harmonics + noise (DDSP 2001.04643), cosine shapes of the spectrum (cepstrum), convolution spacing 1, 2, 4 (as in kome-tts, Apache-2.0,
costs no numbers), place in the syllable and in the sentence as inputs (context labels of HMM speech synthesis). The 61-number pitch table of ladder.py is NOT used. `<sp>` is dropped: the small reader gives no word boundaries."""
import math, os, sys, torch
from torch import nn
from torch.nn import functional as F
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [p for p in (H + "/../sound_scripts", H + "/../../stage1/train", H + "/../../stage0/frontend") if p not in sys.path]
import hn
from thai_frontend import SYMBOLS
SP = SYMBOLS.index("<sp>"); HOP, SR, FFT, K = hn.HOP, hn.SR, hn.FFT, hn.K
SIZES = {"A": dict(e=32, d=84, tok=3, frm=3, k=64), "B": dict(e=8, d=40, tok=3, frm=3, k=24), "C": dict(e=8, d=24, tok=2, frm=2, k=24)}; SPACE = (1, 2, 4)


def drop_sp(x):
    """a clip without `<sp>`; its few frames go to the token before it"""
    keep = [i for i, p in enumerate(x["phoneme_ids"].tolist()) if p != SP]
    if len(keep) == len(x["phoneme_ids"]): return x
    out, last = {}, keep[0]
    for i, (p, d) in enumerate(zip(x["phoneme_ids"].tolist(), x["durations"].tolist())):
        if p != SP: last = i; out[i] = d
        else: out[last] = out.get(last, 0) + d
    k = torch.tensor(keep); return dict(x, **{n: x[n][k] for n in ("phoneme_ids", "tone_ids", "syl_pos")}, durations=torch.tensor([out[i] for i in keep], dtype=x["durations"].dtype))


def ids(u):
    """front end output -> three tensors [1, tokens] without `<sp>`"""
    k = [i for i, p in enumerate(u.phoneme_ids) if p != SP]; return [torch.tensor([[a[i] for i in k]]) for a in (u.phoneme_ids, u.tone_ids, u.syl_pos)]


class Block(nn.Module):
    def __init__(s, d, kern, space):
        super().__init__(); s.dw = nn.Conv1d(d, d, kern, padding=kern // 2 * space, dilation=space, groups=d); s.n = nn.LayerNorm(d); s.p1 = nn.Linear(d, d); s.p2 = nn.Linear(d, d); s.gamma = nn.Parameter(torch.full((d,), .3))
    def forward(s, x, m):                      # x [B, T, d], m [B, T, 1]; zeros outside, as at the ends of a single clip
        y = s.p2(F.gelu(s.p1(s.n(s.dw((x * m).transpose(1, 2)).transpose(1, 2))))); return (x + (y if s.gamma is None else s.gamma * y)) * m
    def fold(s):
        """the norm's own weights and the residual weight go into the matrices around them; same output, 3 d numbers fewer"""
        if s.gamma is None: return
        with torch.no_grad(): s.p1.bias += s.p1.weight @ s.n.bias; s.p1.weight *= s.n.weight; s.p2.weight *= s.gamma[:, None]; s.p2.bias *= s.gamma
        s.n = nn.LayerNorm(len(s.gamma), elementwise_affine=False); s.gamma = None


class Nano(nn.Module):
    def __init__(s, e, d, tok, frm, k, kern=5):
        super().__init__(); s.phone, s.tone, s.place = nn.Embedding(len(SYMBOLS), e), nn.Embedding(6, e), nn.Embedding(4, e); s.proj = nn.Linear(e, d)
        s.tok = nn.ModuleList(Block(d, kern, SPACE[i]) for i in range(tok)); s.frm = nn.ModuleList(Block(d, kern, SPACE[i]) for i in range(frm)); s.dur = nn.Linear(d, 2); s.pos = nn.Linear(6, d); s.head = nn.Linear(d, 2 + k)
        a = 40 if k == 64 else round(k * 2 / 3); s.a = a; s.register_buffer("P", torch.eye(40) if k == 64 else hn.dct(40, a) * 40 ** .5, persistent=False); s.register_buffer("Q", torch.eye(24) if k == 64 else hn.dct(24, k - a) * 24 ** .5, persistent=False)
        with torch.no_grad():
            s.dur.weight.mul_(.1); s.dur.bias.copy_(torch.tensor([2., 0.])); s.head.weight.mul_(.1); s.head.bias.zero_(); s.head.bias[0] = -.5
            if k == 64: s.head.bias[2:] = -4
            else: s.head.bias[2] = s.head.bias[2 + a] = -4       # shape 0 is the mean level
    @property
    def vocoder(s): return s.head                                 # train_th.py prints its size
    def tokens(s, ph, t, q, m):
        x = s.proj(s.phone(ph) + s.tone(t) + s.place(q)) * m
        for b in s.tok: x = b(x, m)
        return x
    def frames(s, x, q, t, dur):
        """dur [B, T] -> frame features [B, F, d], frame mask. Places: in the sound, in the syllable, in the sentence"""
        n = dur.sum(1); Fr = int(n.max()); B, Tk = dur.shape; end = torch.cumsum(dur, 1); r = torch.arange(Fr, device=x.device)[None].expand(B, -1).contiguous(); fm = r < n[:, None]; i = torch.searchsorted(end, r, right=True).clamp(max=Tk - 1)
        syl = torch.cumsum(((q == 0) & (t > 0)).long(), 1) * 2 + (t == 0).long()                     # a pause symbol is a unit of its own
        first = torch.cat((torch.ones_like(syl[:, :1], dtype=torch.bool), syl[:, 1:] != syl[:, :-1]), 1); u = torch.cumsum(first.long(), 1) - 1; L = torch.zeros(B, Tk, device=x.device).scatter_add(1, u, dur.float()); S = torch.cumsum(L, 1) - L; g = lambda a: a.gather(1, i); c = r + .5
        du = g(dur).float().clamp_min(1); a = (c - g(end - dur)) / du; ui = g(u); b = (c - S.gather(1, ui)) / L.gather(1, ui).clamp_min(1); p = torch.stack((a, 1 - a, du.log() / 3, b, b * b, c / n[:, None].clamp_min(1)), -1)
        return (x.gather(1, i[..., None].expand(-1, -1, x.shape[-1])) + s.pos(p)) * fm[..., None], fm
    def decode(s, h, fm):
        for b in s.frm: h = b(h, fm[..., None])
        y = s.head(h).float(); return y[..., 0], y[..., 1], y[..., 2:2 + s.a] @ s.P, y[..., 2 + s.a:] @ s.Q       # log(f0 / 200), voicing logit, 40 + 24 levels
    def lengths(s, x, t, speed=1.0):
        o = s.dur(x); d = torch.expm1(o[..., 0]) / speed; ph = t > 0; return torch.where(ph, d.round().clamp(1, 80), d.round().clamp(0, 80) * (o[..., 1] > 0)).long()
    @torch.no_grad()
    def controls(s, ph, t, q, speed=1.0, dur=None):
        m = torch.ones_like(ph)[..., None].float(); x = s.tokens(ph, t, q, m); dur = s.lengths(x, t, speed) if dur is None else dur; h, fm = s.frames(x, q, t, dur); lf, v, A, N = s.decode(h, fm); return (200 * torch.exp(lf.clamp(-1.4, 1.1))), (v > 0).float(), A, N, dur
    def say(s, ph, t, q, speed=1.0, seed=1): f, v, A, N, dur = s.controls(ph, t, q, speed); return hn.synth(f[0], v[0], A[0], N[0], seed), dur[0]
    def fold(s):
        [b.fold() for b in (*s.tok, *s.frm)]
        if s.pos.bias is not None:
            with torch.no_grad(): s.pos.weight[:, :2] += s.pos.bias[:, None]                          # place + (1 - place) = 1
            s.pos.bias = None


class Sound(nn.Module):
    """hn.synth for a batch, on any device; no learned number"""
    def __init__(s):
        super().__init__(); [s.register_buffer(n, v.clone(), persistent=False) for n, v in dict(minph=hn.MINPH, n2bin=hn.N2BIN, win=hn.WIN, order=hn.ORD).items()]
    def forward(s, f0, v, A, N, noise=None):
        B, T = f0.shape; r = (torch.arange(HOP, device=f0.device) / HOP).reshape(1, 1, HOP, 1)
        def up(x): y = torch.cat((x, x[:, -1:]), 1)[:, :, None]; q = r.to(x.dtype); return (y[:, :-1] * (1 - q) + y[:, 1:] * q).reshape(B, T * HOP, -1)
        kf = f0[..., None] * s.order; i, a = hn.place(kf, hn.HB); amp = (A.gather(2, i) * (1 - a) + A.gather(2, i + 1) * a).clamp(max=4).exp() * ((.95 * SR / 2 - kf) / (.05 * SR / 2)).clamp(0, 1) * v[..., None]
        b = (kf * FFT / SR).clamp(0, FFT // 2 - 1e-3); j = b.floor().long(); P = A @ s.minph; ph = P.gather(2, j) * (1 - b + j) + P.gather(2, (j + 1).clamp(max=FFT // 2)) * (b - j)
        phi = 2 * math.pi * torch.cumsum(up(torch.log(f0)[..., None].double()).exp()[..., 0] / SR, 1).remainder(1.0).float(); arg = phi[..., None] * s.order; harm = (up(amp * torch.cos(ph)) * torch.sin(arg) + up(amp * torch.sin(ph)) * torch.cos(arg)).sum(-1)
        w = torch.randn(B, FFT // 2 + 1, T + 1, 2, device=f0.device) if noise is None else noise; e = (N @ s.n2bin).clamp(max=4).exp().transpose(1, 2); e = torch.cat((e, e[..., -1:]), 2)
        return harm + torch.istft(torch.complex(w[..., 0] * e, w[..., 1] * e), FFT, HOP, window=s.win, length=T * HOP)


def count(m): return sum(p.numel() for p in m.parameters())
