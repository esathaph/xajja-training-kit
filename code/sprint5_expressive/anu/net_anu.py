"""Xajja 1 Anu, the small network: student (i)'s order of work (text -> lengths -> pitch, voicing, energy -> picture -> waveform head with pulses and noise) with far fewer numbers.
What makes it small (research/REPORT.md): one block used several times, each pass with its own scale and shift (ALBERT 1909.11942; kome-tts); the 12 dials act through scale and shift in every stage (FiLM 1709.07871);
factored symbol table, harmonic input (rank 16) and head (rank 40); noise layer with 32 fixed mel bands. Norms carry no numbers of their own: scale and shift of the pass do that work.
Ours, unproven at this size: all of it together. `<sp>` is dropped (the small reader gives none)."""
import math, os, sys
H = os.path.dirname(os.path.abspath(__file__)); [sys.path.insert(0, p) for p in (H + "/../../sprint4_tiny/smallest/nano", H + "/../clean_trials")]
import torch, train_clean as TC, net as N, hn
from torch import nn
from torch.nn import functional as F
C, T, U = TC.C, TC.T, TC.U; blocks = sys.modules[U.TinyVocaVi.__mro__[2].__module__]; from tiny_voca_vi.blocks import length_mask, rotary_table, rotate
NETS = {"HN159": dict(d=64, e=16, ff=160, heads=4, enc=4, pros=2, ac=(1, 2), voc=(1, 2, 4, 1), rh=16, rk=40, bands=32),
        "HN257": dict(d=80, e=16, ff=224, heads=4, enc=4, pros=2, ac=(1, 2), voc=(1, 2, 4, 1), rh=24, rk=56, bands=32)}
BITS = dict(emb=8, dials=8, text=6, dur=8, sound=4)          # matrices; offsets always 8


def cuts(bits): return [1.] if bits > 6 else [1., .9, .8, .7, .6, .5] + ([.4, .3, .2] if bits < 3 else [])          # the last three since the squeezing experiment (O-41); run 1 had no matrix under 4 bits


def rounded(w, bits):
    """w on a grid of 2^bits - 1 steps, one scale per row (short rows: one per matrix), scale = best of a few cuts by squared error; the gradient passes straight through"""
    f = w.reshape(len(w), -1) if w.dim() > 1 and (w[0].numel() >= 32 or w.dim() == 3) else w.reshape(1, -1); Q = 2 ** (bits - 1) - 1
    with torch.no_grad():
        k = torch.tensor(cuts(bits), device=w.device)[:, None, None]; s = f.abs().amax(1, keepdim=True).clamp_min(1e-8)[None] * k / Q; r = (f[None] / s).round().clamp(-Q, Q) * s; i = (r - f).square().sum(2, keepdim=True).argmin(0, keepdim=True); q = r.gather(0, i.expand(1, *f.shape))[0]
    return (f + (q - f).detach()).reshape(w.shape)


class Small:
    """a layer that can speak with rounded numbers"""
    on = False
    def num(s): return (s.weight, s.bias) if not s.on else (rounded(s.weight, BITS[s.kind]), None if s.bias is None else rounded(s.bias, 8))
class Lin(Small, nn.Linear):
    def __init__(s, a, b, kind, bias=True, zero=False): super().__init__(a, b, bias=bias); s.kind = kind; zero and nn.init.zeros_(s.weight)
    def forward(s, x): return F.linear(x, *s.num())
class DW(Small, nn.Conv1d):
    def __init__(s, d, k, kind): super().__init__(d, d, k, groups=d); s.kind = kind
    def forward(s, x, m, dil=1): w, b = s.num(); return F.conv1d((x * m).transpose(1, 2), w, b, padding=(w.shape[-1] - 1) // 2 * dil, dilation=dil, groups=len(w)).transpose(1, 2)          # [B, T, d]
class Emb(Small, nn.Embedding):
    kind = "emb"; bias = None
    def forward(s, i): return F.embedding(i, s.num()[0])
class Tab(Small, nn.Module):
    """[passes, 2 d]: scale and shift of each pass"""
    kind = "dials"; bias = None
    def __init__(s, n, d): super().__init__(); s.weight = nn.Parameter(torch.zeros(n, 2 * d))
    def forward(s): return s.num()[0]


def norm(x): return F.layer_norm(x.float(), x.shape[-1:]).to(x.dtype)


class Loop(nn.Module):
    """one block, used len(dil) times. att: attention + spread convolution (text side), else ConvNeXt (sound side)"""
    def __init__(s, n, ctl, dil, kind, att):
        super().__init__(); d = n["d"]; s.__dict__["ctl"] = ctl; s.dil, s.att, s.heads = dil, att, n["heads"]; s.table = Tab(len(dil), d); s.film = Lin(12, 2 * d, "dials", False, True); s.dw = DW(d, 7, kind); s.ff1, s.ff2 = Lin(d, n["ff"], kind), Lin(n["ff"], d, kind)
        if att: s.qkv, s.out = Lin(d, 3 * d, kind), Lin(d, d, kind)
        with torch.no_grad(): s.ff2.weight.mul_(.3); att and s.out.weight.mul_(.3)
    def forward(s, x, mask=None):
        B, L, d = x.shape; m = torch.ones(B, L, 1, device=x.device, dtype=x.dtype) if mask is None else mask[..., None].to(x.dtype); P = s.table(); f = s.film(s.ctl["v"]); rot = rotary_table(L, d // s.heads, x.device) if s.att else None
        for k, r in enumerate(s.dil):
            a, b = (P[k] + f)[:, None].chunk(2, -1); shape = lambda y: norm(y) * (1 + a) + b
            if s.att:
                q, key, v = s.qkv(shape(x)).view(B, L, 3, s.heads, d // s.heads).permute(2, 0, 3, 1, 4); y = F.scaled_dot_product_attention(rotate(q, rot), rotate(key, rot), v, attn_mask=(m[:, None, None, :, 0] > 0)); x = (x + s.out(y.transpose(1, 2).reshape(B, L, d))) * m
                y = s.dw(shape(x), m, r)
            else: y = shape(s.dw(x, m, r))
            x = (x + s.ff2(F.gelu(s.ff1(y)))) * m
        return norm(x) * m


class Length(nn.Module):
    def __init__(s, n, ctl): super().__init__(); d = n["d"]; s.__dict__["ctl"] = ctl; s.dw1, s.dw2, s.pw1, s.pw2, s.out, s.dial = DW(d, 3, "dur"), DW(d, 3, "dur"), Lin(d, d, "dur"), Lin(d, d, "dur"), Lin(d, 2, "dur"), Lin(12, 2, "dials", False, True)
    def forward(s, x, mask=None):
        m = torch.ones_like(x[..., :1]) if mask is None else mask[..., None].to(x.dtype); x = norm(F.gelu(s.pw1(s.dw1(x, m)))); x = norm(F.gelu(s.pw2(s.dw2(x, m)))); return (s.out(x) + s.dial(s.ctl["v"])[:, None]) * m


class Head(nn.Module):
    """train_clean.NoisyHead (after HNVocosHead, Apache-2.0) in factored form"""
    voiced_cut = 0.0
    def __init__(s, c, n, ctl):
        super().__init__(); d = n["d"]; s.fft, s.hop, s.sample_rate, s.harmonic_limit = c.vocos_fft, c.hop, c.sample_rate, c.harmonic_limit; s.bins = b = s.fft // 2 + 1
        s.harm_u, s.harm_v = Lin(2 * b, n["rh"], "sound", False), Lin(n["rh"], d, "sound"); s.body = Loop(n, ctl, n["voc"], "sound", False); s.head_u, s.head_v, s.noise_head = Lin(d, n["rk"], "sound", False), Lin(n["rk"], 4 * b, "sound"), Lin(d, n["bands"], "sound", zero=True)
        with torch.no_grad(): s.head_v.bias.zero_(); s.head_v.bias[:b] = -1.5; s.head_v.bias[2 * b:3 * b] = -4.0; s.noise_head.bias.fill_(-5.0)
        k = torch.ones(1, b, 1); k[:, [0, 1, -1]] = 0; [s.register_buffer(a, v, persistent=False) for a, v in dict(window=torch.hann_window(s.fft), spec_mask=k, n2bin=hn.to_bins(n["bands"])).items()]
    _upsample_gate = TC.Head._upsample_gate; stft = TC.NoisyHead.stft
    def forward(s, hidden, lengths, mask=None, f0=None, voicing_prob=None, phase=None, noise=None):
        n = hidden.shape[1]; samples = n * s.hop; dev = hidden.device; audible = torch.arange(samples, device=dev)[None] < (lengths * s.hop)[:, None]; last = (lengths - 1).clamp_min(0)[:, None]; g = voicing_prob.float()
        p = TC.pulse_train(f0.float().gather(1, torch.minimum(torch.arange(n, device=dev)[None], last)), s.sample_rate, s.hop, s.harmonic_limit, phase) * s._upsample_gate(g)
        h = s.stft(p * audible, n); z = s.stft(torch.randn(len(hidden), samples, device=dev) if noise is None else noise, n) / s.window.square().sum().sqrt(); m = 1.0 if mask is None else mask[..., None]
        x = s.body((hidden + s.harm_v(s.harm_u((torch.cat((h.real, h.imag), 1) * .05).transpose(1, 2).to(hidden.dtype)))) * m, mask); a, b, r, q = (v.transpose(1, 2) for v in s.head_v(s.head_u(x)).float().split(s.bins, -1)); mag = lambda v: torch.exp(v.clamp(-12.0, 4.0))
        w = mag((s.noise_head(x).float() @ s.n2bin).transpose(1, 2)); w = w * 10 ** (-s.voiced_cut / 20 * g[:, None, :n]) if s.voiced_cut else w
        return torch.istft(F.pad((h * torch.polar(mag(a), b) + torch.polar(mag(r), q) + z * w) * s.spec_mask, (0, 1), mode="replicate"), s.fft, s.hop, window=s.window, center=True, length=samples) * audible


class Anu(nn.Module):
    """same calls as student (i) (train_ctrl.Voice), so that speak.py and the pages work with it"""
    def __init__(s, c, n):
        super().__init__(); s.config, s.net = c, n; d = n["d"]; s.__dict__["ctl"] = ctl = {}; s.phone, s.tone, s.place = Emb(c.vocab_size, n["e"]), Emb(c.n_tones, n["e"]), Emb(c.n_syl_pos, n["e"]); s.proj = Lin(n["e"], d, "emb")
        s.voice_enc, s.voice_pros = Lin(12, d, "dials", False, True), Lin(12, d, "dials", False, True); s.encoder = Loop(n, ctl, (1,) * n["enc"], "text", True); s.duration = Length(n, ctl); s.pos = Lin(6, d, "dials", False)
        s.prosody_stack = Loop(n, ctl, (1,) * n["pros"], "text", True); s.prosody_head, s.prosody_dial = Lin(d, 3, "dur"), Lin(12, 3, "dials", False, True); s.prosody_projection = Lin(3, d, "dur"); s.acoustic_stack = Loop(n, ctl, n["ac"], "sound", False); s.vocoder = Head(c, n, ctl)
    def round(s, on=True): [setattr(m, "on", on) for m in s.modules() if isinstance(m, Small)]; return s
    def encode(s, p, t, q, n, v=None):
        m = length_mask(n, p.shape[1]); s.ctl["v"] = torch.zeros(len(p), 12, device=p.device) if v is None else v; s.ctl["tq"] = t, q; x = (s.proj(s.phone(p) + s.tone(t) + s.place(q)) + s.voice_enc(s.ctl["v"])[:, None]) * m[..., None]; return s.encoder(x, m), m
    def expand(s, h, d, m, v=None): t, q = s.ctl["tq"]; x, fm = N.Nano.frames(s, h, q, t, d); return (x + s.voice_pros(s.ctl["v"])[:, None]) * fm[..., None], fm, d.sum(1)
    def predict_prosody(s, x, fm): h = s.prosody_stack(x, fm); return h, (s.prosody_head(h) + s.prosody_dial(s.ctl["v"])[:, None]) * fm[..., None]
for _n in ("frequency", "decode", "predict_durations", "synthesize"): setattr(Anu, _n, getattr(C.Old, _n))
Anu.hard_prosody = staticmethod(C.Old.hard_prosody)


def packed(m):
    """bytes of the numbers as BITS says: matrices, 2 bytes per scale, offsets at 8 bit"""
    tot = 16
    for k in m.modules():
        if not isinstance(k, Small): continue
        w = k.weight; rows = len(w) if w[0].numel() >= 32 or w.dim() == 3 else 1; tot += math.ceil(w.numel() * BITS[k.kind] / 8) + 2 * rows + (0 if k.bias is None else k.bias.numel() + 2)
    return tot


@torch.no_grad()
def harden(m):
    """write the rounded numbers into the weights and switch the rounding off"""
    for k in m.modules():
        if isinstance(k, Small): w, b = (k.on and k.num()) or (k.weight, k.bias); k.weight.copy_(w); b is None or k.bias.copy_(b); k.on = False
    return m
