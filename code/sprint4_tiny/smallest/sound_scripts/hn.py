"""Harmonics plus noise from few numbers per frame. No learned number in here, so it costs no bytes in a voice file (only code).
Own code. The scheme is published: harmonics at multiples of the pitch + filtered noise (DDSP, arXiv 2001.04643; HiFTNet, 2309.09493); 40 harmonic and 24 noise bands per 256-sample frame at
24 kHz as in the tiny voices of sanoTTS (github Ampixa/sanoTTS, pypkg/sanotts/nano_tiny.py, read at 9d25bf9; GPL, nothing copied). Harmonic phases: minimum phase of the envelope, nothing stored."""
import math, torch
SR, HOP, FFT, HB, NB, K = 24000, 256, 1024, 40, 24, 128
MMAX = 2595 * math.log10(1 + SR / 2 / 700)


def place(f, bands):
    """linear interpolation between bands spaced evenly in mel -> index, weight"""
    p = (2595 * torch.log10(1 + f.clamp_min(0) / 700) / MMAX * (bands - 1)).clamp(0, bands - 1); i = p.floor().long().clamp(max=bands - 2); return i, p - i


def to_bins(bands, bins=FFT // 2 + 1):
    i, a = place(torch.arange(bins) * SR / 2 / (bins - 1), bands); M = torch.zeros(bands, bins); r = torch.arange(bins); M[i, r] = 1 - a; M[i + 1, r] += a; return M


H2BIN, N2BIN = to_bins(HB), to_bins(NB)
_w = torch.zeros(FFT); _w[0] = _w[FFT // 2] = 1; _w[1:FFT // 2] = 2
MINPH = torch.fft.rfft(torch.fft.irfft(H2BIN, n=FFT, dim=-1) * _w, n=FFT, dim=-1).imag          # phase is linear in the band levels
WIN = torch.hann_window(FFT); ORD = torch.arange(1, K + 1).float()


def dct(n, k):
    """k smoothest cosine shapes over n bands, orthonormal: a FIXED table, made by a formula"""
    c = torch.cos(math.pi / n * (torch.arange(n) + .5)[None] * torch.arange(k)[:, None]) * math.sqrt(2 / n); c[0] /= math.sqrt(2); return c


def synth(f0, v, H, N, seed=0):
    """f0 Hz, v 0..1, H [T,40], N [T,24] natural-log levels -> T*256 samples"""
    T = len(f0); up = lambda x: (lambda y, r: (y[:-1, None] * (1 - r) + y[1:, None] * r).reshape(T * HOP, *x.shape[1:]))(torch.cat((x, x[-1:])), (torch.arange(HOP) / HOP).reshape(1, HOP, *[1] * (x.dim() - 1)))
    kf = f0[:, None] * ORD; i, a = place(kf, HB); amp = (H.gather(1, i) * (1 - a) + H.gather(1, i + 1) * a).clamp(max=4).exp() * ((.95 * SR / 2 - kf) / (.05 * SR / 2)).clamp(0, 1) * v[:, None]
    b = (kf * FFT / SR).clamp(0, FFT // 2 - 1e-3); j = b.floor().long(); P = H @ MINPH; ph = P.gather(1, j) * (1 - b + j) + P.gather(1, (j + 1).clamp(max=FFT // 2)) * (b - j)
    phi = 2 * math.pi * torch.cumsum(up(torch.log(f0)).double().exp() / SR, 0).remainder(1.0).float()
    re, im = up(amp * torch.cos(ph)), up(amp * torch.sin(ph)); arg = phi[:, None] * ORD; harm = (re * torch.sin(arg) + im * torch.cos(arg)).sum(1)
    g = torch.Generator().manual_seed(seed); w = torch.randn(FFT // 2 + 1, T + 1, 2, generator=g); e = (N @ N2BIN).clamp(max=4).exp().T; e = torch.cat((e, e[:, -1:]), 1)
    return harm + torch.istft(torch.complex(w[..., 0] * e, w[..., 1] * e), FFT, HOP, window=WIN, length=T * HOP)


def first_guess(x, f0, v):
    """levels read off the spectrum: at the harmonics, and between them"""
    X = torch.stft(x, FFT, HOP, window=WIN, return_complex=True, pad_mode="constant").abs()[:, :len(f0)].T.clamp_min(1e-5); cen = 700 * (10 ** (torch.linspace(0, MMAX, HB) / 2595) - 1); cn = 700 * (10 ** (torch.linspace(0, MMAX, NB) / 2595) - 1)
    def smooth(c, wide): d = (torch.arange(FFT // 2 + 1) * SR / FFT)[None] - c[:, None]; w = torch.exp(-.5 * (d / wide(c)[:, None]) ** 2); return w / w.sum(1, keepdim=True)
    H = (X.log() @ smooth(cen, lambda c: 60 + .08 * c).T) + math.log(2 / WIN.sum()) + .7; N = (X.log() @ smooth(cn, lambda c: 80 + .1 * c).T) - math.log(math.sqrt(2 * float((WIN ** 2).sum()))) + .3 - 1.5 * v[:, None]
    return H, N
