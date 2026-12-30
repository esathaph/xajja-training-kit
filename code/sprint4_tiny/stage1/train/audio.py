"""Clip loading for alignment and training: mono 24 kHz, leading silence trimmed, long trailing silence cut, peak at most 0.95. Peak limiter for the player."""
import numpy as np, soundfile as sf
from math import gcd
from scipy.ndimage import maximum_filter1d
from scipy.signal import resample_poly
from common import SR, Drop
from align_th import AlignConfig, energy_db, silence_mask
LEAD, TAIL = 0.04, 0.15       # seconds of near-silence kept before and after speech


def load(path, trim=True):
    """-> wave, seconds cut at the start"""
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    if sr != SR: g = gcd(sr, SR); x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    cut = 0
    if trim:
        loud = np.flatnonzero(~silence_mask(energy_db(x), AlignConfig()))
        if not loud.size or np.abs(x).max() < 1e-3: raise Drop("silent clip")            # the mask is relative, so digital zero has to be caught by its level
        a = max(0, loud[0] * 256 - int(LEAD * SR)); b = min(len(x), (loud[-1] + 1) * 256 + int(TAIL * SR)); x = x[a:b]; cut = a / SR
    p = float(np.abs(x).max()); return (x * (.95 / p) if p > .95 else x), cut


def limit(x, ceiling=.95, ms=10.0):
    """Turn the volume down smoothly around the places that pass the ceiling and leave the rest of the sentence as it is -> wave, largest reduction in dB.
    The gain a sample needs is taken as the minimum over +-ms and then averaged over the same +-ms (Hann), so the result cannot pass the ceiling."""
    x = np.asarray(x, np.float32); n = int(SR * ms / 1000); peak = float(np.abs(x).max()) if len(x) else 0.0
    if peak <= ceiling: return x, 0.0
    need = np.minimum(1, ceiling / np.maximum(maximum_filter1d(np.abs(np.pad(x, 2 * n)).astype(np.float64), 2 * n + 1), 1e-9)); w = np.hanning(2 * n + 3)[1:-1]
    g = np.convolve(need, w / w.sum(), "valid")[n:n + len(x)]; return np.clip(x * g, -ceiling, ceiling).astype(np.float32), round(float(-20 * np.log10(g.min())), 2)
