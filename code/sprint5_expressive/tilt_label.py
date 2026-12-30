"""Brightness (spectral tilt) of a clip, ONE code for both students (../moods3/TILT.md).  r1 = first autocorrelation coefficient of the voiced speech frames (first-order all-pole tilt), measured on the clip as the student learns it (the treated teacher clip).
The control number is in spreads of the teacher, counted from the usual value of the clip's mood or way and mode: z = (usual - r1) / unit, cut at 3.  PLUS = brighter (more energy high up).  0 = usual, always a safe default.
A voiceless whisper has no number (0: the input is off), so has a clip with under 40 voiced frames."""
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

LEAST, CUT = 40, 3.0


def r1(wave, sr=24000):
    """-> r1 or None.  wave: int16 or float; level does not matter"""
    y = np.asarray(wave, np.float64); n, h = 640, 160
    if sr != 16000: y = resample_poly(y, 16000, sr)
    if len(y) < n + h * LEAST or not np.abs(y).max() > 0: return None
    y = sosfiltfilt(butter(4, 50, "high", fs=16000, output="sos"), y / np.abs(y).max()); k = (len(y) - n) // h; F = y[np.arange(n)[None] + h * np.arange(k)[:, None]]
    e = 10 * np.log10((F ** 2).mean(1) + 1e-12); on = e > np.percentile(e, 95) - 35; w = np.hanning(n); wr = np.fft.irfft(np.abs(np.fft.rfft(w, 2048)) ** 2); R = np.fft.irfft(np.abs(np.fft.rfft((F - F.mean(1, keepdims=True)) * w, 2048, axis=1)) ** 2, axis=1)
    on &= (R / (R[:, :1] + 1e-12) / (wr / wr[0] + 1e-3))[:, 46:267].max(1) > .6
    return float(R[on, 1].sum() / R[on, 0].sum()) if on.sum() >= LEAST else None


def fit(values, groups):
    """values: r1 or None per TRAINING clip (None for a voiceless one), groups: "mood-or-way/mode" -> table"""
    G = {}
    for v, g in zip(values, groups):
        if v is not None: G.setdefault(g, []).append(v)
    usual = {g: float(np.mean(v)) for g, v in G.items()}; d = [v - usual[g] for g, V in G.items() for v in V]
    unit = float(np.std(d)) if d else 0.0
    return dict(unit=unit if unit > 1e-6 else 1.0, usual=usual, clips={g: len(v) for g, v in G.items()})


def number(table, value, group):
    if value is None or group not in table["usual"]: return 0.0
    return float(np.clip((table["usual"][group] - value) / table["unit"], -CUT, CUT))
