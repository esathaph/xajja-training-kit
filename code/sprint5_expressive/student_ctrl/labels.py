"""What the new inputs mean, how they are measured on a clip, and how they are chosen when the voice speaks.
A clip's control = 12 numbers: strength of happy, sad, excited, cold, bark (at most one is not 0) | assistant 0/1 | shout 0/1 | whisper 0/1 | soft 0/1 | pitch level | pitch range | tilt (brightness, ../tilt_label.py; + = brighter).   All 0 = neutral storyteller at his usual level and range.
way of speaking (../loud/02_SWITCH.md): normal, shout, whisper (without voice), soft (the soft whisper, WITH some voice and pitch: treated like shout).  It is NOT a mood: a clip of another way has all four mood numbers 0, and a whisper also has level and range 0 (it has no pitch).
level, range = how far this clip lies from what is usual for ITS mood, strength and mode and for ITS word tones, in units of one spread over the whole corpus; so the mood input carries the usual level of the mood
and 0, 0 is always a good default. Thai: a sentence of low tones has a low mean pitch without being spoken low; that part is taken out first."""
import math, os, sys
import numpy as np, torch
from scipy.signal import stft
import common  # noqa: F401   (stage1/train; puts the front end on the path)
_S5 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); _S5 in sys.path or sys.path.append(_S5)
import tilt_label
from thai_frontend import SYMBOLS
MOODS, MODES, WAYS = ("neutral", "happy", "sad", "excited", "cold", "bark"), ("storyteller", "assistant"), ("normal", "shout", "whisper", "soft"); BARK, MODE, SHOUT, WHISPER, SOFT, LEVEL, RANGE, TILT = 4, 5, 6, 7, 8, 9, 10, 11; N = 12          # tilt is the newest and last
FLAT = -.5          # log(Hz/200) written into every frame of a whisper (121 Hz): a constant, so that no pitch the tracker found in breath is taught; it is the zero of student M's normalised pitch
ST = 12 / math.log(2); ENOUGH = 30          # voiced frames (0.32 s) below which a clip has no level and range of its own (whispers): 0, 0
BURST = [SYMBOLS.index(s) for s in ("p", "pʰ", "t", "tʰ", "k", "kʰ", "tɕ", "tɕʰ", "f", "s")]          # voiceless; h and ʔ are left out: Thai h between vowels is voiced (90 % of its frames, as loud as a vowel)


def repair_voicing(x, quiet=-25.0):
    """In voiceless consonants a frame stays "voiced" only where the voice is the main thing in it: 80-500 Hz within 25 dB of the clip's loud vowels AND not below 4-11 kHz. Other phones are not touched and
    no frame ever becomes voiced. The gate drives the pulses and, at release, the 12 dB cut of the noise part: that cut must not fall on s and ch.  -> new prosody, frames changed"""
    n = x["frames"]; w = np.pad(x["wave_int16"].astype(np.float32) / 32767, (0, 512))[128:]; f, _, Z = stft(w, common.SR, nperseg=512, noverlap=256, boundary="zeros"); P = np.abs(Z[:, :n]) ** 2 + 1e-12          # windows centred on the middle of each frame
    band = lambda a, b: 10 * np.log10(P[(f >= a) & (f < b)].sum(0)); low = band(80, 500); voice = torch.from_numpy((low > np.percentile(low, 95) + quiet) & (band(4000, 11000) <= band(80, 1000)))
    burst = torch.isin(torch.repeat_interleave(x["phoneme_ids"].long(), x["durations"].long()), torch.tensor(BURST)); p = x["prosody"].clone(); off = burst & ~voice & (p[:, 1] > .5); p[off, 1] = 0.0; return p, int(off.sum())


def way_of(r):
    """from the columns `drive` and `made` of the corpus filter (../corpus/ways.py, qc_corpus.py; kept.jsonl carries both); the same rule as ../corpus/step4.set_of.  made `raised` (asked to shout, did not) stays normal; `part` / `voiced` is the soft whisper if the drive is the style line (whisper, whisper_soft), else it stays normal"""
    if r.get("drive") == "shout" and r.get("made") == "shout": return "shout"
    if r.get("made") == "voiceless": return "whisper"
    return "soft" if r.get("drive") in ("whisper", "whisper_soft") and r.get("made") in ("part", "voiced") else "normal"
def full(control):
    """a control of older prepared data -> 12 numbers: 11 had no tilt (0 = usual); 4 moods happy sad excited hushed, then mode: 7 numbers without a way of speaking, 9 without soft, 10.  A hushed strength has no place now and is refused"""
    c = list(control)
    if len(c) == N: return c
    if len(c) == N - 1: return c + [0.0]
    assert len(c) in (7, 9, 10) and not c[3], f"a control of the old layout with a hushed strength, or of no layout: {c}"
    return c[:3] + [0.0, 0.0, c[4]] + (c[5:-2] + [0.0] * 3)[:3] + c[-2:] + [0.0]
def way_in(control): c = full(control); return next((w for w, i in zip(WAYS[1:], (SHOUT, WHISPER, SOFT)) if c[i]), "normal")
def flat(prosody):
    """labels of a voiceless clip: no frame voiced, one constant pitch; energy untouched"""
    p = prosody.clone(); p[:, 0] = FLAT; p[:, 1] = 0.0; return p
def group(mood, mode, way="normal"): return f"{mood if way == 'normal' else way}/{mode}"          # which "usual level" a clip is counted from


def balance(items, most=3):
    """rare WAYS come up to `most` times per round, by the square-root rule of student M: round(sqrt(hours of the biggest mood or way / hours of this way)).  Moods are not balanced here (as before); without a shout or whisper clip the list is returned as it is"""
    W = [way_in(x["control"]) if "control" in x else "normal" for x in items]
    if all(w == "normal" for w in W): return items
    G = [w if w != "normal" else tuple(bool(v) for v in full(x["control"])[:MODE]) for x, w in zip(items, W)]; h = {}
    for x, g in zip(items, G): h[g] = h.get(g, 0) + x["frames"]
    top = max(h.values()); return [x for x, w, g in zip(items, W, G) for _ in range(1 if w == "normal" else int(np.clip(round((top / h[g]) ** .5), 1, most)))]


def measure(x):
    """-> mean pitch in semitones, log of its spread, both over voiced frames, and what the text alone does to them: share of each tone in these frames, 1 / syllables.  None = too little voice"""
    p = x["prosody"]; v = p[:, 1] > .5; t = torch.repeat_interleave(x["tone_ids"].long(), x["durations"].long())[v]; v = p[v, 0].double().numpy() * ST
    if len(v) < ENOUGH: return None
    v = v[np.abs(v - np.median(v)) < 12]; share = [float((t == k).float().mean()) for k in range(2, 6)]; return [v.mean(), math.log(max(v.std(), .1))], share + [1 / max(1, int((x["syl_pos"] == 1).sum()))]


def fit(M, groups, strengths=None, ways=None):
    """M = measure() of every clip, groups = its (mood, mode), strengths = its strength.  -> table: what is usual (one line per group, one slope per mood for the strength, one common effect of the tones), the unit
    of both numbers, and the spread inside each mood. Without the slope a strong clip would tell its height by `level` alone and the strength input would learn nothing about pitch.
    All of this is made of the normal clips only, so shouts in the data change no number of a normal clip; each other way gets its own usual level and spread."""
    ways = ways or ["normal"] * len(M); ok = [i for i, m in enumerate(M) if m and ways[i] == "normal"]; G = sorted({groups[i] for i in ok}); Y = np.array([M[i][0] for i in ok]); X = np.array([M[i][1] for i in ok]); g = np.array([G.index(groups[i]) for i in ok]); D = np.eye(len(G))[g]; mood = np.array([MOODS.index(G[j][0]) for j in g])
    E = np.eye(len(MOODS))[mood][:, 1:] * (np.array([strengths[i] if strengths else 1. for i in ok]) - 1)[:, None]; A = np.c_[D, E, X]
    B = np.linalg.lstsq(A, Y, rcond=None)[0]; r = Y - A @ B; unit = r.std(0); z = r / unit; n = len(G)
    spread = {m: np.cov(z[k].T) if (k := mood == i).sum() > 9 else np.eye(2) for i, m in enumerate(MOODS)}
    T = dict(unit=dict(level_st=float(unit[0]), range_log=float(unit[1])), usual={"/".join(G[j]): B[j].tolist() for j in range(n)}, stronger=dict(zip(MOODS, [[0., 0.]] + B[n:n + len(MOODS) - 1].tolist())), tones=B[n + len(MOODS) - 1:].tolist(), spread={m: c.tolist() for m, c in spread.items()}, clips={"/".join(G[j]): int((g == j).sum()) for j in range(n)})
    for way in sorted({ways[i] for i, m in enumerate(M) if m} - {"normal"}):
        k = [i for i, m in enumerate(M) if m and ways[i] == way]; R = np.array([M[i][0] for i in k]) - np.array([M[i][1] for i in k]) @ np.array(T["tones"]); mode = np.array([groups[i][1] for i in k]); Z = R.copy()
        for q in sorted(set(mode)): j = mode == q; T["usual"][f"{way}/{q}"] = R[j].mean(0).tolist(); T["clips"][f"{way}/{q}"] = int(j.sum()); Z[j] = (R[j] - R[j].mean(0)) / unit
        T["spread"][way] = (np.cov(Z.T) if len(k) > 9 else np.eye(2)).tolist()
    return T


def vector(mood="neutral", mode="storyteller", strength=1.0, level=0.0, range_=0.0, way="normal", tilt=0.0):
    v = [0.0] * N; MOODS.index(mood)
    if way != "normal": v[SHOUT + WAYS.index(way) - 1] = 1.0          # the mood is off: no clip teaches a mood together with another way
    elif mood != "neutral": v[MOODS.index(mood) - 1] = float(strength)
    v[MODE] = float(MODES.index(mode))
    if way != "whisper": v[LEVEL], v[RANGE], v[TILT] = float(level), float(range_), float(tilt)
    return v


def of_clip(m, mood, mode, strength, T, way="normal", r1=None):
    """control of a training clip.  r1: tilt_label.r1 of the clip; without a tilt table in T the tilt stays 0"""
    t = tilt_label.number(T["tilt"], r1, group(mood, mode, way)) if "tilt" in T and way != "whisper" else 0.0
    if m is None: return vector(mood, mode, strength, way=way, tilt=t)
    z = (np.array(m[0]) - T["usual"][group(mood, mode, way)] - (strength - 1 if way == "normal" else 0) * np.array(T["stronger"][mood]) - np.array(m[1]) @ np.array(T["tones"])) / (T["unit"]["level_st"], T["unit"]["range_log"]); return vector(mood, mode, strength, *np.clip(z, -3, 3), way=way, tilt=t)


def choose(T, mood="neutral", mode="storyteller", strength=1.0, level_st=0.0, range_x=1.0, variety=0.0, rng=None, way="normal", tilt=0.0):
    """control for one sentence to be spoken: the table's usual place, moved by the user (semitones; times wider), plus a draw with `variety` times the spread the teacher shows in that mood, cut at 2 spreads.  tilt: in the teacher's spreads from the usual brightness, + = brighter"""
    z = np.array([level_st / T["unit"]["level_st"], math.log(range_x) / T["unit"]["range_log"]])
    if variety: z = z + variety * np.linalg.cholesky(np.array(T["spread"][mood] if way == "normal" else T["spread"].get(way, np.eye(2))) + 1e-9 * np.eye(2)) @ np.clip((rng or np.random.default_rng()).standard_normal(2), -2, 2)
    return vector(mood, mode, strength, *np.clip(z, -3, 3), way=way, tilt=float(np.clip(tilt, -tilt_label.CUT, tilt_label.CUT)))
