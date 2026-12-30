"""CTC forced alignment for Thai. Adapted from tiny-voca-vi src/tiny_voca_vi/align.py @ 5a9bbbc (Apache-2.0), itself from n4ze3m/tiny-voca.

Same recogniser, 20 ms frames, onset offset, silence rule and "every phone has at least one frame". Changes:
  1. a pause between two neighbouring phones (inside a word: Thai has no <sp> between syllables) is reported in `inner_pauses` (upstream skips it);
  2. emission="soft": a phone is matched by all labels this recogniser writes for it in Thai, weighted by the confusion table measured in
     stage0/pronounce (upstream: one hand-chosen label per phone). emission="map" is the upstream way, bit for bit (tests/test_align.py);
  3. evidence per phone in `info`, so bad clips can be found."""
import json, math
import numpy as np, torch
from dataclasses import dataclass
from scipy.signal import resample_poly
from torchaudio.functional import forced_align
from common import ALIGNER, FRAME, HOP, HERE, SR, Drop
from thai_frontend import ALIGNER_MAP, PHONE_SET, PUNCTUATION
RATE, STRIDE, CENTER = 16000, 320, 200
PAUSING = (",", ".", "?", "!", ";", ":", "—")


@dataclass(frozen=True)
class AlignConfig:
    onset_offset_sec: float = -0.019      # upstream value, calibrated there on English
    min_pause_frames: int = 7             # 75 ms
    bad_sp_pause_frames: int = 14         # 150 ms on <sp>, or inside a word
    silence_below_peak_db: float = 45.0
    silence_above_floor_db: float = 8.0
    silence_ceiling_below_peak_db: float = 30.0
    energy_window: int = 512
    emission: str = "map"


def energy_db(wave, hop=HOP, window=512):
    n = len(wave) // hop; p = np.pad(np.asarray(wave, np.float64), (window // 2, window // 2)); sq = np.concatenate(([0.0], np.cumsum(p ** 2))); s = np.arange(n) * hop
    return 10.0 * np.log10(np.maximum((sq[s + window] - sq[s]) / window, 1e-12))


def silence_mask(db, cfg):
    loud, floor = np.percentile(db, 95), np.percentile(db, 2)
    return db < min(loud - cfg.silence_ceiling_below_peak_db, max(loud - cfg.silence_below_peak_db, floor + cfg.silence_above_floor_db))


class Aligner:
    def __init__(self, device="cpu", cfg=AlignConfig(), model=True, channel=None):
        self.device, self.cfg = device, cfg; self.vocab = json.load(open(ALIGNER + "/vocab.json", encoding="utf8")); self.blank = self.vocab["<pad>"]
        if model:
            from transformers import AutoFeatureExtractor, AutoModelForCTC
            self.fe = AutoFeatureExtractor.from_pretrained(ALIGNER); self.model = AutoModelForCTC.from_pretrained(ALIGNER).to(device).eval()
        if cfg.emission == "soft": self._soft(channel or json.load(open(HERE + "/../../stage0/pronounce/detector_pilot.json", encoding="utf8"))["channel"])

    def _soft(self, ch):
        sys_path = HERE + "/../../stage0/pronounce"; import sys; sys.path.insert(0, sys_path) if sys_path not in sys.path else None
        from detector import group
        gi = {g: i for i, g in enumerate(ch["groups"])}; inv = sorted(self.vocab, key=self.vocab.get); lab = np.array([gi.get(group(l), -1) for l in inv]); self.soft = {}
        for key, p in ch["p"].items():
            if key == "*": continue
            p = np.array(p[:-1]); p = np.where(p >= .03, p, 0); w = np.where(lab >= 0, p[lab], 0) / max(p.max(), 1e-9); self.soft[key] = w.astype(np.float32)

    @torch.inference_mode()
    def log_probs(self, wave):
        x = resample_poly(self.pad(wave), 2, 3).astype(np.float32); x = self.fe(x, sampling_rate=RATE, return_tensors="pt").input_values.to(self.device)
        return torch.log_softmax(self.model(x).logits.float(), -1).cpu()

    @staticmethod
    def pad(wave): return np.pad(wave, (0, math.ceil(len(wave) / HOP) * HOP - len(wave))).astype(np.float32)

    def labels(self, utt, lp):
        """-> (log_probs, label sequence, labels per phone)"""
        phones = [(i, s) for i, s in enumerate(utt.symbols) if s in PHONE_SET]
        if not phones: raise ValueError("no phonemes in utterance")
        if self.cfg.emission == "map":
            L = [[self.vocab[l] for l in ALIGNER_MAP[s]] for _, s in phones]; return lp, [x for l in L for x in l], [len(l) for l in L]
        P = lp[0].exp(); cols, seq = {}, []
        for i, s in phones:
            pos = utt.syl_pos[i]; onset2 = pos == 0 and i and utt.symbols[i - 1] in PHONE_SET and utt.syl_pos[i - 1] == 0; back = s.replace("ː", "") + "/" + ("g" if onset2 else "ovc"[pos])
            coda = utt.symbols[i + 1] if pos == 1 and i + 1 < len(utt.symbols) and utt.syl_pos[i + 1] == 2 else ""; key = back + "+" + coda if back + "+" + coda in self.soft else back
            if key not in self.soft: key = next((back[:-1] + k for k in "ocgv" if back[:-1] + k in self.soft), None)
            if key is None: raise ValueError(f"no channel entry for {back}")
            seq.append(cols.setdefault(key, len(cols) + 1))
        Q = torch.stack([P[:, self.blank]] + [P @ torch.from_numpy(self.soft[k]) for k in cols], 1).clamp_min(1e-10); return Q.log()[None], seq, [1] * len(seq)

    def spans(self, lp, seq, counts):
        """first and last emission frame per phone, and the mean log score of its frames"""
        if lp.shape[1] < len(seq) + sum(a == b for a, b in zip(seq, seq[1:])): raise Drop("audio too short for CTC phoneme sequence")
        blank = self.blank if self.cfg.emission == "map" else 0
        path, score = forced_align(lp, torch.tensor([seq]), blank=blank); raw, prev = [], blank; score = score[0].tolist()
        for t, l in enumerate(path[0].tolist()):
            if l != blank and l != prev: raw.append([t, t, [score[t]]])
            elif l != blank: raw[-1][1] = t; raw[-1][2].append(score[t])
            prev = l
        if len(raw) != len(seq): raise Drop(f"CTC visited {len(raw)}/{len(seq)} labels")
        out, c = [], 0
        for n in counts: r = raw[c:c + n]; out.append((r[0][0], r[-1][1], float(np.mean([x for y in r for x in y[2]])))); c += n
        return out, float(np.mean(score))

    def align(self, wave, utt, lp=None):
        """-> (frames per token, summing to the clip length, info). Raises Drop (a ValueError) when the clip cannot be aligned."""
        cfg = self.cfg; wave = self.pad(wave); frames = len(wave) // HOP; lp = self.log_probs(wave) if lp is None else lp
        idx = [i for i, s in enumerate(utt.symbols) if s in PHONE_SET]; spans, mean = self.spans(*self.labels(utt, lp)); silent = silence_mask(energy_db(wave, HOP, cfg.energy_window), cfg); n = len(idx)
        em = np.array([a for a, _, _ in spans], np.float64) * STRIDE / RATE; sec = np.arange(frames) * HOP / SR
        keep = np.clip(np.round((em + CENTER / RATE) * SR / HOP).astype(np.int64), 0, frames - 1)
        for k in range(1, n): keep[k] = max(keep[k], keep[k - 1] + 1)
        if keep[-1] > frames - 1: raise Drop("frames too short for phoneme count")
        starts = np.minimum(np.searchsorted(sec, em + cfg.onset_offset_sec, side="left"), keep); starts[0] = 0
        for k in range(1, n): starts[k] = max(starts[k], keep[k - 1] + 1)
        owner = np.empty(frames, np.int64); b = np.append(starts, frames)
        for k in range(n): owner[b[k]:b[k + 1]] = idx[k]
        q = np.flatnonzero(silent[:keep[0]])
        if q.size: owner[:q[-1] + 1] = 0
        q = np.flatnonzero(silent[keep[-1] + 1:]) + keep[-1] + 1
        if q.size: owner[q[0]:] = len(utt.symbols) - 1
        bad, inner = [], []
        for k in range(n - 1):
            l, r = idx[k], idx[k + 1]; q = np.flatnonzero(silent[keep[k] + 1:keep[k + 1]]) + keep[k] + 1
            if q.size < cfg.min_pause_frames: continue
            s, e = int(q[0]), int(q[-1]) + 1
            if r == l + 1:                                        # inside a word: no token can carry it, the phones keep the frames
                if e - s >= cfg.bad_sp_pause_frames: inner.append((l, e - s))
                continue
            group = range(l + 1, r); c = next((g for T in (PAUSING, PUNCTUATION, ("<sp>",)) for g in group if utt.symbols[g] in T), group[0]); owner[s:e] = c
            if utt.symbols[c] == "<sp>" and e - s >= cfg.bad_sp_pause_frames: bad.append((c, e - s))
        d = np.bincount(owner, minlength=len(utt.symbols)).astype(np.int64); assert d.sum() == frames
        return d, dict(frames=frames, score=round(mean, 4), bad_sp_pauses=bad, inner_pauses=inner, phone_score=[round(s, 2) for _, _, s in spans], emission=[(a, z) for a, z, _ in spans])


def times(utt, d):
    """[(token index, symbol, start s, end s)] of the phones"""
    e = np.cumsum(d); return [(i, s, (e[i] - d[i]) * FRAME, e[i] * FRAME) for i, s in enumerate(utt.symbols) if s in PHONE_SET]
