"""Voice file for ../engine from a training checkpoint.
  python pack_voice.py CHECKPOINT.pt OUT.bin [--sound-bits 4] [--noise-db 12] [--preset room.txt] [--engine PROGRAM --ids IDS.txt | --gain-db X]
Text half (embeddings, encoder, durations, prosody) at 8 bits, sound half (acoustic layers, vocoder) at --sound-bits, small tensors as fp16 (below 16 numbers fp32): the numbers of
under1mb/size_scripts/bits_onnx.py, so m4.onnx speaks with the same weights. Then one adaptive range coder over everything.
The level of voicefx looks at a whole clip; a stream cannot. So the engine speaks the sentences of IDS.txt (one per line: phoneme tone place ...), and the
median gain that brings them to the level of the preset is written into the file. Presets with more than room, level and ceiling are refused."""
import argparse, math, os, struct, subprocess, sys, tempfile
import numpy as np, torch
SR, HEAD, FLAT = 24000, 160, 4
TEXT = ("encoder", "prosody", "duration", "emb", "frame_position")
TAPS = [(7.1, .85), (11.3, -.7), (15.7, .6), (20.9, -.5), (26.3, .42), (33.1, -.33), (40.7, .27)]  # voicefx/src/lib.rs, room()


def rounded(w, bits):
    """-> whole numbers, fp16 scales, axis: one scale per slice of the axis with the smallest error"""
    Q = 2 ** (bits - 1) - 1; best = None
    for ax in range(w.ndim):
        s = (np.abs(w).max(tuple(i for i in range(w.ndim) if i != ax), keepdims=True) / Q).astype(np.float16); s[s == 0] = 1
        if s.size * 4 >= w.size: continue
        q = np.clip(np.rint(w / s.astype(np.float32)), -Q, Q); e = ((q * s - w) ** 2).sum()
        if best is None or e < best[0]: best = e, q.astype(int), s, ax
    return best[1:]


class Writer:
    """the other side of engine/src/pack.rs"""
    def __init__(self): self.low, self.range, self.out, self.plain, self.small = 0, 2**32 - 1, bytearray(), {}, {}

    def tree(self, models, table, bits, x):
        i = 1
        for b in range(bits - 1, -1, -1):
            m = models.setdefault((table, i), [32768, 32768, 0]); bit = x >> b & 1; n = (m[2] + 1).bit_length(); f, g = min(n, 5), min(n, 8); bound = (self.range >> 12) * min(max((m[0] + m[1]) >> 5, 1), 4095)
            if bit: self.range = bound; m[0] += (65535 - m[0]) >> f; m[1] += (65535 - m[1]) >> g
            else: self.low += bound; self.range -= bound; m[0] += -m[0] >> f; m[1] += -m[1] >> g
            m[2] += m[2] < 254; i = 2 * i + bit
            while self.range < 1 << 24: self.range <<= 8; self.byte()

    def eight(self, table, flat, x):
        self.tree(self.plain, table, 8 - flat, x >> flat); self.range >>= flat; self.low += (x & (1 << flat) - 1) * self.range
        while self.range < 1 << 24: self.range <<= 8; self.byte()

    def byte(self):
        if self.low >> 32:                                   # carry
            k = len(self.out) - 1
            while self.out[k] == 255: self.out[k] = 0; k -= 1
            self.out[k] += 1; self.low &= 2**32 - 1
        self.out.append(self.low >> 24); self.low = (self.low & 0xFFFFFF) << 8

    def halves(self, a):
        for x in np.ascontiguousarray(a, np.float16).ravel().view(np.uint16).tolist(): self.eight(1, 0, x >> 8); self.eight(2, 8, x & 255)

    def tensor(self, w, bits):
        if w.size < 16: self.eight(2, 8, 1); [self.eight(2, 8, x) for x in w.astype(">f4").tobytes()]; return      # the offset of the pitch is here: fp16 would shift the phase of long sentences
        if bits == 0 or w.ndim < 2 or w.size < 1000: self.eight(2, 8, 0); self.halves(w); return
        q, s, ax = rounded(w, bits); self.whole(q, s, ax, bits)

    def whole(self, q, s, ax, bits):
        """whole numbers q with one scale for each slice of the axis"""
        self.eight(2, 8, bits + 16 * ax); self.halves(s); mid = 2 ** (bits - 1) - 1
        q = np.moveaxis(q, ax, 0).reshape(q.shape[ax], -1); col = [512] * q.shape[1]
        for line in (q + mid).tolist():
            row = 512
            for c, x in enumerate(line):
                if bits == 8: self.eight(0, FLAT, x); continue
                self.tree(self.small, 10 * bits + min((row + col[c]) >> 8, 9), bits, x); a = abs(x - mid) << (12 - bits); row += (a - row) >> 4; col[c] += (a - col[c]) >> 3

    def end(self):
        for _ in range(4): self.byte()
        return bytes(self.out)


def order(c, dials=0, noisy=False):
    """names in the order the engine reads them"""
    lin = lambda n: [n + ".weight", n + ".bias"]
    def stack(n, k): return [x for i in range(k) for m in ("norm1", "attention.qkv", "attention.out", "norm2", "depthwise", "expand", "project") for x in lin(f"{n}.blocks.{i}.{m}")] + lin(n + ".norm")
    L = ["phoneme_emb.weight", "tone_emb.weight", "syl_pos_emb.weight"] + (["voice_enc.weight", "voice_pros.weight"] if dials else []) + stack("encoder", c["encoder_layers"])
    L += [x for m in ("conv1", "norm1", "conv2", "norm2", "out") for x in lin("duration." + m)] + lin("frame_position")
    L += stack("prosody_stack", c["prosody_layers"]) + lin("prosody_head") + lin("prosody_projection") + stack("acoustic_stack", c["acoustic_layers"]) + lin("vocoder.in_proj") + lin("vocoder.harm_proj")
    return L + [x for i in range(c["vocos_layers"]) for m in ("dw", "norm", "pw1", "pw2") for x in lin(f"vocoder.blocks.{i}.{m}")] + lin("vocoder.final_norm") + lin("vocoder.head") + (lin("vocoder.noise_head") if noisy else [])


def biquad(low, hz):
    """low-pass or high-pass of voicefx, Q 0.7071"""
    w = 2 * math.pi * hz / SR; c, al = math.cos(w), math.sin(w) / (2 * .7071); b = (1 - c) / 2 if low else (1 + c) / 2; a = 1 + al
    return [b / a, (2 if low else -2) * b / a, b / a, -2 * c / a, (1 - al) / a]


def speech_level(x):
    """voicefx: RMS of the 20 ms frames within 30 dB of the loudest one"""
    e = np.array([np.mean(x[i:i + 480] ** 2) for i in range(0, len(x), 480)]); return math.sqrt(e[e >= e.max() * 1e-3].mean())


def sealed(b):
    h = 0x811C9DC5
    for x in b[12:]: h = ((h ^ x) * 0x01000193) & 0xFFFFFFFF
    b[4:12] = struct.pack("<II", len(b), h); return bytes(b)


def main():
    p = argparse.ArgumentParser(); p.add_argument("checkpoint"); p.add_argument("out"); p.add_argument("--sound-bits", type=int, default=4); p.add_argument("--noise-db", type=float, default=12)
    p.add_argument("--preset", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../voicefx/presets/room.txt")); p.add_argument("--gain-db", type=float); p.add_argument("--voiced-cut", type=float, help="dB taken off the learned noise in voiced frames; default: as recorded in the checkpoint"); p.add_argument("--engine"); p.add_argument("--ids"); a = p.parse_args()
    if os.path.realpath(a.out).startswith(os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../..")) + os.sep): sys.exit("write voice files outside the code folder")
    fx = {k.strip(): [float(x) for x in v.split()] for k, v in (l.split("#")[0].split("=") for l in open(a.preset) if l.split("#")[0].strip())}
    if set(fx) != {"room", "level", "ceiling"}: sys.exit(f"this preset needs more than the engine has: {sorted(set(fx) - {'room', 'level', 'ceiling'})}")
    d = torch.load(a.checkpoint, map_location="cpu", weights_only=False); c, sd = d["config"], {k: v.numpy().astype(np.float32) for k, v in d["model"].items()}
    want = dict(sample_rate=SR, hop=256, vocos_fft=1024, harmonic_limit=.47, vocoder_type="hn_vocos", n_voices=1, kernel=7)
    if any(c[k] != v for k, v in want.items()): sys.exit(f"the engine is made for {want}")
    dials = sd["voice_enc.weight"].shape[1] if "voice_enc.weight" in sd else 0; noisy = "vocoder.noise_head.weight" in sd; cut = float(a.voiced_cut if a.voiced_cut is not None else d.get("recipe", {}).get("voiced_cut", 0)) * math.log(10) / 20
    names = order(c, dials, noisy); assert set(names) == set(sd), set(names) ^ set(sd)
    w = Writer(); [w.tensor(sd[n], 0 if n.startswith("voice_") else 8 if any(t in n for t in TEXT) else a.sound_bits) for n in names]          # the dials (feelings) stay fp16
    level, size = fx["room"]; norm = 10 ** (level / 20) / math.sqrt(sum(g * g for _, g in TAPS)); db = lambda x: 10 ** (x / 20)
    dims = [c["heads"], c["encoder_layers"], c["prosody_layers"], c["acoustic_layers"], c["vocos_layers"], c["vocab_size"], c["n_tones"], c["n_syl_pos"], c["channels"], c["feedforward"], c["predictor_channels"], c["vocos_dim"], c["vocos_hidden"]]
    def file(gain, ceiling):
        real = [a.noise_db * math.log(10) / 20, *(math.log(c[k]) for k in ("f0_min", "f0_max", "pitch_reference_hz")), gain, ceiling, *biquad(True, 5000), *biquad(False, 250), *(g * norm for _, g in TAPS)]
        h = b"TV01" + bytes(8) + struct.pack("<13H2x23f7H", *dims, *real, *(int(ms * size * SR / 1000) for ms, _ in TAPS)) + struct.pack("<BBf", dials, noisy, cut); return sealed(bytearray(h.ljust(HEAD, b"\0") + body))
    body = w.end(); gain = db(a.gain_db or 0)
    if a.gain_db is None:
        if not (a.engine and a.ids): sys.exit("give --engine and --ids to measure the level, or --gain-db")
        with tempfile.TemporaryDirectory(prefix="tinyvoice-engine") as t:
            open(t + "/v.bin", "wb").write(file(1, 1e9)); subprocess.run([a.engine, t + "/v.bin", t], stdin=open(a.ids), check=True, capture_output=True)
            g = np.array([fx["level"][0] - 20 * math.log10(speech_level(np.fromfile(f"{t}/{i}.f32", np.float32).astype(float))) for i in range(sum(1 for _ in open(a.ids)))])
        gain = db(np.median(g)); print(f"gain {np.median(g):+.2f} dB from {len(g)} sentences; for single sentences it would be {g.min():+.2f} to {g.max():+.2f}, standard deviation {g.std():.2f}")
    b = file(gain, db(fx["ceiling"][0])); open(a.out, "wb").write(b); print(f"{a.out}: {len(b):,} bytes, {sum(v.size for v in sd.values()):,} numbers, sound half {a.sound_bits} bits, noise -{a.noise_db:g} dB, step {d['step']}")


if __name__ == "__main__": main()
