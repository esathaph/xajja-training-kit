"""pack_anu.py CKPT OUT.bin [--gain-db 0] [--voiced-cut 6]: Anu's voice file for the engine (kind TV02; sprint4_tiny/stage1/tinyvoice/engine/src/lib.rs, Net::small). CKPT = a checkpoint of train_anu.py, or a squeezed one (squeeze.py) with its own number of bits for each matrix.
The numbers in the file are those of net_anu.rounded: whole numbers, scales as fp16. No room, ceiling -1 dB (kangwan/bare.txt), noise cut = recipe.voiced_cut."""
import math, os, struct, sys
H = os.path.dirname(os.path.abspath(__file__)); V = sys.argv; sys.argv = V[:1]; sys.path[:0] = [H, H + "/../../sprint4_tiny/stage1/tinyvoice/tools"]
import numpy as np, torch, train_anu as Z, pack_voice as K
A = Z.A


def whole(w, bits):
    """net_anu.rounded as numbers -> q (o, i, k), scales, axis"""
    rows = w.dim() > 1 and (w[0].numel() >= 32 or w.dim() == 3); f = w.reshape(len(w), -1) if rows else w.reshape(1, -1); Q = 2 ** (bits - 1) - 1; best = None
    for k in A.cuts(bits):
        s = f.abs().amax(1, keepdim=True).clamp_min(1e-8) * k / Q; q = (f / s).round().clamp(-Q, Q); e = (q * s - f).square().sum(1, keepdim=True)
        best = (q, s, e) if best is None else tuple(torch.where(e < best[2], a, b) for a, b in zip((q, s, e), best))
    q, s, _ = best; o = tuple(w.shape) + (1,) * (3 - w.dim()); assert rows or o[2] == 1; return q.reshape(o).numpy().astype(int), s.numpy().astype(np.float16).reshape(-1), 0 if rows else 2


def names(m):
    """matrices and offsets in the order of Net::small"""
    lin = lambda n: [n + ".weight", n + ".bias"]; bare = lambda n: [n + ".weight"]
    loop = lambda n, att: bare(n + ".table") + bare(n + ".film") + [x for k in ("dw", "ff1", "ff2") + (("qkv", "out") if att else ()) for x in lin(f"{n}.{k}")]
    return (bare("phone") + bare("tone") + bare("place") + lin("proj") + bare("voice_enc") + bare("voice_pros") + loop("encoder", True) + [x for k in ("dw1", "pw1", "dw2", "pw2", "out") for x in lin("duration." + k)] + bare("duration.dial") + bare("pos")
            + loop("prosody_stack", True) + lin("prosody_head") + bare("prosody_dial") + lin("prosody_projection") + loop("acoustic_stack", False) + bare("vocoder.harm_u") + lin("vocoder.harm_v") + loop("vocoder.body", False) + bare("vocoder.head_u") + lin("vocoder.head_v") + lin("vocoder.noise_head"))


def pack(d, gain_db=0.0):
    r = d["recipe"]; n = r["net"]; c = d["config"]; w = d.get("raw") or d["model"]; assert r["anu"] == 1 and (d["step"] >= r["round_from"])
    want = dict(sample_rate=K.SR, hop=256, vocos_fft=1024, harmonic_limit=.47); assert all(c[k] == v for k, v in want.items())
    m = A.Anu(Z.C.CtrlConfig.from_dict(c), n); kind = {k: x.kind for k, x in m.named_modules() if isinstance(x, A.Small)}; bits = d.get("matrix_bits") or {k: r["bits"][v] for k, v in kind.items()}; order = names(m); assert sorted(order) == sorted(w), set(order) ^ set(w); W = K.Writer()
    for k in order: W.whole(*whole(w[k].float(), bits[k.rsplit(".", 1)[0]] if k.endswith("weight") else 8), bits[k.rsplit(".", 1)[0]] if k.endswith("weight") else 8)
    code = lambda D: sum(int(math.log2(v)) << 2 * k for k, v in enumerate(D)); dims = [n["heads"], n["enc"], n["pros"], len(n["ac"]), len(n["voc"]), c["vocab_size"], c["n_tones"], c["n_syl_pos"], n["d"], n["ff"], n["d"], n["d"], n["ff"]]
    real = [0., *(math.log(c[k]) for k in ("f0_min", "f0_max", "pitch_reference_hz")), 10 ** (gain_db / 20), 10 ** (-1 / 20), *K.biquad(True, 5000), *K.biquad(False, 250), *[0.] * 7]
    h = b"TV02" + bytes(8) + struct.pack("<13H2x23f7H", *dims, *real, *(int(ms * K.SR / 1000) for ms, _ in K.TAPS)) + struct.pack("<BBf", 12, 1, float(r.get("voiced_cut", 0)) * math.log(10) / 20) + bytes([n["e"], n["rh"], n["rk"], n["bands"], Z.SP_ID, code(n["ac"]), code(n["voc"]), 0]); assert len(h) == K.HEAD, len(h)
    return K.sealed(bytearray(h + W.end()))


if __name__ == "__main__":
    d = torch.load(V[1], map_location="cpu", weights_only=False)
    if "--voiced-cut" in V: d["recipe"] = dict(d["recipe"], voiced_cut=float(V[V.index("--voiced-cut") + 1]))
    b = pack(d, float(V[V.index("--gain-db") + 1]) if "--gain-db" in V else 0.); assert not os.path.realpath(V[2]).startswith(os.path.realpath(H + "/../..") + os.sep), "write voice files outside the code folder"; open(V[2], "wb").write(b); print(f"{V[2]}: {len(b):,} bytes")
