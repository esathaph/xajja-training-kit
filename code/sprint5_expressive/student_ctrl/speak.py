"""Speak with a finished voice (CPU).
  python speak.py CKPT OUT_DIR "ประโยคหนึ่ง" ["ประโยคสอง" ...] [--way shout|whisper|soft] [--mood sad] [--mode assistant] [--strength 0.7] [--level-st 1] [--range-x 1.2] [--variety 0.6] [--seed 0] [--speed 1] [--tilt 0]
One control per sentence; with --variety (default 0.6, see README; 0 = always the usual place) each sentence gets its own draw of pitch level and range, the same for the same seed. The table that turns this into numbers is inside the checkpoint.
--tilt: brightness, in the teacher's spreads from the usual of the mood or way; + brighter, cut at 3; a voiceless whisper has none.
--way (default normal) is the way of speaking; with any way but normal the mood is off; a whisper has no level and range, soft (the soft whisper, with voice) has them like shout.  The peak limiter (.95) is the only level change: nothing is normalised, so a whisper stays quiet and a shout loud.
The text is given to the voice in spoken form in every mode (เขา he, she -> เค้า, ไหม question -> มั้ย, ฉัน -> ชั้น; ../spoken_forms/student_text.py), because that is what its labels say."""
import argparse, os, sys
import numpy as np, torch, soundfile as sf
import train_ctrl as C, labels as L
from audio import limit
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/../spoken_forms"); from student_text import student_text          # the owner's spoken forms: the voice learnt its text in this form


@torch.no_grad()
def synth(m, u, control, speed=1.0, **k):
    """-> wave, frames per symbol, pitch in semitones and voicing per frame"""
    P = lambda a: torch.tensor([list(a)]); v = torch.tensor([control], dtype=torch.float32); n = torch.tensor([len(u.phoneme_ids)])
    w, d, f = m.synthesize(P(u.phoneme_ids), P(u.tone_ids), P(u.syl_pos), n, voice_ids=v, speed=speed, **k); h, tm = m.encode(P(u.phoneme_ids), P(u.tone_ids), P(u.syl_pos), n, v); fr, fm, _ = m.expand(h, d, tm, v); p = m.predict_prosody(fr, fm)[1][0]
    return w[0, :int(f[0]) * 256].numpy(), d[0].numpy(), p[:, 0].numpy() * L.ST, p[:, 1].numpy() > 0


def main(argv=None):
    from thai_frontend import phonemize
    p = argparse.ArgumentParser(); p.add_argument("ckpt"); p.add_argument("out"); p.add_argument("text", nargs="+"); p.add_argument("--mood", choices=L.MOODS, default="neutral"); p.add_argument("--mode", choices=L.MODES, default="storyteller"); p.add_argument("--way", choices=L.WAYS, default="normal"); p.add_argument("--seed", type=int, default=0)
    for k, v in dict(strength=1., level_st=0., range_x=1., variety=.6, speed=1., tilt=0.).items(): p.add_argument("--" + k.replace("_", "-"), type=float, default=v)
    a = p.parse_args(argv); out = C.common.outside_repo(a.out); os.makedirs(out, exist_ok=True); m, T = C.load(a.ckpt); rng = np.random.default_rng(a.seed)
    if a.way != "normal": C.taught(m.voice_enc.weight, a.way); a.mood != "neutral" and print(f"--way {a.way}: the mood {a.mood} is not used")
    if a.tilt: C.taught(m.voice_enc.weight, "tilt"); a.way == "whisper" and print("--way whisper: no tilt")
    for i, t in enumerate(a.text): c = L.choose(T, a.mood, a.mode, a.strength, a.level_st, a.range_x, a.variety, rng, a.way, a.tilt); w, *_ = synth(m, phonemize(student_text(t)), c, a.speed); sf.write(f"{out}/{i}.wav", limit(w)[0], C.common.SR, subtype="PCM_16"); print(i, [round(x, 2) for x in c], f"{len(w) / C.common.SR:.2f} s")


if __name__ == "__main__": main()
