"""One fixed control baked into a voice file for the engine as it is today (tinyvoice, TV01): the two matrices times a fixed control are two constant vectors. One goes into the table of places (every symbol has a place),
the other into the offset of the layer that every frame passes. Nothing is lost but the choice: one file per mood, mode, level and range. What the engine needs for free choice: README.md.
A way of speaking (--way shout, whisper or soft) is one more file; give it the --gain-db of the NORMAL file, or the engine brings a whisper up to full level.
  python pack_ctrl.py CKPT OUT.bin [--mood sad] [--mode assistant] [--way whisper] [--strength 1] [--level-st 0] [--range-x 1] [--tilt 0] [options of tinyvoice/tools/pack_voice.py, e.g. --gain-db 0 or --engine PROGRAM --ids IDS.txt]"""
import argparse, os, runpy, sys, tempfile
import torch, train_ctrl as C, labels as L
PACK = os.path.abspath(C.T.common.HERE + "/../tinyvoice/tools/pack_voice.py")


def bake(ckpt, control):
    """-> checkpoint of the old model that speaks as this one does with `control`"""
    s = torch.load(ckpt, map_location="cpu", weights_only=False); m = dict(s["model"]); x = torch.tensor(control, dtype=torch.float32); m["syl_pos_emb.weight"] = m["syl_pos_emb.weight"] + m.pop("voice_enc.weight") @ x; m["frame_position.bias"] = m["frame_position.bias"] + m.pop("voice_pros.weight") @ x
    if L.way_in(control) == "whisper": m["prosody_head.bias"] = m["prosody_head.bias"] - 30.0 * torch.tensor([0.0, 1.0, 0.0])          # as Voice._shut
    c = dict(s["config"]); c.pop("controls"); return dict(s, model=m, config=c)


def main(argv):
    p = argparse.ArgumentParser(); p.add_argument("ckpt"); p.add_argument("out"); p.add_argument("--mood", choices=L.MOODS, default="neutral"); p.add_argument("--mode", choices=L.MODES, default="storyteller"); p.add_argument("--way", choices=L.WAYS, default="normal")
    for k, v in dict(strength=1., level_st=0., range_x=1., tilt=0.).items(): p.add_argument("--" + k.replace("_", "-"), type=float, default=v)
    a, rest = p.parse_known_args(argv); s = torch.load(a.ckpt, map_location="cpu", weights_only=False); T = s["config"]["controls"]; c = L.choose(T, a.mood, a.mode, a.strength, a.level_st, a.range_x, way=a.way, tilt=a.tilt)
    if a.tilt: C.taught(s["model"]["voice_enc.weight"], "tilt")
    if a.way != "normal":
        C.taught(s["model"]["voice_enc.weight"], a.way)
        if not any(x.startswith("--gain-db") for x in rest): C.common.refuse("give --gain-db (the gain of the normal file): a gain measured on this file would take the way's own level away")
    with tempfile.TemporaryDirectory(prefix="pack_ctrl") as t: torch.save(bake(a.ckpt, c), t + "/baked.pt"); sys.argv = [PACK, t + "/baked.pt", a.out, *rest]; runpy.run_path(PACK, run_name="__main__")


if __name__ == "__main__": main(sys.argv[1:])
