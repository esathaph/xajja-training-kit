"""Student (i), the control of PLAN step 4: the 4.77M voice of stage1/train/train_th.py with 12 more inputs (labels.py). Loop, losses, critics, batch rule, schedules, exact resume and export are the old file, imported;
new is one matrix 12 x 192 before the text encoder and one before the pitch layers (4,608 numbers, no offset, zero at the start). They sit where upstream adds its voice number (Apache-2.0, tiny-voca-vi model.py).
Ways of speaking (../loud/02_SWITCH.md): shout, whisper and soft-whisper clips come up to 3 times per round (labels.balance); when SPEAKING a whisper the voicing is shut completely (training and held-out loss see the network's own voicing).
  python train_ctrl.py --data DIR --out DIR [--no-tilt] [options of train_th.py]        DIR from prep_ctrl.py; same command = go on; exit 0 done, 3 stopped at --max-s, 2 refused
  --no-tilt: the tilt number is 0 in every training clip, so its column stays 0 (= the student with 11 inputs); speak.py then refuses --tilt
  python train_ctrl.py --export CKPT --out DIR                              ONNX with the input `control` [1, 11]"""
import json, os, sys
from dataclasses import dataclass
sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.abspath(__file__)) + "/../../sprint4_tiny/stage1/train"))
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
import train_th as T
import labels as L
U, common = T.U, T.common; Old, _collate, _config, _recipe, _data_id, _feed = U.TinyVocaVi, U.collate_batch, T.config, T.recipe, T.data_id, T.feed; Conf = U.ViModelConfig; TABLE = None; TILT = True
_Batcher, _Wrapper = U.MultiVoiceBucketBatcher, U.TrainingWrapper


@dataclass(frozen=True)
class CtrlConfig(Conf):
    controls: dict | None = None          # labels.fit(): travels with every checkpoint


class Inputs(nn.Linear):
    """one matrix [channels, 12]; the shout and whisper columns are multiplied on their own, soft on its own again, bark on its own and tilt (the newest) on its own, so that for clips of the other moods, normal, shout and whisper,
    forward and gradient are those of the matrices without the newer columns to the last bit (cold stands where hushed stood)"""
    def forward(self, v):
        w, k, a, s, b = self.weight, L.BARK, L.SHOUT, L.SOFT, L.LEVEL; base = [*range(k), L.MODE, b, b + 1]
        return F.linear(v[:, base], w[:, base]) + F.linear(v[:, a:s], w[:, a:s]) + F.linear(v[:, s:b], w[:, s:b]) + F.linear(v[:, k:k + 1], w[:, k:k + 1]) + F.linear(v[:, L.TILT:], w[:, L.TILT:])


class Voice(Old):
    """upstream adds voice_enc(voice) to every symbol and voice_pros(voice) to every frame; here both read the 12 numbers instead of a voice number. No offset: control 0 IS the old model"""
    hush = True          # whisper -> voicing shut, in synthesize, speak.py and the ONNX export; the training wrapper turns it off
    def __init__(self, c):
        super().__init__(c); self.voice_enc, self.voice_pros = (nn.utils.skip_init(Inputs, L.N, c.channels, bias=False) for _ in "ab")          # skip_init: draws no random numbers, so the other weights start as in the old trainer
        [nn.init.zeros_(m.weight) for m in (self.voice_enc, self.voice_pros)]
        self._whisper = None; self.voice_pros.register_forward_hook(lambda m, i, o: setattr(self, "_whisper", i[0][:, L.WHISPER])); self.prosody_head.register_forward_hook(self._shut)          # hooks, so that upstream's synthesize and its export wrapper do the same
    def _shut(self, m, i, o): return o - 30.0 * self._whisper[:, None, None] * o.new_tensor([0.0, 1.0, 0.0]) if self.hush and self._whisper is not None else o          # voicing logit -30: pulses and "voiced" flag are 0
    def zero(self, x, v): return torch.zeros(len(x), L.N, device=x.device) if v is None else v
    def encode(self, p, t, s, n, v=None): return super().encode(p, t, s, n, self.zero(p, v))
    def expand(self, h, d, m, v=None): return super().expand(h, d, m, self.zero(h, v))


def collate(items, hop, dev):
    v = torch.tensor([L.full(x["control"]) for x in items], dtype=torch.float32, device=dev)
    if not TILT: v[:, L.TILT] = 0
    return dict(_collate(items, hop, dev), voice_ids=v)


class Batcher(_Batcher):
    def __init__(self, items, **k): super().__init__(L.balance(items), **k)


class Wrapper(_Wrapper):
    def __init__(self, c): super().__init__(c); self.model.hush = False


def config(size): c = _config(size).to_dict(); return CtrlConfig.from_dict(dict(c, controls=TABLE))
def recipe(a): return dict(_recipe(a), student="ctrl1", tilt=TILT)
def data_id(items, fh): d = _data_id(items, fh); h = T.hashlib.sha256(d["labels"].encode() + json.dumps([x["control"] for x in items]).encode()); return dict(d, labels=h.hexdigest()[:16])
def feed(u, speed=1.0, control=None): x = _feed(u, speed); del x["voice_id"]; return dict(x, control=np.array([control or L.vector("sad", "assistant", .7, .5, -.5)], np.float32))          # the default is only for the export check


U.ViModelConfig, U.TinyVocaVi, U.collate_batch = CtrlConfig, Voice, collate; U.MultiVoiceBucketBatcher, U.TrainingWrapper = Batcher, Wrapper; T.config, T.recipe, T.data_id, T.feed = config, recipe, data_id, feed; T.IN[T.IN.index("voice_id")] = "control"


def taught(w, way):
    """w = voice_enc.weight: its column is still all zero if no clip of this way was in the training (way "tilt": if it was trained without tilt)"""
    if not w[:, L.TILT if way == "tilt" else L.SHOUT + L.WAYS.index(way) - 1].any(): common.refuse("this voice was trained without tilt" if way == "tilt" else f"this voice never had a {way} clip in training")


def table(data):
    global TABLE; TABLE = json.load(open(data + "/controls.json")); return TABLE


def load(ckpt):
    """-> finished voice, its table"""
    s = torch.load(ckpt, map_location="cpu", weights_only=False); m = Voice(CtrlConfig.from_dict(s["config"])).eval(); m.load_state_dict(s["model"]); return m, s["config"]["controls"]


def main(argv):
    global TILT; TILT = "--no-tilt" not in argv; a = T.args([x for x in argv if x != "--no-tilt"])
    if a.head_only or a.distil: common.refuse("not made for this student")
    if a.export: T.export(a.export, a.out, a.min_pause, a.any_frontend); return 0
    if not os.path.exists(a.data + "/controls.json"): common.refuse(f"{a.data} has no controls.json: run prep_ctrl.py")
    table(a.data); return T.train(a)


if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
