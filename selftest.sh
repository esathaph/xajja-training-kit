#!/usr/bin/env bash
# selftest.sh [WORK]      Runs the whole chain on 16 sentences, on the CPU, without VoxCPM2: the public v0.1 voice (standin/) takes the teacher's place.
# Proves that the programs run and fit together. A few training steps say nothing about how a voice will sound.
# PY, TINY_UPSTREAM, ALIGNER_DIR: other places than .venv, upstream/, models/wav2vec2-lv60-espeak. Needs node 18+, cargo. KEEP=1 keeps WORK.
set -e
KIT=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$KIT/.venv/bin/python}
if [ $# -ge 1 ]; then W=$1; mkdir -p "$W"; else W=$(mktemp -d /tmp/kit-selftest-XXXXXX); [ -n "$KEEP" ] || trap 'rm -rf "$W"' EXIT; fi
W=$(realpath "$W")
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$W/target}
S1=$KIT/code/sprint4_tiny/stage1; S5=$KIT/code/sprint5_expressive; CK=$KIT/checkpoints
export PYTHONPATH=$KIT/code/sprint4_tiny/stage0/frontend
T0=$(date +%s)
step() { echo "== $(( $(date +%s) - T0 )) s: $*"; }
run() { "$PY" -W ignore "$@" > "$W/last.log" 2>&1 || { tail -n 30 "$W/last.log"; echo "SELFTEST FAILED: $*"; exit 1; }; }
show() { grep -E "$1" "$W/last.log" | head -n 6 | cut -c1-200; }

step "sentence table"
run "$KIT/code/kit/make_table.py" "$KIT/selftest_data/sentences.tsv" "$W/table.tsv"
step "the stand-in teacher speaks"
mkdir -p "$W/tts/wav"
tail -n +2 "$W/table.tsv" | cut -f1,4 | while IFS=$'\t' read -r id text; do node "$KIT/standin/example/speak.mjs" "$W/tts/wav/$id.wav" "$text" > /dev/null < /dev/null; done
"$PY" - "$W" <<'PY'
import csv, json, sys
W = sys.argv[1]
with open(W + "/tts/gen_0.jsonl", "w", encoding="utf8") as f:          # the rows gen.py would write
    for r in csv.DictReader(open(W + "/table.tsv", encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE):
        f.write(json.dumps(dict(id=r["id"], take=0, f=f"wav/{r['id']}.wav", teacher_text=r["teacher_text"], text=r["text"], t=1), ensure_ascii=False) + "\n")
PY
step "quality check (without the recogniser)"
run "$KIT/code/kit/qc_small.py" "$W/tts" --text "$W/table.tsv" --no-asr; show kept
step "prep: align, features"
printf 'ประโยคนี้เก็บไว้ทดสอบเท่านั้น\n' > "$W/eval.txt"
run "$S1/train/prep.py" "$W/tts/kept.jsonl" "$W/data" --text "$W/table.tsv" --eval-texts "$W/eval.txt" --device cpu --min-kept 80; show '"(kept|train|val|frontend)"|PREP_DONE'
step "prep_ctrl: feelings, pitch level and range"
run "$S5/student_ctrl/prep_ctrl.py" "$W/tts/kept.jsonl" "$W/data" "$W/ctrl" "$W/table.tsv"; show PREP_CTRL_DONE

Q="--cpu --steps 6 --warmup 2 --batch-frames 1200 --save-every 100 --log-every 1 --milestone 1000"
G="--gan-start 4 --gan-ramp 2"
step "v0.1 size: from zero";          run "$S1/train/train_th.py" --data "$W/data" --out "$W/v_new" --size XXS $Q $G; show 'parameters|TRAIN_DONE'
step "v0.1 size: from the checkpoint"; run "$S1/train/train_th.py" --data "$W/data" --out "$W/v_on" --size XXS --init "$CK/v01_xxs.pt" $Q $G; show 'started|TRAIN_DONE'
step "Kangwan, part 1 from zero";     run "$S5/student_ctrl/train_ctrl.py" --data "$W/ctrl" --out "$W/k_i" $Q $G; show 'parameters|TRAIN_DONE'
step "Kangwan, part 2";               run "$S5/clean_trials/train_clean.py" --data "$W/ctrl" --out "$W/k_t1" --start "$W/k_i" $Q $G; show TRAIN_DONE
step "Kangwan, part 3";               run "$S5/clean_trials/train_sharp.py" --data "$W/ctrl" --out "$W/k_t2" --start "$W/k_t1" $Q $G; show TRAIN_DONE
"$PY" -c 'import sys, torch; assert all("vocoder.noise_head.weight" in torch.load(f, weights_only=False)["model"] for f in sys.argv[1:]), "parts 2 and 3 did not train the noise part"' "$W/k_t1/ckpt_000006.pt" "$W/k_t2/ckpt_000006.pt" || { echo "SELFTEST FAILED: noise part"; exit 1; }
has() { [ -f "$CK/$1.pt" ]; }          # kangwan.pt and anu.pt may be missing: then the voices trained just now take their place
KON=$W/k_t2/ckpt_000006.pt; AON=$W/a_new/ckpt_000006.pt; KV=$KON; ALL="v01_new kangwan_new anu_new v01"
if has kangwan; then KON=$W/k_on/ckpt_000006.pt; KV=$CK/kangwan.pt; ALL="$ALL kangwan"
step "Kangwan: from the checkpoint";  run "$S5/clean_trials/train_sharp.py" --data "$W/ctrl" --out "$W/k_on" --init "$CK/kangwan.pt" $Q $G; show 'started|TRAIN_DONE'
else echo "no checkpoints/kangwan.pt: that part is left out"; fi
step "Anu: data spoken by a Kangwan voice"
tail -n +2 "$W/table.tsv" | cut -f4 > "$W/anu_texts.txt"
run "$KIT/code/kit/make_data_anu.py" "$W/anu_data" --voice "$KV" --data "$W/ctrl" --texts "$W/anu_texts.txt" --each 6; show spoken
step "Anu: from zero";                run "$S5/anu/train_anu.py" --data "$W/anu_data" --out "$W/a_new" --size HN159 --round-from 4 $Q $G; show 'parameters|TRAIN_DONE'
if has anu; then AON=$W/a_on/ckpt_000006.pt; ALL="$ALL anu"
step "Anu: from the checkpoint";      run "$S5/anu/train_anu.py" --data "$W/anu_data" --out "$W/a_on" --size HN159 --init "$CK/anu.pt" --round-from 0 $Q $G; show 'started|TRAIN_DONE'
else echo "no checkpoints/anu.pt: that part is left out"; fi

step "engine"
cargo build --release -q --manifest-path "$S1/tinyvoice/engine/Cargo.toml"
E=$CARGO_TARGET_DIR/release/tinyvoice-engine
"$PY" -W ignore "$S1/tinyvoice/tools/ids.py" < "$W/anu_texts.txt" > "$W/ids.txt"
mkdir -p "$W/packed"
P=$S1/tinyvoice/tools/pack_voice.py
step "packing"
run "$P" "$W/v_on/ckpt_000006.pt" "$W/packed/v01_new.bin" --engine "$E" --ids "$W/ids.txt"; show 'gain|bytes'
run "$P" "$KON" "$W/packed/kangwan_new.bin" --preset "$S5/kangwan/bare.txt" --gain-db 0 --noise-db 0 --voiced-cut 6; show bytes
run "$S5/anu/pack_anu.py" "$AON" "$W/packed/anu_new.bin" --voiced-cut 6; show bytes
# the checkpoints as they are: do we get our voice files?
GAIN=$("$PY" -c 'import math, struct, sys; print(repr(20 * math.log10(struct.unpack_from("<f", open(sys.argv[1], "rb").read(), 56)[0])))' "$KIT/standin/voice.bin")
run "$P" "$CK/v01_xxs.pt" "$W/packed/v01.bin" --gain-db="$GAIN"
! has kangwan || run "$P" "$CK/kangwan.pt" "$W/packed/kangwan.bin" --preset "$S5/kangwan/bare.txt" --gain-db 0 --noise-db 0
! has anu || run "$S5/anu/pack_anu.py" "$CK/anu.pt" "$W/packed/anu.bin"
same() { if [ "$(sha256sum < "$W/packed/$1.bin" | cut -c1-64)" = "$2" ]; then echo "$1.pt packs to our voice file, byte for byte"; else echo "$1.pt: the packed file DIFFERS from ours"; BAD=1; fi; }
same v01 "$(sha256sum < "$KIT/standin/voice.bin" | cut -c1-64)"
! has kangwan || same kangwan d8f1618e605e13d822dc68010b24900643b3fc863e56a5e69f368594743f6356
! has anu || same anu 644b706eea4834dd64d6854c3536f5ab92af1b688c51cafccc9c2e31d3be5e95
step "the engine speaks"
for v in $ALL; do
  mkdir -p "$W/out_$v"; "$E" "$W/packed/$v.bin" "$W/out_$v" < "$W/ids.txt" > "$W/$v.json" 2> /dev/null || { echo "SELFTEST FAILED: engine on $v"; exit 1; }
  "$PY" - "$W/out_$v" "$v" <<'PY'
import glob, sys, numpy as np
X = [np.fromfile(f, np.float32) for f in glob.glob(sys.argv[1] + "/*.f32")]
assert len(X) == 16 and all(len(x) > 4800 and np.isfinite(x).all() for x in X), "no sound"
print(f"{sys.argv[2]}: 16 sentences, {sum(map(len, X)) / 24000:.1f} s of sound, peak {max(np.abs(x).max() for x in X):.2f}")
PY
done
[ -z "$BAD" ] || { echo "SELFTEST FAILED"; exit 1; }
step "SELFTEST PASSED"
