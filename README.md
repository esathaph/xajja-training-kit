# ชุดฝึกเสียงสังเคราะห์ภาษาไทยขนาดเล็ก (Xajja training kit)

> Same files as [the Hugging Face repository](https://huggingface.co/Eggchad/xajja-training-kit). The voice itself: [xajja-tts](https://github.com/esathaph/xajja-tts).

[ภาษาไทย](#ภาษาไทย) · [English](#english)

## ภาษาไทย

ชุดนี้สำหรับคนที่อยากเอาเสียงสังเคราะห์ภาษาไทยของเราไปฝึกต่อ หรือฝึกเสียงของตัวเองด้วยวิธีเดียวกัน ข้อความไทยเข้าไป ได้เสียง 24 kHz ออกมา

### มีอะไรอยู่ในนี้
| โฟลเดอร์ | สิ่งที่อยู่ |
|---|---|
| `code/` | โปรแกรมทั้งสายงาน: อ่านข้อความไทยเป็นหน่วยเสียง, สร้างเสียงครูด้วย VoxCPM2, ตรวจคุณภาพ, จับเวลาหน่วยเสียง, ฝึก, อัดเป็นไฟล์เสียง และเอนจินภาษา Rust |
| `checkpoints/` | น้ำหนักก่อนอัดของเสียง สำหรับฝึกต่อ (ตารางข้างล่าง) |
| `standin/` | แพ็กเกจเสียง v0.1 ที่เผยแพร่แล้ว ใช้แทนครูตอนทดสอบตัวเอง |
| `setup.sh`, `selftest.sh` | ติดตั้ง และทดสอบว่าทั้งสายงานทำงานได้ |

| เสียง | ไฟล์ | จำนวนตัวเลขในเสียง | ข้อมูลที่เราใช้ฝึก |
|---|---|---|---|
| v0.1 (ขนาด XXS) | `checkpoints/v01_xxs.pt` | 750,633 | 5,716 คลิป, 4.50 ชั่วโมง |
| กังวาน (Kangwan) | `checkpoints/kangwan.pt` | 4,871,690 | 4,824 คลิป, 6.95 ชั่วโมง |
| อณู (Anu) | `checkpoints/anu.pt` | 245,605 | 9,853 คลิป, 11.15 ชั่วโมง |

**`checkpoints/` มี `v01_xxs.pt` ไฟล์เดียว** ส่วน `kangwan.pt` และ `anu.pt` ยังไม่อยู่ในชุดนี้ จะเพิ่มเมื่อเผยแพร่สองเสียงนั้น โค้ดฝึกของทั้งสองเสียงอยู่ครบ ฝึกจากศูนย์ได้

ไฟล์ checkpoint มีน้ำหนักของเสียง, ชั้นที่ใช้เฉพาะตอนฝึก และตัวตัดสิน (critics) ของการฝึกรอบนั้น **ไม่มีสถานะของ optimizer** เมื่อฝึกต่อ optimizer และลำดับข้อมูลจะเริ่มใหม่ จึงไม่เหมือนกับการไม่เคยหยุด เปิดได้ด้วย `torch.load(..., weights_only=True)`

### สิ่งที่ไม่มี
- **ประโยคที่ใช้ฝึกและคลิปเสียง ไม่เผยแพร่** ต้องทำข้อมูลของตัวเอง
- ชุดประเมินผล หน้าทดสอบฟัง และการทดลองย่อยต่าง ๆ
- หน้าเว็บ และตัวอ่านข้อความภาษา Rust สำหรับเบราว์เซอร์ (มีเฉพาะที่อยู่ใน `standin/`)
- เครื่องตรวจคุณภาพตัวเต็มของเรา ที่นี่เป็น `qc_small.py` ซึ่งตรวจน้อยกว่า: ตัวอักษรจากเครื่องถอดเสียงเทียบกับข้อความ, ความยาว, การหยุดกลางประโยค, เสียงแตก **ไม่ตรวจวรรณยุกต์ เสียงผิดทีละเสียง ความเหมือนของเสียงผู้พูด หรือพยางค์ท้ายที่ขาด** ควรสุ่มฟังเอง

### ติดตั้งและทดสอบ
ต้องมี Linux, Python 3.12 ผ่าน [uv](https://docs.astral.sh/uv/), git, Node.js 18 ขึ้นไป, Rust (cargo)
```sh
./setup.sh              # สำหรับฝึก
./setup.sh --teacher    # เพิ่ม VoxCPM2 และเครื่องถอดเสียง สำหรับทำข้อมูลใหม่
./selftest.sh           # ใช้ CPU ไม่ต้องมี VoxCPM2
```
หมายเหตุ: เราลอง `./setup.sh` และ `./selftest.sh` ครบแล้วบน PC หนึ่งเครื่อง (Linux ใน WSL2) ส่วน `./setup.sh --teacher` ยังไม่ทดสอบ

### ทำข้อมูลของตัวเอง
คำสั่งอยู่ใน [หัวข้อภาษาอังกฤษ](#make-your-own-data) สรุปคือ: เตรียมประโยค → ให้ VoxCPM2 พูดด้วยเสียงอ้างอิงที่คุณมีสิทธิ์ใช้ → ตรวจคุณภาพ → `prep.py` → (กังวานและอณู) `prep_ctrl.py` → ฝึก → อัด

- เสียงกังวานและอณูเรียนจากรูปภาษาพูด (เค้า มั้ย ชั้น) ให้ใช้ `make_table.py --spoken` แล้วตรวจผลด้วยตา
- อารมณ์ของเสียงมาจากคอลัมน์ `mood` และ `mode` ของข้อมูล เราไม่ได้ตรวจให้ว่าคลิปของครูฟังแล้วมีอารมณ์นั้นจริง

### ข้อจำกัดที่รู้
- ผลการฟังของเสียงเหล่านี้มาจากผู้ฟังคนเดียว
- อ่านผิดได้ โดยเฉพาะชื่อเฉพาะและคำต่างประเทศ
- ถ้าฝึกกังวานต่อด้วยข้อมูลที่มีแต่อารมณ์ปกติ ตารางอารมณ์ใหม่จะมีแต่อารมณ์ปกติ และความสามารถเรื่องอารมณ์อื่นอาจลืมไป เรายังไม่ได้ทดลอง
- คำสั่งฝึกต่อด้วยข้อมูลใหม่เป็นค่าแนะนำ เรายังไม่ได้ฝึกต่อจริงจนจบแล้วฟังผล

### ใบอนุญาตและการใช้
- โค้ด: Apache-2.0 (`LICENSE`) ไฟล์ที่ดัดแปลงจากโครงการอื่นบอกไว้ในหัวไฟล์ (`THIRD_PARTY.md`)
- น้ำหนักใน `checkpoints/`: Apache-2.0 เหมือนไฟล์เสียงที่อัดแล้ว
- พจนานุกรมของตัวอ่านข้อความบางส่วนมาจาก Wiktionary: **CC BY-SA 4.0** (`LICENSE-words.md`)
- เสียงที่ VoxCPM2 สร้างอยู่ใต้เงื่อนไขของ VoxCPM2 เอง
- **กรุณาบอกผู้ฟังว่าเป็นเสียงสังเคราะห์ และอย่าเลียนเสียงคนจริงโดยไม่ได้รับความยินยอม**

## English

A kit for people who want to train our small Thai text-to-speech voices further, or make their own in the same way. Thai text in, 24 kHz speech out.

### What is in it
`code/` the whole chain (Thai front end, teacher synthesis with VoxCPM2, quality check, alignment and features, training, packing, Rust engine), `checkpoints/` weights before packing, to train further,
`standin/` the public v0.1 package (the stand-in teacher of the self test), `setup.sh`, `selftest.sh`. The table of the voices is above.
**For now `checkpoints/` holds only `v01_xxs.pt`.** `kangwan.pt` and `anu.pt` will be added when those two voices are released; commands that name them need that. Their training code is complete, so they can be trained from zero.
The front end (`code/sprint4_tiny/stage0/frontend/thai_frontend`) is a byte-for-byte copy (without one old backup table that nothing reads): its hash is recorded in the checkpoints, and the programs warn or stop when it differs.

Each checkpoint holds the voice, the layers used only in training, and the critics of that run (they matter: the second and third Kangwan trials went on from the critics of the run before).
**Optimiser states are not included**, so going on starts new optimisers and a new batch order. All open with `torch.load(..., weights_only=True)`.

### What is not in it
The training sentences and clips (**not published**), evaluation sets, listening pages, trials, the web page and the browser front end (except what `standin/` holds), and our full quality check:
`qc_small.py` compares a recogniser's letters with the text and checks length, pauses and clipping. **It does not check tones, single wrong sounds, the speaker, or a cut-off last syllable.** Listen to a sample.
`qc_small.py` is new code, written for this kit.

### Install and test
Linux, Python 3.12 through uv, git, Node.js 18+, Rust. `./setup.sh` (add `--teacher` to make new data), then `./selftest.sh`.
To use existing copies: `PY=... TINY_UPSTREAM=... ALIGNER_DIR=... ./selftest.sh`. Outputs must lie outside a git work tree and outside `code/`.

**What was tested.** `selftest.sh` runs every program from `prep.py` to the engine, on the CPU, and checks that each checkpoint in `checkpoints/` packs to our voice file byte for byte.
The recogniser path of `qc_small.py` was tried once, on 6 clips of the stand-in voice, on the CPU. `setup.sh` without `--teacher` was tried on one PC (Linux in WSL2), followed by `selftest.sh`; `setup.sh --teacher` was not run. `gen.py` (VoxCPM2) only loaded, it made no audio. A long training from the kit was not run.

### Make your own data
```sh
P=.venv/bin/python; D=$HOME; export PYTHONPATH=$PWD/code/sprint4_tiny/stage0/frontend     # D: a folder for your data and runs, outside this kit
S1=code/sprint4_tiny/stage1; S5=code/sprint5_expressive
$P code/kit/make_table.py sentences.txt $D/mydata/table.tsv --spoken          # --spoken for Kangwan and Anu; leave it out for v0.1
.venv-teacher/bin/python $S1/synth/gen.py --text $D/mydata/table.tsv --block 1 --out $D/mydata/tts \
    --model models/voxcpm2 --ref ref.wav --ref-text ref.txt --batch 4          # same command goes on; --max-s 800 to work in turns (exit 3 = call again)
$P code/kit/qc_small.py $D/mydata/tts --text $D/mydata/table.tsv --asr-model models/qwen3-asr
$P $S1/train/prep.py $D/mydata/tts/kept.jsonl $D/mydata/data --text $D/mydata/table.tsv --eval-texts heldout.txt
$P $S5/student_ctrl/prep_ctrl.py $D/mydata/tts/kept.jsonl $D/mydata/data $D/mydata/ctrl $D/mydata/table.tsv     # Kangwan and Anu
```
- `ref.wav` + `ref.txt`: a few seconds of the voice to copy and its words. Use a voice you have the right to use.
- Feelings: columns `mood` (neutral happy sad excited cold bark), `mode` (storyteller assistant), `strength` (0 to 1.5) of the table. To get another feeling, give the teacher another reference, one run per reference.
  We do not check here that a clip sounds as its label says.
- `prep.py` stops if fewer than 95 % of the clips align; acted speech pauses more, `--min-kept 80` is what we used for it.
- `--eval-texts`: your test sentences, one per line; none may be in the training set.

### Go on from a checkpoint
`--init` reads a checkpoint once; after that `RUN/last.pt` counts, and the same command goes on (add `--max-s 840` to work in turns, `--keep 3` to keep three checkpoints).
```sh
# v0.1 size. Suggested settings, not tested by us as a real run
$P $S1/train/train_th.py --data $D/mydata/data --out $D/runs/v --size XXS --init checkpoints/v01_xxs.pt --steps 8000 --lr 1e-4 --gan-start 1 --gan-ramp 300 --teacher-hold 0 --teacher-ramp 1
# Kangwan. Settings of our last trial
$P $S5/clean_trials/train_sharp.py --data $D/mydata/ctrl --out $D/runs/k --init checkpoints/kangwan.pt --steps 12000 --lr 2e-4 --warmup 500 --critic 1.4 --gan-start 300 --gan-ramp 500
# Anu: first let the Kangwan voice speak your sentences, then train (rounded numbers from the first step)
$P code/kit/make_data_anu.py $D/mydata/anu --voice checkpoints/kangwan.pt --data $D/mydata/ctrl --texts anu_sentences.txt
$P $S5/anu/train_anu.py --data $D/mydata/anu --out $D/runs/a --size HN159 --init checkpoints/anu.pt --round-from 0 --steps 4000 --lr 1e-3 --gan-start 1 --gan-ramp 300 --teacher-hold 0 --teacher-ramp 1
```

### From zero, as we did
```sh
$P $S1/train/train_th.py --data DATA --out RUN --size XXS                                                    # v0.1 recipe: 26,000 steps, critics from 12,000
$P $S5/student_ctrl/train_ctrl.py --data CTRL --out RUN_I                                                    # Kangwan 1: 26,000 steps
$P $S5/clean_trials/train_clean.py --data CTRL --out RUN_T1 --start RUN_I  --steps 15000 --lr 2e-4 --warmup 500 --critic 1.4 --gan-start 300 --gan-ramp 500
$P $S5/clean_trials/train_sharp.py --data CTRL --out RUN_T2 --start RUN_T1 --steps 12000 --lr 2e-4 --warmup 500 --critic 1.4 --gan-start 300 --gan-ramp 500
$P $S5/anu/train_anu.py --data ANU --out RUN_A --size HN159 --steps 22000 --lr 3e-3 --gan-start 8000         # Anu
```

### Pack and speak
```sh
cargo build --release --manifest-path $S1/tinyvoice/engine/Cargo.toml --target-dir $D/runs/target; E=$D/runs/target/release/tinyvoice-engine
$P $S1/tinyvoice/tools/ids.py < sentences.txt > ids.txt
$P $S1/tinyvoice/tools/pack_voice.py RUN/ckpt_008000.pt v.bin --engine $E --ids ids.txt                                              # v0.1 size
$P $S1/tinyvoice/tools/pack_voice.py RUN/ckpt_012000.pt k.bin --preset $S5/kangwan/bare.txt --gain-db 0 --noise-db 0 --voiced-cut 6     # Kangwan
$P $S5/anu/pack_anu.py RUN/ckpt_004000.pt a.bin --voiced-cut 6                                                                       # Anu
mkdir out; $E v.bin out < ids.txt          # out/0.f32 ...: 24 kHz, 32-bit floats
```
- A v0.1-size file can replace `standin/voice.bin`; then `node standin/example/speak.mjs OUT.wav "ข้อความ"` speaks with it.
- Kangwan and Anu take 12 numbers for feeling and way of speaking (`--control a,b,...`; all 0 = neutral storyteller). `labels.choose(table, mood, mode)` in `$S5/student_ctrl/labels.py` makes them from the table in
  `checkpoint["config"]["controls"]`. The reader that does this in the browser is in the public packages of those voices, not here.

### Time and memory, from our records (RTX 4060, 8 GB, shared with other work)
| job | time | peak card memory |
|---|---|---|
| teacher synthesis, batch 4 | about 4.5 s of sound per second | 5.7 GB |
| v0.1 size, 26,000 steps | about 50 minutes | 1.2 GB |
| Kangwan part 1, 26,000 steps | 0.7 to 1.4 h | 1.4 GB |
| Kangwan part 2, 15,000 steps | about 46 minutes | 2.3 GB |
| Kangwan part 3, 12,000 steps | about 1 h | 5.6 GB |
| Anu, 22,000 steps | 1 h 48 min | 5.5 GB |

Main memory use was not recorded. `selftest.sh` uses no card.

### Known limits
- What we know about how these voices sound comes from one listener.
- They misread, above all names and foreign words.
- Going on with data of one feeling only gives a table of that feeling only, and the voice may forget the others. Not tried.
- Comments in the code mention notes and tests that are not in the kit. `thai_frontend/cer.py` needs a judge module that is not here; nothing in the kit imports it.

### Licences and use
Code Apache-2.0 (`LICENSE`); adapted files say so in their first lines (`THIRD_PARTY.md`). The front end's dictionary is partly from Wiktionary: **CC BY-SA 4.0** (`LICENSE-words.md`).
VoxCPM2's own terms apply to its output. The weights in `checkpoints/` are Apache-2.0, like the packed voices. **Label synthetic speech as synthetic, and do not clone a real person's voice without consent.**
