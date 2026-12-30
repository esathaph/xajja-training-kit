# Work of others in this kit
Not legal advice. `standin/THIRD_PARTY.md` lists what is inside the public v0.1 package in `standin/`.

| part | licence | what is here |
|---|---|---|
| [TinyVoca-Vi](https://github.com/datmt/tiny-voca-vi), commit `5a9bbbc` | Apache-2.0, no NOTICE file | not copied; `setup.sh` fetches it. `align_th.py`, `prep.py`, `train_th.py`, `train_clean.py`, `net_anu.py` hold adapted parts and say so in their first lines |
| [tiny-voca](https://github.com/n4ze3m/tiny-voca), commit `61b258f` | Apache-2.0, no NOTICE file, copyright Muhammed Nazeem | not copied; fetched by `setup.sh` |
| Front end dictionary files (`thai_frontend/*.tsv`) | partly from Wiktionary: CC BY-SA 4.0 (and GFDL), see `LICENSE-words.md` | copied into the kit |
| [FastThaiG2P](https://github.com/awslabs/FastThaiG2P) | Apache-2.0, NOTICE: "Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved." | installed by `setup.sh`; its words are inside `standin/words/words.bin` |
| [PyThaiNLP](https://github.com/PyThaiNLP/pythainlp) 5.4.1 | code Apache-2.0, the data used CC0 | installed |
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | Apache-2.0 (tag of its card); the card forbids impersonation, fraud and disinformation and asks for AI-made content to be labelled | not copied. `batch_teacher.py` calls and follows its layers |
| [wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) (aligner) | Apache-2.0 (tag of its card) | not copied |
| [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) (quality check) | Apache-2.0 | not copied |
| [torchfcpe](https://github.com/CNChTu/FCPE) (pitch) | MIT | installed |
