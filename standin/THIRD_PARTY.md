# Work of others in and behind Xajja TTS

Checked on 27 December 2026. Not legal advice. "Ships" means that a part of it is in the files we give out.

## 1. Ships
| part | licence | copyright line at the source | what of it ships |
|---|---|---|---|
| **Wiktionary**, <https://www.wiktionary.org/>; 6 readings from Wikipedia | CC BY-SA 4.0 (and GFDL) | the contributors, named in the history of each page | readings of about 13,000 words and some corrections, inside `words.bin`: see `words/LICENSE.md` |
| **FastThaiG2P** 0.1.0, <https://github.com/awslabs/FastThaiG2P> | Apache-2.0, with a NOTICE file (section 3) | Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved. | its word list and readings, changed, inside `words.bin`. None of its code |
| **PyThaiNLP** 5.4.1, <https://github.com/PyThaiNLP/pythainlp> | the two data files: CC0 1.0; the code: Apache-2.0, no NOTICE file | Copyright 2016-2026 PyThaiNLP Project; frequencies from the Thai National Corpus | word frequencies and abbreviation words inside `words.bin`; the rules for Thai character clusters of `pythainlp/tokenize/tcc.py`, rewritten in Rust, in `tinyfront.wasm.gz` and `code/tinyfront/src/words.rs`. That file credits Jakkrit TeCho (TCC), Wittawat Jitkrittum (grammar) and Korakot Chaovavanich (Python code), and follows rules by Theeramunkong et al., 2000 |
| **TinyVoca-Vi**, <https://github.com/datmt/tiny-voca-vi>, commit `5a9bbbc` | Apache-2.0, no NOTICE file | none given in the repository | the design of the network. `voice.bin` holds our weights, trained with its recipe; `engine.wasm.gz` computes the same kind of network, written anew in Rust |
| **tiny-voca**, <https://github.com/n4ze3m/tiny-voca>, commit `61b258f` | Apache-2.0, no NOTICE file | Copyright Muhammed Nazeem (as TinyVoca-Vi states it; `CITATION.cff` names the same author, 2026) | TinyVoca-Vi is built on it; we also used its loss functions in training |
| **Letter-to-sound rules for English**: Elovitz, Johnson, McHugh and Shore, NRL Report 7948, 1976, in John A. Wasser's C version of 1985 | public domain, as the C version states | none | the starting point of the rules for Latin letters in `tinyfront.wasm.gz`; many were changed or added |
| **Rust standard library** (`core`, `alloc`), <https://github.com/rust-lang/rust> | MIT or Apache-2.0; we use it under Apache-2.0. Character tables: Unicode-3.0 (section 5) | The Rust Project Developers; Copyright © 1991-2024 Unicode, Inc. | small compiled parts in the two `.wasm.gz` files |
| **compiler-builtins**, <https://github.com/rust-lang/compiler-builtins> | MIT and Apache-2.0 with LLVM exception (section 4) | Copyright (c) 2009-2016 by the contributors listed in CREDITS.TXT (of LLVM compiler-rt) | helper routines that the Rust compiler may put into the two `.wasm.gz` files |

The full text of Apache-2.0 is in `LICENSE`.

**What we changed** (Apache-2.0, section 4b). TinyVoca-Vi and tiny-voca: Thai sounds and tones, one voice, smaller layers, weights rounded to 8 and 4 bits, a new engine in Rust that speaks piece by piece, less noise in voiced sounds, a small
room and a limiter. FastThaiG2P: see `words/LICENSE.md`. PyThaiNLP: the cluster rules were rewritten in Rust. The Rust library is unchanged.

## 2. Used to make the voice, does not ship
| part | licence | used for |
|---|---|---|
| **VoxCPM2**, <https://huggingface.co/openbmb/VoxCPM2>, revision `7936080b` | Apache-2.0 | made all the training speech. Its card forbids "impersonation, fraud, or disinformation" and says that AI-generated content "should be clearly labeled" |
| Sentences of **Mozilla Common Voice**, Thai | CC0 1.0; the download terms ask not to host the data set again | texts of 4,899 of the 5,918 training clips. No recording of Common Voice was used. **We do not publish the sentences** |
| **pythainlp/thailaw**, <https://huggingface.co/datasets/pythainlp/thailaw> | CC0 1.0 | texts of 669 clips. The other 350 texts were written for this project by an AI agent |
| **Qwen3-ASR-1.7B**, <https://huggingface.co/Qwen/Qwen3-ASR-1.7B> | Apache-2.0 | left out faulty clips; measured letter errors |
| **wav2vec2-lv-60-espeak-cv-ft**, <https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft> | Apache-2.0 | found the length of each sound; left out clips with wrong sounds |
| **WavLM** (`wavlm-base-plus-sv`), <https://huggingface.co/microsoft/wavlm-base-plus-sv> | its card points to CC BY-SA 3.0 | left out clips that sounded like another speaker |
| **torchfcpe**, <https://github.com/CNChTu/FCPE> | MIT, copyright 2023 CN_ChiTu | measured the pitch of the training speech |
| Thai acoustic model of the **Montreal Forced Aligner** 3.0.0 | CC BY 4.0 | a check of the sound lengths |
| **TLTK**, <https://pypi.org/project/tltk/> | version 1.15: MIT, copyright 2018-2026 Dept of Linguistics, Chulalongkorn University. The older copy inside FastThaiG2P has a 3-clause BSD text in its header | cross-check of tones, and rules for unlisted words while the voice was being made |

## 3. NOTICE of FastThaiG2P
```
Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
```

## 4. MIT licence (compiler-builtins)
```
Copyright (c) 2009-2016 by the contributors listed in CREDITS.TXT
(https://github.com/llvm/llvm-project/blob/main/compiler-rt/CREDITS.TXT)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 5. Unicode licence v3 (character tables of the Rust library)
```
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2024 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```
