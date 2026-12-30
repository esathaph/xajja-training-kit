# Word tables of this kit
The tables `code/sprint4_tiny/stage0/frontend/thai_frontend/*.tsv` and the file `standin/words/words.bin` are shared under **CC BY-SA 4.0**. They hold the same data; the text below was written for `words.bin` and its sources hold for the tables too.
FastThaiG2P itself is installed by `setup.sh`, not copied here.

# Word data (`words.bin`): licence and sources

`words.bin` tells the program which Thai words exist, how often they occur and how they are read: 59,345 words.

**Licence: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)**
<https://creativecommons.org/licenses/by-sa/4.0/> (full text: <https://creativecommons.org/licenses/by-sa/4.0/legalcode>)

You may copy, change and sell it. You must give credit, link to the licence, say what you changed, and share a changed version of this data under the same or a
compatible licence. It comes without warranty (section 5 of the licence). This licence is for `words.bin`, and for the word readings
copied from the same data into the test files `code/tinyfront/tests/` on the model page. The voice and the code are under Apache-2.0 (`LICENSE`).

## Credit line to copy
> Word data of Xajja TTS (Xajja TTS project, 2026), adapted from Wiktionary (by its contributors) and FastThaiG2P. CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/

Nobody named here has endorsed Xajja TTS.

## Where the data comes from
| part | source | terms at the source |
|---|---|---|
| Readings of about 13,000 words (13,020 entries are marked `wiktionary` in FastThaiG2P; we replaced 79 of them) | **Wiktionary contributors**: Thai entries of English Wiktionary, taken by FastThaiG2P from the Thai extract at <https://kaikki.org/dictionary/Thai/> | CC BY-SA 4.0 and GFDL |
| About 950 of our corrections name a page of Thai or English Wiktionary, and 6 a page of Wikipedia | **Wiktionary and Wikipedia contributors** | CC BY-SA 4.0 (and GFDL) |
| Word list, and most other readings (written by a language model, Claude Opus 4.6, as FastThaiG2P states) | FastThaiG2P 0.1.0, commit `e739b07101fe4bd62ed2efb48361b7680bc3d330`, <https://github.com/awslabs/FastThaiG2P>. Its notice: "Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved." | Apache-2.0 (text in `LICENSE`) |
| Word frequencies (Thai National Corpus) and a word list used for abbreviations | PyThaiNLP 5.4.1, files `tnc_freq.txt` and `words_th.txt`, <https://github.com/PyThaiNLP/pythainlp> | CC0 1.0, according to its `corpus_license.md` |
| Other corrections, and 36 everyday English words in Thai spelling | Xajja TTS project. About 130 corrections name the dictionary of the Royal Society of Thailand as the reference for a single reading | shared here under CC BY-SA 4.0 |

FastThaiG2P does not say where the spellings in its word list come from.

## How to find the source of a word
- **Entry and its authors:** `https://en.wiktionary.org/wiki/WORD` or `https://th.wiktionary.org/wiki/WORD`, with the Thai word in place of `WORD`. "View history" on the page lists the authors.
- **Wiktionary or not:** in FastThaiG2P at the commit above, `data/ipa_metadata.json` gives a `source` for each word: `wiktionary`, `generated` or `manual`. The Wiktionary readings alone are in `data/sources/wiktionary_ipa.json`.
- `words.bin` itself does not mark the source of each word.

## What was changed
1. FastThaiG2P took the pronunciation (IPA) out of the Wiktionary entries and kept the words of its own list. Meanings and examples are not included.
2. We rewrote the IPA in our own notation: initial, vowel, final and tone 1 to 5 of each syllable.
3. We put 1,211 readings of our own over it, dropped 1,468 whole-word readings so that the word is read from its parts, and replaced 1,085 more. Most were found by rules and written by an AI agent. **A person has checked 20 of the 1,211; nobody has checked the other lists in full.**
4. We added the frequencies and packed everything into one binary file. Readings that follow from the spelling or from the parts of a word are not stored but worked out again when the file is opened.

## Format
Five parts, each a raw LZMA stream: words; one byte for each word that says how to get its reading; counts; stored readings; tables. A program that reads it is `code/tinyfront/src/words.rs` on the model page.
There is no technical lock on the data.
