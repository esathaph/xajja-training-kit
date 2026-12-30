"""Fixed symbol table, pronunciation notation, and the map to the wav2vec2 espeak CTC vocabulary.

Pronunciation notation (used in the override lexicon and in error messages): syllables joined by ".", each one
onset + vowel + coda + tone digit, e.g. "sa2.wat2.diː1". Tones: 1 mid, 2 low, 3 falling, 4 high, 5 rising.
Tone 0 is never a Thai tone: upstream reads `tone_ids == 0` as "this token is silence and may last 0 frames"."""
from __future__ import annotations

import re

SPECIALS = ["<pad>", "<bos>", "<eos>", "<sp>", ",", ".", "?", "!", ";", ":", "—", "<phr>"]
# <sp> = word boundary. <phr> = a space in Thai text (phrase boundary, may or may not be a pause). It is listed as
# punctuation so that upstream align.py lets it carry a pause and does not reject the clip.
PUNCTUATION = {",", ".", "?", "!", ";", ":", "—", "<phr>"}

CONSONANTS = ["p", "pʰ", "b", "t", "tʰ", "d", "k", "kʰ", "tɕ", "tɕʰ", "ʔ", "f", "s", "h", "m", "n", "ŋ", "r", "l", "w", "j"]
VOWELS = ["i", "iː", "e", "eː", "ɛ", "ɛː", "ɯ", "ɯː", "ɤ", "ɤː", "a", "aː", "u", "uː", "o", "oː", "ɔ", "ɔː", "ia", "ɯa", "ua"]
# Append only: changing the order invalidates every checkpoint and every stored array.
SYMBOLS: list[str] = SPECIALS + CONSONANTS + VOWELS
SYMBOL_TO_ID: dict[str, int] = {s: i for i, s in enumerate(SYMBOLS)}
PHONE_SET: set[str] = set(CONSONANTS + VOWELS)
VOWEL_SET: set[str] = set(VOWELS)

TONE_NAMES = {1: "mid", 2: "low", 3: "falling", 4: "high", 5: "rising"}
N_TONES = 6             # 0 = silence, 1..5 = Thai tones (ViModelConfig.n_tones)
ONSET, NUCLEUS, CODA, NONSYL = 0, 1, 2, 3


class UnknownSymbolError(ValueError):
    """A phone, tone or mark that is not in the fixed table."""


def encode(symbols) -> list[int]:
    try:
        return [SYMBOL_TO_ID[s] for s in symbols]
    except KeyError as e:
        raise UnknownSymbolError(f"symbol {e.args[0]!r} is not in the table") from None


_alt = lambda xs: "|".join(sorted(xs, key=len, reverse=True))
_SYL = re.compile(rf"^({_alt(CONSONANTS)})([rlw]?)({_alt(VOWELS)})((?:{_alt(CONSONANTS)})*)([1-5])$")
_CONS = re.compile(_alt(CONSONANTS))
Syllable = tuple  # ((phone, syl_pos), ...), tone


def parse_syllable(s: str) -> Syllable:
    m = _SYL.match(s)
    if not m:
        raise UnknownSymbolError(f"cannot read syllable {s!r} (want onset+vowel+coda+tone 1-5, e.g. 'kʰaːw3')")
    onset, glide, vowel, coda, tone = m.groups()
    phones = [(onset, ONSET)] + ([(glide, ONSET)] if glide else []) + [(vowel, NUCLEUS)]
    return tuple(phones + [(c, CODA) for c in _CONS.findall(coda)]), int(tone)


def parse_pron(pron: str) -> list[Syllable]:
    return [parse_syllable(s) for s in pron.split(".")]


def format_pron(syllables) -> str:
    return ".".join("".join(p for p, _ in phones) + str(tone) for phones, tone in syllables)


# --- phones -> facebook/wav2vec2-lv-60-espeak-cv-ft labels (vocab.json at revision ae45363b, 392 labels) ---------
# Label names are checked against the vocabulary in the tests. How well the model hears them in THAI is NOT tested
# (needs the 1.2 GB weights and Thai audio): that is the Stage 2 alignment gate.
ALIGNER_MAP: dict[str, list[str]] = {p: [p] for p in CONSONANTS + VOWELS}
ALIGNER_SUBSTITUTES: dict[str, tuple[list[str], str]] = {   # phone -> (labels used instead, reason)
    "tɕʰ": (["tɕh"], "same sound, other spelling: the vocabulary writes the aspirated alveolo-palatal as 'tɕh'"),
    "ɯː": (["ɯ"], "no long ɯ; same quality, CTC spans do not need length"),
    "ɤ": (["ə"], "no ɤ; nearest central vowel, same choice as upstream for Vietnamese ơ"),
    "ɤː": (["ə"], "no ɤː and no əː; as above ('ɜː' is the alternative)"),
    "ia": (["iə"], "no plain 'ia' label; 'iə' exists and is the same centring diphthong"),
    "ɯa": (["ɯ", "ə"], "no label; two labels collapse to one token, as upstream does for Vietnamese ươ"),
    "ua": (["u", "ə"], "no toneless 'ua'/'uə' label; two labels, as upstream does for Vietnamese uô"),
}
ALIGNER_MAP.update({p: labels for p, (labels, _) in ALIGNER_SUBSTITUTES.items()})
