"""Thai front end for the TinyVoca-Vi student: text -> (phoneme_ids, tone_ids, syl_pos, stress).

    from thai_frontend import phonemize
    utt = phonemize("ราคา 2,500 บาท")

The names TinyVoca-Vi imports from its own g2p.py (SYMBOLS, PHONE_SET, PUNCTUATION, ALIGNER_MAP, TokenizedUtterance,
phonemize, normalize_text, number_to_words, stress_features) are all exported here; see ../PORT_NOTES.md."""
from .g2p import (DOUBTS, G2PError, Reading, TokenizedUtterance, Word, legal_readings, mark_pause, phonemize, read_respelled, respell, respell_pron,
                  stress_features, syllable_count)
from .normalize import NormalizeError, manifest_fields, normalize_text, number_to_words, teacher_text
from .symbols import (ALIGNER_MAP, ALIGNER_SUBSTITUTES, N_TONES, PHONE_SET, PUNCTUATION, SPECIALS, SYMBOL_TO_ID,
                      SYMBOLS, TONE_NAMES, VOWEL_SET, UnknownSymbolError, encode, format_pron, parse_pron)
