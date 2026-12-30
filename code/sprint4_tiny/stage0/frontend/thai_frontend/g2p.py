"""Normalised Thai text -> words -> syllables with tones -> the parallel token streams TinyVoca-Vi trains on.

Order of authority for a word: override lexicon, FastThaiG2P dictionary, letter names (vowel-less acronyms such as ปชป),
our direct spelling rule for one regular syllable (syllable.py), FastThaiG2P rule fallback. TLTK never supplies a pronunciation; with check=True it only flags words whose tones it reads
differently (tones and syllable count are compared, not consonants and vowels)."""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .normalize import THAI_LETTERS, WB, NormalizeError, normalize_text
from .segment import Segmenter
from .syllable import read_respelling, read_unknown, respell_syllable, same_but_length
from .symbols import (NONSYL, PHONE_SET, VOWEL_SET, UnknownSymbolError, encode, format_pron, parse_pron)

LEXICON_PATH = Path(__file__).with_name("override_lexicon.tsv")
VARIANTS_PATH = Path(__file__).with_name("variants.tsv")
FIXES_PATH = Path(__file__).with_name("dictionary_fixes.tsv")


class G2PError(ValueError):
    """A word got no usable pronunciation. Fix: add it to override_lexicon.tsv."""


@dataclass
class Word:
    text: str
    syllables: list                 # [((phone, syl_pos), ...), tone]
    source: str                     # override | dictionary | letters | spelling | rules | repeat
    tltk: str = "not_checked"       # agree | disagree | no_answer | not_checked (check off, or approved by the owner)
    tltk_tones: tuple = ()
    odd_tone: bool = False          # a dead syllable with mid or rising tone: impossible by Thai spelling rules
    doubt: str = ""                 # why a person should look before this word is used for training (see DOUBTS)
    start: int = -1                 # index of its first token in TokenizedUtterance.symbols

    @property
    def tones(self) -> tuple:
        return tuple(t for _, t in self.syllables)

    @property
    def pron(self) -> str:
        return format_pron(self.syllables)


DOUBTS = {
    "letter_name_ending": "the rule fallback ended the word in a bare Cɔː although it has no อ: probably a final consonant (จ่าน -> จา-นอ)",
    "bound_first_part": "a part such as ราช พุทธ บรม stands right before another word and the pair is in no list: the linking syllable (ราด-ชะ-) is probably lost",
    "bound_form_alone": "a form that exists only inside compounds (พัฒน, ศิลป) with nothing after it: its linking syllable is probably not said",
    "repeat_part": "ๆ after a compound: only its last part is repeated (ของเก่าๆ -> ของเก่า เก่า)",
    "repeat_whole": "ๆ after a word of several syllables: the whole word is repeated",
}


@dataclass
class TokenizedUtterance:           # first six fields: same names, order and types as upstream
    symbols: list[str]
    phoneme_ids: list[int]
    tone_ids: list[int]
    syl_pos: list[int]
    stress: list[int]               # always 0; upstream uses it only for foreign words in Vietnamese
    normalized_text: str
    words: list[Word] = field(default_factory=list)


# ---------------------------------------------------------------- FastThaiG2P
_TONE = {"˧": "1", "˨˩": "2", "˥˩": "3", "˦˥": "4", "˩˩˦": "5"}
_IPA = [("t͡ɕ", "tɕ"), ("ia̯", "ia"), ("ɯa̯", "ɯa"), ("ua̯", "ua"), ("̚", "")]


def _from_fastthai(ipa: str) -> list:
    """'/sa˨˩.wat̚˨˩/' -> syllables. The coda ʔ is dropped: it only ever closes a short open vowel at the end of a word,
    so it adds no information, and the dictionary writes it inconsistently inside compounds."""
    out = []
    for syl in re.split(r"[./ ]+", ipa.strip("/ ")):
        m = re.fullmatch(r"(.*?)(˩˩˦|˨˩|˥˩|˦˥|˧)", syl)
        if not m:
            raise UnknownSymbolError(f"no tone in {syl!r} of {ipa!r}")
        seg = m.group(1).replace("\\", "")                    # the rule fallback leaves a backslash in ɤ
        for a, b in _IPA:
            seg = seg.replace(a, b)
        out.append(re.sub(r"(?<=.)ʔ$", "", seg) + _TONE[m.group(2)])
    return parse_pron(".".join(out))


# Words of several parts that are said twice as a whole before ๆ (agent's list, not from a source).
REPEATED_WHOLE = set("จริงจัง ธรรมดา พอดี ปกติ ทันที บางที บางครั้ง บางคน ทุกวัน ทุกคน วันนี้ แบบนี้ อย่างนี้ อย่างนั้น แบบนั้น คนนี้ คนนั้น ที่นี่ ที่นั่น".split())

# Letter names, built from the consonant's sound and class: the rule fallback misreads some of them (ชอ -> ชอ-อะ).
_HIGH_CLASS = set("ขฃฉฐถผฝศษสห")
_LETTER_ONSET = dict(zip("กขฃคฅฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ",
                         "k kʰ kʰ kʰ kʰ kʰ ŋ tɕ tɕʰ tɕʰ s tɕʰ j d t tʰ tʰ tʰ n d t tʰ tʰ tʰ n b p pʰ f pʰ f pʰ m j r l w s s s h l ʔ h".split()))
LETTER_PRON = {c: parse_pron(f"{o}ɔː{5 if c in _HIGH_CLASS else 1}") for c, o in _LETTER_ONSET.items()}
LETTER_PRON |= {"ฤ": parse_pron("rɯ4"), "ฦ": parse_pron("lɯ4")}
_LETTER_NAMES = {THAI_LETTERS[c]: LETTER_PRON[c] for c in LETTER_PRON}


# Words that take a linking syllable before another word, although our stand-alone reading has none. Each has such a bound
# reading in Wiktionary (ราช: ราด-ชะ-); ราช พุทธ บรม มาตร รัช จักร also in the Royal Society dictionary. The choice of words is an
# agent's: ordinary words with a bound reading (รัฐ ชาติ สุข ธรรม เกียรติ เพชร) are left out, they mostly stand alone.
BOUND_FIRST = set("""ราช พุทธ บรม มาตร ลักษณ เถร วาท ไชย สุวรรณ วรรณ พรรณ พรหม ประทุษ พนัส ภัทร พิบัติ ศต เชษฐ ปทุม ปฐม ธัญ ธน นพ จิตร วาริช
สกล บวร อมร เกตุ สุพรรณ จุล สมุทร อรรถ บรรพ สรรพ ทิพ กาฬ ยโสธร กันทร มฤค พาฬ คช หัส นภ วรรษ กรรณ สัจ อุทก ชล ทศ ญาณ
หรรษ สัมพันธ วาทย ปัญจม เบญจม ฉัฐ อัฐม หิม วสันต ธุดงค ไปรษณีย ศัพท มยุร บุพ แพทย อาทิตย อักขร ปกิณก ศานต นิรันตร อิสริย โอษฐ พงศ
พักตร หงส โภชน ทัณฑ จริย บิณฑ ดุลย พิชย วิชย ณัฐ รัช จักร ยุทธ""".split())
# Forms that already carry their linking syllable in our lists and are no words of their own.
BOUND_ONLY = set("""ศาสตร มนุษย เศรษฐ โมฆ พัฒน อัจฉริย รัตน พันธ พันธุ ทัศน อนันต พจน วัฒน ทิพย ศักดิ สมณ อัศว ภาว ประดิษฐ ทรัพย พฤกษ ศิร ศัลย พยัคฆ
สังฆ จิตต สัตว มรณ อารย วงศ วิศว พรรษ หัตถ สิงห ภัณฑ ประสิทธิ ทันต ศิลป สัตย สวัสดิ ปัญจ เบญจ นิตย พาณิชย กาญจน ทุร พัชร ธีร""".split())
# A word after which a compound is not possible: ชาวพุทธ|ที่, คุณภัทร|ก็.
_NOT_A_PART = set("""จะ ไม่ คือ ได้ มี ทำ เป็น ต้อง กำลัง ก็ อาจ ที่ และ ใน ให้ หรือ ของ จาก ตาม นี้ นั้น นี่ ด้วย ว่า ซึ่ง อยู่ ไป มา แล้ว ไหน ใด โดย กับ ต่อ อื่น
ยัง เขา เรา ผม มาก กัน ไว้ ถึง เพื่อ เลย ขึ้น ลง เอง อย่าง แต่ ทั้ง ทั้งหมด ทุก เมื่อ จึง ถูก ครับ ค่ะ คะ นะ""".split())


class _Stateless:
    """The vendored TLTK rules (and TLTK itself) count every pair of syllables they have not met before (compute_colloc), and
    those counts change how later words are cut: เวนเกอร์ got two readings in one run. Here a call works on a layer over the loaded
    counts, and the layer is thrown away. So a reading depends on the word alone."""

    class _Layer(dict):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def __missing__(self, key):
            return self.base.get(key, 0)

    def __init__(self, module, function):
        self.module, self.function = module, function

    def __call__(self, *args):
        m = self.module
        kept = m.BiCount, m.Count, m.TotalWord
        m.BiCount, m.Count = self._Layer(kept[0]), self._Layer(kept[1])
        try:
            return self.function(*args)
        finally:
            m.BiCount, m.Count, m.TotalWord = kept


class _Engine:
    def __init__(self, lexicon_path: Path, fixes_path: Path | None = FIXES_PATH):
        from fastthaig2p import G2P                                  # Apache-2.0, see requirements.txt
        from fastthaig2p import _th2ipa
        from fastthaig2p.fallback import fallback_g2p
        base = G2P()
        self.ipa, self.rules = dict(base._ipa), _Stateless(_th2ipa, fallback_g2p)
        self.fixed = {}
        for word, action, pron in load_fixes(fixes_path) if fixes_path else ():
            if action == "drop":                                      # a wrong entry for a phrase: its parts are read instead
                self.ipa.pop(word, None)
            else:
                self.fixed[word] = parse_pron(pron)
        self.lexicon, self.owner_ok = load_lexicon(lexicon_path, self)
        thai = re.compile("[ก-ฮะ-ู็-์เ-ๅ]+")
        self.segment = Segmenter({w for w in self.ipa if thai.fullmatch(w)} | set(_LETTER_NAMES),
                                 boost=[w for w in self.lexicon if w not in self.ipa])   # a corrected reading must not change the split
        # ... unless the split would lose the correction (ไทยธรรม cut into ไทย|ธรรม is never ไท-ยะ-ทำ)
        lost = [w for w, syl in self.lexicon.items() if w in self.ipa and w in self.segment.cost
                and len(cut := self.segment(w)) > 1 and [x for t, _ in cut for x in self.look_up(t)[0]] != syl]
        self.segment.raise_to_boost(lost)

    def _rules(self, word: str) -> list:
        """FastThaiG2P's rule fallback with two repairs."""
        ipa = self.rules(word)
        # 1. It answers tone '8' for marks the spelling rules do not allow (มั๊ย โน๊ต ฟรุ้ต). Writers mean the high tone
        #    there; ่ on a dead mid-class syllable (ป่ะ) means low.
        if "8" in ipa:
            tone = "˦˥" if re.search("[้๊]", word) else "˨˩" if "่" in word else "8"
            ipa = ipa.replace("8˧", tone).replace("8", tone)
        syl = _from_fastthai(ipa)
        # 2. It reads some silent leading ห as a syllable (หย่าง -> หอ-ย่าง). Read the word without ห, then give the
        #    first syllable the high-class tone: 1->5, 3->2, 4->3 (4->2 when the syllable is dead).
        if format_pron(syl[:1]) == "hɔː5" and re.match("[เแโไใ]?ห[งญนมยรลว]", word):
            (phones, tone), *rest = self._rules(word.replace("ห", "", 1))
            syl = [(phones, {1: 5, 3: 2, 4: 2 if _dead(phones) else 3}[tone])] + rest
        return syl

    def _respelled(self, part: str) -> tuple:
        """One hand-written syllable. If it is itself a dictionary word (ได้, น้ำ), that word's vowel length is used."""
        syl = read_respelling(part, by_hand=True)
        try:
            known = _from_fastthai(self.ipa.get(part, ""))
        except UnknownSymbolError:
            return syl
        return known[0] if len(known) == 1 and same_but_length(known[0], syl) else syl

    def look_up(self, word: str) -> tuple[list, str]:
        if word in self.lexicon:
            return self.lexicon[word], "override"
        if word in self.fixed:
            return self.fixed[word], "override"
        try:
            if word in _LETTER_NAMES:
                return _LETTER_NAMES[word], "letters"
            if word in self.ipa:
                return _from_fastthai(self.ipa[word]), "dictionary"
            if re.fullmatch("[ก-ฮ]{1,6}", word) and not re.search("ฤ.|รร|.อ", word):
                return [s for c in word for s in LETTER_PRON[c]], "letters"
            direct = read_unknown(word)
            return ([direct], "spelling") if direct else (self._rules(word), "rules")
        except (UnknownSymbolError, KeyError, IndexError, ValueError, TypeError, AttributeError) as e:
            raise G2PError(f"no pronunciation for {word!r}: {e}") from None


    def last_part(self, word: str) -> str:
        """The part ๆ repeats: เก่า for ของเก่า, the word itself for ธรรมดา. A cut counts only when both sides are known words
        whose own readings, joined, give the reading of the whole."""
        syl, _ = self.look_up(word)
        if len(syl) < 2 or word in REPEATED_WHOLE:
            return word
        known = lambda w: len(w) > 1 and (w in self.lexicon or w in self.ipa)
        for i in range(len(word) - 2, 1, -1):                             # the shortest known ending wins
            head, tail = word[:i], word[i:]
            if known(tail) and known(head):
                parts = self.look_up(head)[0] + self.look_up(tail)[0]
                if len(parts) == len(syl) and all(map(same_but_length, parts, syl)):
                    return tail
        return word


def load_fixes(path: Path) -> list[tuple[str, str, str]]:
    """[(word, drop | read, pronunciation)] for wrong dictionary entries, made by ../build_fixes.py. The override lexicon beats it."""
    rows = [line.split("\t")[:3] for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip() and line[0] != "#"]
    bad = [r for r in rows if r[1] not in ("drop", "read") or (r[1] == "read") != bool(r[2])]
    if bad or len({r[0] for r in rows}) != len(rows):
        raise G2PError(f"{path}: bad or repeated rows {bad[:3]}")
    return [tuple(r) for r in rows]


def load_lexicon(path: Path, engine: "_Engine") -> tuple[dict[str, list], set[str]]:
    """({word: syllables}, words the owner has approved). Columns: word, pronunciation, status, note. The pronunciation is either our notation (sa2.wat2.diː1) or a
    Thai respelling with one plain syllable between hyphens (สะ-หวัด-ดี), which a Thai speaker can write without IPA."""
    out, owner_ok = {}, set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        word, pron, status = (c.strip() for c in (line + "\t\t").split("\t")[:3])
        if status == "owner_ok":
            owner_ok.add(word)
        if word in out:
            raise G2PError(f"{path}:{n}: {word!r} is listed twice")
        try:
            if re.search("[ก-ฮ]", pron):
                try:
                    out[word] = [engine._respelled(p) for p in pron.split("-")]
                except (ValueError, KeyError) as e:
                    raise G2PError(f"each part between hyphens must be one plain syllable: {e}") from None
            else:
                out[word] = parse_pron(pron)
        except (UnknownSymbolError, G2PError) as e:
            raise G2PError(f"{path}:{n}: {word!r}: {e}") from None
    return out, owner_ok


@lru_cache(maxsize=2)
def _engine(path: Path = LEXICON_PATH) -> _Engine:
    return _Engine(path)


def _dead(phones) -> bool:
    """Ends in p t k or in a short open vowel."""
    last = phones[-1][0]
    return last in ("p", "t", "k") or (last in VOWEL_SET and "ː" not in last and last not in ("ia", "ɯa", "ua"))


def _odd_tone(syllables) -> bool:
    return any(_dead(phones) and tone in (1, 5) for phones, tone in syllables)


# ---------------------------------------------------------------- TLTK cross-check
@lru_cache(maxsize=1)
def _tltk():
    import tltk
    return _Stateless(tltk.nlp, tltk.nlp.th2ipa)


@lru_cache(maxsize=200_000)
def tltk_tones(word: str) -> tuple:
    """Tone digits (1-5) TLTK gives the word, () if it gives none."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            raw = _tltk()(word)
        except Exception:  # noqa: BLE001  (TLTK raises many types on input it cannot parse)
            return ()
    syl = [p for p in re.split(r"[.\s+]+", re.sub("<[^>]*>", " ", raw)) if p]
    if not syl or not all(p[-1] in "12345" for p in syl):
        return ()
    return tuple(int(p[-1]) for p in syl)


# ---------------------------------------------------------------- text -> tokens
def _words(chunk: str, eng: _Engine, check: bool) -> list[Word]:
    out: list[Word] = []
    for piece in re.findall(f"ๆ+|[^ๆ{WB}]+", chunk):
        if piece[0] == "ๆ":                                  # repeats the last word only: วันหนึ่งๆ -> วัน หนึ่ง หนึ่ง
            if not out:
                raise G2PError("ๆ with no word before it")
            p = out[-1]
            part = eng.last_part(p.text)
            syl = eng.look_up(part)[0]
            doubt = "repeat_part" if part != p.text else "repeat_whole" if len(syl) > 1 else ""
            out += [Word(part, syl, "repeat", p.tltk, p.tltk_tones[-len(syl):], _odd_tone(syl), doubt) for _ in piece]
            continue
        cut = [tok for tok, _ in eng.segment(piece)]
        for tok, after in zip(cut, cut[1:] + [""]):
            syl, source = eng.look_up(tok)
            if not syl:
                raise G2PError(f"empty pronunciation for {tok!r}")
            w = Word(tok, syl, source, odd_tone=_odd_tone(syl))
            if source == "rules" and "อ" not in tok and format_pron(syl[-1:])[-3:-1] == "ɔː":
                w.doubt = "letter_name_ending"
            elif tok in BOUND_FIRST and after and after not in _NOT_A_PART:
                w.doubt = "bound_first_part"
            elif tok in BOUND_ONLY and (not after or after in _NOT_A_PART):
                w.doubt = "bound_form_alone"
            if check and tok not in eng.owner_ok:
                w.tltk_tones = tltk_tones(tok)
                w.tltk = "no_answer" if not w.tltk_tones else "agree" if w.tltk_tones == w.tones else "disagree"
            out.append(w)
    return out


def phonemize(text: str, check: bool = False, lexicon: Path = LEXICON_PATH, readings: dict[int, str] | None = None) -> TokenizedUtterance:
    """Raises NormalizeError (cannot be read out), G2PError (no pronunciation) or UnknownSymbolError (not in the table).
    readings={index in .words: pronunciation} sets a word to another of its legal_readings(), for a label that follows the audio."""
    readings = dict(readings or {})
    norm = normalize_text(text)
    eng = _engine(Path(lexicon))
    symbols, tones, positions, words = ["<bos>"], [0], [NONSYL], []

    def mark(s: str) -> None:
        symbols.append(s), tones.append(0), positions.append(NONSYL)

    for chunk in re.findall(r"[,.?!;:—] ?| |[^ ,.?!;:—]+", norm):
        if chunk[0] in " ,.?!;:—":
            mark("<phr>" if chunk == " " else chunk[0])
            continue
        for w in _words(chunk, eng, check):
            if symbols[-1] in PHONE_SET:
                mark("<sp>")
            w.start = len(symbols)
            pron = readings.pop(len(words), None)
            if pron is not None:
                if pron not in [r.pron for r in legal_readings(w.text, lexicon)]:
                    raise G2PError(f"{pron!r} is not a listed reading of {w.text!r}")
                w.syllables = parse_pron(pron)
                w.odd_tone = _odd_tone(w.syllables)
            words.append(w)
            for phones, tone in w.syllables:
                if tone not in (1, 2, 3, 4, 5):
                    raise UnknownSymbolError(f"tone {tone!r} in {w.text!r}")
                for ph, pos in phones:
                    symbols.append(ph), tones.append(tone), positions.append(pos)
    mark("<eos>")
    if not words:
        raise G2PError(f"no words in {text!r}")
    if readings:
        raise G2PError(f"readings for words that do not exist: {sorted(readings)}")
    return TokenizedUtterance(symbols, encode(symbols), tones, positions, [0] * len(symbols), norm, words)


@dataclass(frozen=True)
class Reading:
    pron: str                       # our notation
    source: str                     # "default" (what phonemize uses) or where the variant is listed


@lru_cache(maxsize=1)
def _variants() -> dict[str, list[Reading]]:
    out: dict[str, list[Reading]] = {}
    for n, line in enumerate(VARIANTS_PATH.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip() and not line.startswith("#"):
            word, pron, _, _, source = line.split("\t")[:5]
            if format_pron(parse_pron(pron)) != pron or any(r.pron == pron for r in out.get(word, [])):
                raise G2PError(f"{VARIANTS_PATH}:{n}: bad or repeated reading of {word!r}")
            out.setdefault(word, []).append(Reading(pron, source))
    return out


def legal_readings(word: str, lexicon: Path = LEXICON_PATH) -> list[Reading]:
    """All listed readings of one word as phonemize cuts it: ours first, then those of variants.tsv, which differ from it only in a
    linking syllable (มูน-ค่า, มูน-ละ-ค่า) or a linking coda (นิ-ติ, นิด-ติ). One entry means that no variant is LISTED, not that none exists."""
    own = format_pron(_engine(Path(lexicon)).look_up(word)[0])
    return [Reading(own, "default")] + [r for r in _variants().get(word, []) if r.pron != own]


def stress_features(utt: TokenizedUtterance, amount: float = 1.0) -> list[list[float]]:
    """Neutral [duration factor, pitch offset, energy offset] per token, the shape the ONNX `stress` input wants."""
    return [[1.0, 0.0, 0.0] for _ in utt.symbols]


def syllable_count(utt: TokenizedUtterance) -> int:
    """For speech-rate checks: upstream counts text.split() words, which Thai does not have."""
    return sum(len(w.syllables) for w in utt.words)


def mark_pause(utt: TokenizedUtterance, index: int) -> str:
    """Normalised text with a comma at token `index` (a <sp> or <phr> where the teacher really paused). Replaces upstream
    comma_at_pause(), which splits on spaces. Phonemize the result again; the tokens before `index` stay the same."""
    if utt.symbols[index] not in ("<sp>", "<phr>"):
        raise ValueError(f"token {index} is {utt.symbols[index]!r}, not a word or phrase boundary")
    out = ""
    for w, nxt in zip(utt.words, utt.words[1:] + [None]):
        out += "ๆ" if w.source == "repeat" else w.text
        if nxt:
            gap = nxt.start - 1
            s = "," if gap == index else utt.symbols[gap]
            out += {"<sp>": WB, "<phr>": " "}.get(s, s + " ")
    tail = utt.symbols[-2]
    return out + (tail if tail not in PHONE_SET else "")


def respell(text: str, lexicon: Path = LEXICON_PATH) -> str:
    """The reading of a word (or a short text) in plain Thai letters, made from OUR phones and tones, for checking by eye:
    สิทธิประโยชน์ -> สิด-ทิ-ปฺระ-โหฺยด. Space = a space or mark in the text. ฺ joins a cluster or a silent ห to the next letter.
    Vowel length is not shown where Thai cannot write it (เก่ง). A tone that cannot be written is named: ชะ(สามัญ)."""
    u, out = phonemize(text, lexicon=lexicon), ""
    for w in u.words:
        out += ("" if not out else "-" if u.symbols[w.start - 1] == "<sp>" else " ") + respell_pron(w.syllables)
    return out


def respell_pron(syllables) -> str:
    return "-".join(respell_syllable(phones, tone) for phones, tone in syllables)


def read_respelled(s: str) -> list:
    """Inverse of respell: Thai respelling -> syllables."""
    return [read_respelling(p) for p in re.split("[- ]", s)]
