"""One regular Thai syllable: spelling -> sound (read_syllable) and sound -> easy spelling (respell_syllable).

The tone comes from the usual school rule: class of the first consonant, live or dead ending, tone mark. The reader is
direct: it either fits the whole word to ONE syllable pattern or gives nothing. Used for unknown words before the
FastThaiG2P rule fallback, for the Thai respellings in override_lexicon.tsv, and to audit the dictionary."""
from __future__ import annotations

import re

from .symbols import CODA, NUCLEUS, ONSET, VOWEL_SET, format_pron, parse_syllable

PINTHU = "\u0e3a"                  # ฺ joins letters into one onset in respellings: ปฺระ (cluster), หฺมา (silent ห)

_ONSET = dict(zip("กขฃคฅฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ",
                  "k kʰ kʰ kʰ kʰ kʰ ŋ tɕ tɕʰ tɕʰ s tɕʰ j d t tʰ tʰ tʰ n d t tʰ tʰ tʰ n b p pʰ f pʰ f pʰ m j r l w s s s h l ʔ h".split()))
MID, HIGH = set("กจฎฏดตบปอ"), set("ขฃฉฐถผฝศษสห")
_CODA = {c: p for cs, p in (("กขคฆ", "k"), ("จชซฌฎฏฐฑฒดตถทธศษส", "t"), ("บปพฟภ", "p"), ("ม", "m"), ("นณญรลฬ", "n"), ("ง", "ŋ"),
                            ("ย", "j"), ("ว", "w")) for c in cs}
_SONORANT = "งญนมยรลว"
_CLUSTERS = {a + b for a, bs in (("ก", "รลว"), ("ข", "รลว"), ("ค", "รลว"), ("ต", "ร"), ("ป", "รล"), ("ผ", "ล"), ("พ", "รล"),
                                 ("ด", "ร"), ("บ", "รล"), ("ฟ", "รล")) for b in bs}
_SILENT_R = {"จร": "จ", "ซร": "ซ", "ศร": "ศ", "สร": "ส"}                     # จริง ไซร้ เศร้า สร้าง
_YO_WORDS = {"อยู่", "อย่า", "อย่าง", "อยาก"}

_T, _F = "(?P<t>[่-๋]?)", "(?P<f>[ก-ฮ])"
# (leading vowel, what follows the onset, vowel, fixed coda). Named group f is the written final consonant.
_PATTERNS = [(lead, re.compile(p.replace("T", _T).replace("F", _F)), v, coda) for lead, p, v, coda in (
    ("", "Tะ", "a", ""), ("", "ัTวะ", "ua", ""), ("", "ัTว", "ua", ""), ("", "ัTF", "a", None), ("", "Tำ", "a", "m"),
    ("", "TาF?", "aː", None), ("", "ิTF?", "i", None), ("", "ีTF?", "iː", None), ("", "ึTF?", "ɯ", None), ("", "ืTอ", "ɯː", ""),
    ("", "ืTF", "ɯː", None), ("", "ุTF?", "u", None), ("", "ูTF?", "uː", None), ("", "TวF", "ua", None), ("", "TอF?", "ɔː", None),
    ("", "็อF", "ɔ", None), ("", "TF", "o", None), ("", "รรT", "a", "n"), ("", "รรTF", "a", None),
    ("เ", "Tะ", "e", ""), ("เ", "Tาะ", "ɔ", ""), ("เ", "Tา", "a", "w"), ("เ", "Tอะ", "ɤ", ""), ("เ", "TอF?", "ɤː", None),
    ("เ", "ิTF", "ɤː", None), ("เ", "ีTยF?", "ia", None), ("เ", "ีTยะ", "ia", ""), ("เ", "ืTอF?", "ɯa", None), ("เ", "ืTอะ", "ɯa", ""),
    ("เ", "็F", "e", None), ("เ", "Tย", "ɤː", "j"), ("เ", "TF?", "eː", None),
    ("แ", "Tะ", "ɛ", ""), ("แ", "็F", "ɛ", None), ("แ", "TF?", "ɛː", None), ("โ", "Tะ", "o", ""), ("โ", "TF?", "oː", None),
    ("เ", "Tย์", "eː", "j"), ("ไ", "Tย?", "a", "j"), ("ใ", "T", "a", "j"))]
_SHORT_DEAD_DIPHTHONG = re.compile("[ยวอ]ะ$")


def is_long(vowel: str) -> bool:
    return "ː" in vowel or vowel in ("ia", "ɯa", "ua")


def is_dead(vowel: str, coda: str) -> bool:
    return coda in ("p", "t", "k", "f", "s", "tɕʰ") or (not coda and not is_long(vowel))


def tone_of(cls: str, mark: str, dead: bool, long: bool) -> int:
    """cls: 'mid' | 'high' | 'low'. The school table; ๊ and ๋ on other classes (มั๊ย) keep the tone they name."""
    if mark:
        return {"่": 3 if cls == "low" else 2, "้": 4 if cls == "low" else 3, "๊": 4, "๋": 5}[mark]
    if dead:
        return 2 if cls != "low" else 3 if long else 4
    return 5 if cls == "high" else 1


def _onsets(s: str, word: str):
    """[(phones, class, letters used, ends in written ว)] for every way the letters can start one syllable."""
    cls = "mid" if s[0] in MID else "high" if s[0] in HIGH else "low"
    if len(s) > 2 and s[1] == PINTHU:                                      # explicit: หฺม = silent ห, ปฺร = cluster
        if s[0] == "ห":
            glide = s[4] if s[3:4] == PINTHU and len(s) > 4 else ""
            yield (_ONSET[s[2]],) + ((_ONSET[glide],) if glide else ()), "high", 3 + 2 * bool(glide), False
        else:
            yield (_ONSET[s[0]], _ONSET[s[2]]), cls, 3, False
        return
    yield (_ONSET[s[0]],), cls, 1, False
    two = s[:2]
    if len(two) < 2:
        return
    if s[0] == "ห" and s[1] in _SONORANT:
        yield (_ONSET[s[1]],), "high", 2, s[1] == "ว"
    elif two == "อย" and word in _YO_WORDS:
        yield ("j",), "mid", 2, False
    elif two in _CLUSTERS:
        yield (_ONSET[s[0]], _ONSET[s[1]]), cls, 2, s[1] == "ว"
    elif two in _SILENT_R:
        yield (_ONSET[s[0]],), cls, 2, False
    elif two == "ทร":
        yield ("s",), "low", 2, False
        yield ("tʰ", "r"), "low", 2, False


def _build(onset, vowel, coda, tone):
    return tuple([(p, ONSET) for p in onset] + [(vowel, NUCLEUS)] + ([(coda, CODA)] if coda else [])), tone


def read_syllable(word: str, respelling: bool = False) -> list:
    """All readings [(phones, tone)] of `word` as ONE regular syllable; [] when it does not fit, more than one when the
    spelling is ambiguous (แปล = ป+ล cluster or final ล). Vowel length after a tone mark is not visible in the spelling
    (เก่ง short, เพ่ง ...); the written length is given. respelling=True reads final ส ฟ ล as s f l, as respell writes them."""
    m = not re.search("[ฤฦ]", word) and re.fullmatch("([เแโไใ]?)([ก-ฮ].*)", word)
    if not m:
        return []
    lead, rest = m.groups()
    out = []
    for onset, cls, used, written_w in _onsets(rest, word):
        tail = rest[used:]
        for p_lead, rx, vowel, coda in _PATTERNS:
            hit = p_lead == lead and rx.fullmatch(tail)
            if not hit:
                continue
            g = hit.groupdict()
            f, v = g.get("f"), vowel
            if coda is not None:
                c = coda
            elif f is None:
                c = ""
            elif f not in _CODA:                                           # ห อ ฮ ผ ฝ ฉ never close a syllable
                continue
            else:
                c = {"ส": "s", "ฟ": "f", "ล": "l"}.get(f, _CODA[f]) if respelling else _CODA[f]
            if v == "o" and not lead and f:
                if f in "ยวอ" or written_w:                                # ควง is ค+ua+ง, never คว+o+ง
                    continue
                if f == "ร" and not respelling:
                    v = "ɔː"                                                # พร กร
            if v == "a" and tail.startswith("ั") and f == "ว":                # ตัว is ua, never a+w
                continue
            if v == "o" and not lead and used == 1 and rest[1:3] == "รร":
                continue
            if not respelling and (c == "j" and v in ("i", "iː", "e", "eː", "ɛ", "ɛː", "ɯ", "ɯː", "ia") or
                                   c == "w" and v in ("u", "uː", "ua", "o", "ɔ", "ɔː", "ɯ", "ɯː", "ɯa")):
                continue
            dead = is_dead(v, c) or bool(_SHORT_DEAD_DIPHTHONG.search(tail) and v in ("ia", "ɯa", "ua"))
            long = is_long(v) and not tail.endswith("ะ")
            syl = _build(onset, v, c, tone_of(cls, g.get("t") or "", dead, long))
            if syl not in out:
                out.append(syl)
    return out


def _pick(word: str, hits: list) -> tuple:
    """Of several readings the first has a final consonant (or ทร as ซ), the last a cluster. ทร as ซ occurs only in a closed
    set of words that the dictionary holds (ทราย ทรง); in a new word it is t+r (ทรู ทราน)."""
    return hits[0] if len(hits) == 1 or re.match("โ|[เแ]ห", word) else hits[-1]           # โพล เหว; แปล


def _usual_length(word: str, phones: tuple, tone: int) -> tuple:
    """After ่ ้ the spelling does not show vowel length; use the commoner one."""
    vowel = next(p for p, k in phones if k == NUCLEUS)
    coda = phones[-1][0] if phones[-1][1] == CODA else ""
    if re.search("[่-๋]", word) and tone in (2, 3) and coda in {"eː": ("k", "t", "p", "m", "n", "ŋ", "w"), "ɛː": ("n", "ŋ"), "ɔː": ("j", "ŋ")}.get(vowel, ()):
        phones = tuple((p[0], k) if k == NUCLEUS else (p, k) for p, k in phones)   # เก่ง แข่ง ต้อง are said short, น้อง ร้อย long
    return phones, tone


def read_unknown(word: str) -> tuple | None:
    """The one reading to use for a word that is in no list, or None when the direct rule should not decide.
    Choices made on half of the dictionary (words with an even md5), scored on the other half: PORT_NOTES section 5."""
    if re.search("^[เแโไ]?[จซศส]ร", word) or re.fullmatch("[ก-ฮ]{1,2}", word):
        return None                                                        # สรุป จรวด are two syllables; กค may be letters
    if re.match("[ผพข]ล[ัิึุก-ฮ]|กว[ิีุู]|บร[ก-ฮ]$", word) and not re.search("[่-๋]", word):
        return None                                                        # ผลิต พลัง กวี บรม: usually a hidden อะ
    hits = read_syllable(word)
    if not hits:
        return None
    phones, tone = _pick(word, hits)
    return _usual_length(word, phones, tone)


# ---------------------------------------------------------------- sound -> easy Thai spelling
_WRITE_MID = {"k": "ก", "tɕ": "จ", "d": "ด", "t": "ต", "b": "บ", "p": "ป", "ʔ": "อ"}
_WRITE_PAIR = {"kʰ": "คข", "tɕʰ": "ชฉ", "tʰ": "ทถ", "pʰ": "พผ", "f": "ฟฝ", "s": "ซส", "h": "ฮห"}   # low, high
_WRITE_SONORANT = {"ŋ": "ง", "n": "น", "m": "ม", "j": "ย", "r": "ร", "l": "ล", "w": "ว"}
_WRITE_CODA = {"k": "ก", "t": "ด", "p": "บ", "m": "ม", "n": "น", "ŋ": "ง", "j": "ย", "w": "ว", "s": "ส", "f": "ฟ", "l": "ล"}
_WRITE_OPEN = {"a": "{}ะ", "aː": "{}า", "i": "{}ิ", "iː": "{}ี", "ɯ": "{}ึ", "ɯː": "{}ือ", "u": "{}ุ", "uː": "{}ู", "e": "เ{}ะ", "eː": "เ{}",
               "ɛ": "แ{}ะ", "ɛː": "แ{}", "o": "โ{}ะ", "oː": "โ{}", "ɔ": "เ{}าะ", "ɔː": "{}อ", "ɤ": "เ{}อะ", "ɤː": "เ{}อ", "ia": "เ{}ีย",
               "ɯa": "เ{}ือ", "ua": "{}ัว"}
_WRITE_CLOSED = {"a": "{}ั", "aː": "{}า", "i": "{}ิ", "iː": "{}ี", "ɯ": "{}ึ", "ɯː": "{}ื", "u": "{}ุ", "uː": "{}ู", "e": "เ{}็", "eː": "เ{}",
                 "ɛ": "แ{}็", "ɛː": "แ{}", "o": "{}", "oː": "โ{}", "ɔ": "{}็อ", "ɔː": "{}อ", "ɤ": "เ{}ิ", "ɤː": "เ{}ิ", "ia": "เ{}ีย",
                 "ɯa": "เ{}ือ", "ua": "{}ว"}
_WRITE_WHOLE = {("a", "j"): "ไ{}", ("a", "w"): "เ{}า", ("a", "m"): "{}ำ", ("ɤː", "j"): "เ{}ย", ("ɤ", "j"): "เ{}ย",
                ("eː", "j"): "เ{}ย์", ("e", "j"): "เ{}ย์", ("o", "j"): "โ{}ย"}
TONE_TAG = {1: "สามัญ", 2: "เอก", 3: "โท", 4: "ตรี", 5: "จัตวา"}


def respell_syllable(phones, tone: int) -> str:
    """สิด, ปฺระ, โหฺยด. A tone that no Thai spelling can show on that syllable is named after it: ชะ(สามัญ). A sound that
    Thai cannot write in one plain syllable (a few foreign ones) is given in our own notation: [sawt2]."""
    out = _respell(phones, tone)
    try:
        ok = same_but_length(read_respelling(out), (phones, tone))
    except ValueError:
        ok = False
    return out if ok else f"[{format_pron([(phones, tone)])}]"


def _respell(phones, tone: int) -> str:
    onset = [p for p, k in phones if k == ONSET]
    vowel = next(p for p, k in phones if k == NUCLEUS)
    codas = [p for p, k in phones if k == CODA]
    if len(codas) > 1 or codas and codas[0] not in _WRITE_CODA:
        return ""                                                          # no Thai spelling
    coda = codas[0] if codas else ""
    dead, long = is_dead(vowel, coda), is_long(vowel)
    if onset[0] in _WRITE_MID:
        choices = [("mid", _WRITE_MID[onset[0]])]
    elif onset[0] in _WRITE_PAIR:
        low, high = _WRITE_PAIR[onset[0]]
        choices = [("low", low), ("high", high)]
    else:
        choices = [("low", _WRITE_SONORANT[onset[0]]), ("high", "ห" + PINTHU + _WRITE_SONORANT[onset[0]])]
    # The first spelling that gives the tone, plain letters before tone marks; ๊ ๋ only on middle-class letters.
    best = next(((letters, mark) for mark in ("", "่", "้", "๊", "๋") for cls, letters in choices
                 if (mark not in ("๊", "๋") or cls == "mid") and tone_of(cls, mark, dead, long) == tone), None)
    letters, mark = best or (choices[0][1], "")
    if len(onset) > 1:
        letters += PINTHU + _WRITE_SONORANT[onset[1]]
    form = _WRITE_WHOLE.get((vowel, coda))
    if form is None:
        form = _WRITE_CLOSED[vowel] + _WRITE_CODA[coda] if coda else _WRITE_OPEN[vowel]
    if mark:
        form = form.replace("็", "")                                        # เก่ง: ็ cannot stand with a tone mark
    out = form.format(letters)
    if mark:                                                                # the mark sits on the onset, after ั ิ ี ึ ื ุ ู
        at = out.index(letters) + len(letters)
        at += out[at:at + 1] in tuple("ัิีึืุู")
        out = out[:at] + mark + out[at:]
    return out if best else f"{out}({TONE_TAG[tone]})"


def read_respelling(s: str, by_hand: bool = False) -> tuple:
    """One syllable as respell_syllable writes it -> (phones, tone). by_hand=True is for what people write: they leave out
    the dot of a cluster (แปล), respell_syllable never does (แปฺล against แปล = pɛːl)."""
    if s[:1] == "[" and s[-1:] == "]":
        return parse_syllable(s[1:-1])
    m = re.fullmatch(r"(.*?)(?:\((.+)\))?", s)
    hits = read_syllable(m.group(1), respelling=True)
    if not hits:
        raise ValueError(f"{s!r} is not one plain Thai syllable")
    phones, tone = _usual_length(m.group(1), *_pick(m.group(1), hits)) if by_hand else hits[0]
    if m.group(2):
        tone = {v: k for k, v in TONE_TAG.items()}[m.group(2)]
    return phones, tone


def same_but_length(a, b) -> bool:
    """Equal phones and tone when vowel length is ignored: the spelling does not show it after a tone mark, and a few
    words are irregular (น้ำ ไม้ เช้า ท่าน เงิน)."""
    flat = lambda syl: ([p.replace("ː", "") if p in VOWEL_SET else p for p, _ in syl[0]], syl[1])
    return flat(a) == flat(b)
