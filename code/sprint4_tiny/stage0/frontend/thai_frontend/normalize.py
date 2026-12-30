"""Written Thai -> speakable Thai: digits, dates, times, prices, units, abbreviations, Latin words.

The result holds only Thai letters, ๆ, single spaces (phrase boundary), the marks , . ? ! ; : — and U+200B ZERO WIDTH
SPACE, which is Unicode's word boundary for Thai and keeps spelled-out words apart for the segmenter. Anything that
cannot be read raises NormalizeError; nothing is dropped silently except quotation marks and decoration (see _clean).
normalize_text(normalize_text(x)) == normalize_text(x).

Keep the normalised string (with U+200B) for phonemize() and give the teacher teacher_text() of it. Never call phonemize()
on the teacher string: without the marks some words get other phones (manifest_fields returns both)."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

WB = "\u200b"                      # word boundary
_NS, _NE = "\ue000", "\ue001"      # number start / end while rewriting (private use, never in the output)
TH = "ก-ฮะ-ู็-์เ-ๅ"                  # Thai letters, vowels, tone marks (no ฯ ฿ ๆ)


class NormalizeError(ValueError):
    def __init__(self, kind: str, detail: str):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind


def _pairs(text: str) -> dict[str, str]:
    out = {}
    for part in text.replace("\n", ";").split(";"):
        if part.strip():
            k, v = part.split("=")
            assert k.strip() not in out, f"duplicate {k}"
            out[k.strip()] = v.strip()
    return out


# ---------------------------------------------------------------- tables (written by an agent, not yet read by the owner)
DIGITS = ["ศูนย์", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า"]
MONTHS = "มกราคม กุมภาพันธ์ มีนาคม เมษายน พฤษภาคม มิถุนายน กรกฎาคม สิงหาคม กันยายน ตุลาคม พฤศจิกายน ธันวาคม".split()
_MON = "ม.ค. ก.พ. มี.ค. เม.ย. พ.ค. มิ.ย. ก.ค. ส.ค. ก.ย. ต.ค. พ.ย. ธ.ค.".split()

THAI_LETTERS = _pairs("""
ก=กอ; ข=ขอ; ฃ=ขอ; ค=คอ; ฅ=คอ; ฆ=คอ; ง=งอ; จ=จอ; ฉ=ฉอ; ช=ชอ; ซ=ซอ; ฌ=ชอ; ญ=ยอ; ฎ=ดอ; ฏ=ตอ; ฐ=ถอ; ฑ=ทอ; ฒ=ทอ; ณ=นอ
ด=ดอ; ต=ตอ; ถ=ถอ; ท=ทอ; ธ=ทอ; น=นอ; บ=บอ; ป=ปอ; ผ=ผอ; ฝ=ฝอ; พ=พอ; ฟ=ฟอ; ภ=พอ; ม=มอ; ย=ยอ; ร=รอ; ล=ลอ; ว=วอ
ศ=สอ; ษ=สอ; ส=สอ; ห=หอ; ฬ=ลอ; อ=ออ; ฮ=ฮอ; ฤ=รึ; ฦ=ลึ
""")
LATIN_LETTERS = _pairs("""
A=เอ; B=บี; C=ซี; D=ดี; E=อี; F=เอฟ; G=จี; H=เอช; I=ไอ; J=เจ; K=เค; L=แอล; M=เอ็ม; N=เอ็น; O=โอ; P=พี; Q=คิว; R=อาร์; S=เอส
T=ที; U=ยู; V=วี; W=ดับเบิลยู; X=เอ็กซ์; Y=วาย; Z=แซด
""")
# Dotted Thai abbreviations. One not listed here is read by its letter names (ส.ส. = สอ สอ), the usual Thai reading.
ABBREV = {**dict(zip(_MON, MONTHS)), **_pairs("""
พ.ศ.=พุทธศักราช; ค.ศ.=คริสต์ศักราช; ก.ท.ม.=กรุงเทพมหานคร; กทม.=กรุงเทพมหานคร; จ.=จังหวัด; ต.=ตำบล; ถ.=ถนน; ซ.=ซอย
น.ส.=นางสาว; นส.=นางสาว; ด.ช.=เด็กชาย; ด.ญ.=เด็กหญิง; ดร.=ด็อกเตอร์; ผศ.=ผู้ช่วยศาสตราจารย์; รศ.=รองศาสตราจารย์
นพ.=นายแพทย์; พญ.=แพทย์หญิง; ร.ร.=โรงเรียน; รร.=โรงเรียน; ร.พ.=โรงพยาบาล; รพ.=โรงพยาบาล; บจก.=บริษัทจำกัด; บมจ.=บริษัทมหาชนจำกัด
พล.อ.=พลเอก; พล.ท.=พลโท; พล.ต.=พลตรี; พ.อ.=พันเอก; พ.ท.=พันโท; พ.ต.=พันตรี; ร.อ.=ร้อยเอก; ร.ท.=ร้อยโท; ร.ต.=ร้อยตรี
พล.ต.อ.=พลตำรวจเอก; พล.ต.ท.=พลตำรวจโท; พล.ต.ต.=พลตำรวจตรี; พ.ต.อ.=พันตำรวจเอก; พ.ต.ท.=พันตำรวจโท; พ.ต.ต.=พันตำรวจตรี
พล.อ.อ.=พลอากาศเอก; พล.อ.ท.=พลอากาศโท; พล.อ.ต.=พลอากาศตรี; พล.ร.อ.=พลเรือเอก; พล.ร.ท.=พลเรือโท; พล.ร.ต.=พลเรือตรี
ร.ต.อ.=ร้อยตำรวจเอก; ร.ต.ท.=ร้อยตำรวจโท; ร.ต.ต.=ร้อยตำรวจตรี; ม.จ.=หม่อมเจ้า; ม.ร.ว.=หม่อมราชวงศ์; ม.ล.=หม่อมหลวง
กม.=กิโลเมตร; ซม.=เซนติเมตร; มม.=มิลลิเมตร; กก.=กิโลกรัม; มก.=มิลลิกรัม; มล.=มิลลิลิตร; ตร.ม.=ตารางเมตร; ตร.กม.=ตารางกิโลเมตร
ตร.ว.=ตารางวา; ลบ.ม.=ลูกบาศก์เมตร; ชม.=ชั่วโมง; โทร.=โทร; น.ส.พ.=หนังสือพิมพ์; นสพ.=หนังสือพิมพ์
น.พ.=นายแพทย์; พ.ญ.=แพทย์หญิง; ทพ.=ทันตแพทย์; ทพญ.=ทันตแพทย์หญิง; ภก.=เภสัชกร; ภญ.=เภสัชกรหญิง; อ.ดร.=อาจารย์ด็อกเตอร์
จ.ส.อ.=จ่าสิบเอก; จ.ส.ท.=จ่าสิบโท; จ.ส.ต.=จ่าสิบตรี; ส.ต.อ.=สิบตำรวจเอก; ส.ต.ท.=สิบตำรวจโท; ส.ต.ต.=สิบตำรวจตรี; ด.ต.=ดาบตำรวจ; พ.จ.อ.=พันจ่าเอก
""")}
_TWO_RANKS = {"น.อ.", "น.ท.", "น.ต."}                       # navy (นาวาเอก) or air force (นาวาอากาศเอก)
# Titles that are written joined (รศ.ดร.สมชาย). ศ. counts only before another title; before a name it stays an open question.
TITLES = {**{k: ABBREV[k] for k in ("รศ.", "ผศ.", "ดร.", "นพ.", "พญ.")}, "ศ.": "ศาสตราจารย์"}
WEEKDAYS = _pairs("จ=จันทร์; อ=อังคาร; พ=พุธ; พฤ=พฤหัส; ศ=ศุกร์; ส=เสาร์; อา=อาทิตย์")       # only in ranges: จ.-ศ.
# Letter strings that Thai word lists contain although they are acronyms; all others are looked up (see _is_word).
_ACRONYMS = set("สว สส สนช สสส รมว รมต ผบ รฟท กบข กค ทบ ทอ ทร อย".split())
# Only after a number, case-sensitive.
UNITS = _pairs("""
km/h=กิโลเมตรต่อชั่วโมง; กม./ชม.=กิโลเมตรต่อชั่วโมง; km=กิโลเมตร; cm=เซนติเมตร; mm=มิลลิเมตร; m=เมตร; kg=กิโลกรัม; g=กรัม; mg=มิลลิกรัม
ml=มิลลิลิตร; l=ลิตร; L=ลิตร; ม.=เมตร; ล.=ลิตร; °C=องศาเซลเซียส; °F=องศาฟาเรนไฮต์; °=องศา; %=เปอร์เซ็นต์
KB=กิโลไบต์; MB=เมกะไบต์; GB=กิกะไบต์; TB=เทราไบต์; W=วัตต์; kW=กิโลวัตต์; kWh=กิโลวัตต์ชั่วโมง; V=โวลต์; Hz=เฮิรตซ์
กม=กิโลเมตร; กก=กิโลกรัม; ซม=เซนติเมตร; มม=มิลลิเมตร; มล=มิลลิลิตร; มก=มิลลิกรัม; ชม=ชั่วโมง
ตรม=ตารางเมตร; ตรม.=ตารางเมตร; ตร.ม=ตารางเมตร; ตรว=ตารางวา; ตรว.=ตารางวา; ตร.ว=ตารางวา
""")
CURRENCY = _pairs("฿=บาท; $=ดอลลาร์; €=ยูโร; £=ปอนด์; ¥=เยน; THB=บาท; USD=ดอลลาร์; EUR=ยูโร")
SIGNS = _pairs("&=และ; +=บวก; ×=คูณ; @=แอท")
_MAG = "ร้อย|พัน|หมื่น|แสน|ล้าน"
# After these words' spaces a number is not a phrase end: "2,500 บาท", "3 คน".
_COUNTED = ("บาท|สตางค์|คน|ปี|เดือน|วัน|ชั่วโมง|นาที|วินาที|ครั้ง|ตัว|เรื่อง|แห่ง|ชิ้น|หลัง|คัน|เล่ม|ใบ|นาฬิกา|เปอร์เซ็นต์|จุด|"
            "กิโล|เซน|มิลลิ|เมตร|กรัม|ลิตร|ไร่|ตาราง|องศา|ดอลลาร์|ยูโร|ปอนด์|เยน|โมง|ทุ่ม|ถ้วย|ช้อน|ขวบ|กล่อง|ขวด|สัปดาห์|รอบ|นิ้ว|แก้ว|เครื่อง|ราย|คู่|ท่าน|หน้า(?=[\\s,.]|$)|" + _MAG + "|" + "|".join(MONTHS))

LATIN_WORDS: dict[str, str] = {}
for _ln in (Path(__file__).with_name("latin_words.tsv")).read_text(encoding="utf-8").splitlines():
    if _ln.strip() and not _ln.startswith("#"):
        _k, _v = _ln.split("\t")[:2]
        LATIN_WORDS[_k.lower()] = _v


# ---------------------------------------------------------------- numbers
def number_words(n: int) -> list[str]:
    """25 -> ['ยี่', 'สิบ', 'ห้า']. Final 1 after any higher digit is เอ็ด (101 = หนึ่งร้อยเอ็ด, Royal Society reading)."""
    if n < 0:
        return ["ลบ"] + number_words(-n)
    if n >= 1_000_000:
        head, rest = divmod(n, 1_000_000)
        return number_words(head) + ["ล้าน"] + (["เอ็ด"] if rest == 1 else number_words(rest) if rest else [])
    if n < 10:
        return [DIGITS[n]]
    out = []
    for scale, name in ((100_000, "แสน"), (10_000, "หมื่น"), (1_000, "พัน"), (100, "ร้อย")):
        d, n = divmod(n, scale)
        if d:
            out += [DIGITS[d], name]
    tens, ones = divmod(n, 10)
    if tens:
        out += ([] if tens == 1 else ["ยี่"] if tens == 2 else [DIGITS[tens]]) + ["สิบ"]
    if ones:
        out.append("เอ็ด" if ones == 1 else DIGITS[ones])
    return out


def number_to_words(n: int) -> str:
    return "".join(number_words(n))


def _digits(s: str) -> list[str]:
    return [DIGITS[int(c)] for c in s if c.isdigit()]


def _num(raw: str) -> list[str]:
    """'2,500' '0.5' '081234' '-3' -> words. Leading zero or more than 12 digits: read digit by digit."""
    if raw.startswith("-"):
        return ["ลบ"] + _num(raw[1:])
    whole, *frac = raw.replace(",", "").split(".")
    words = _digits(whole) if (len(whole) > 1 and whole[0] == "0") or len(whole) > 12 else number_words(int(whole))
    for f in frac:
        words = words + ["จุด"] + _digits(f)
    return words


def _w(words) -> str:
    """Mark a spelled-out number: words kept apart, both edges marked for the spacing rule."""
    return _NS + WB.join(words) + _NE


def _baht(raw: str, unit: str) -> list[str]:
    """99.50 + บาท -> เก้าสิบเก้าบาทห้าสิบสตางค์; other currencies keep the decimal point."""
    m = re.fullmatch(r"([\d,]+)\.(\d\d)", raw)
    if unit == "บาท" and m:
        satang = int(m.group(2))
        return _num(m.group(1)) + ["บาท"] + (number_words(satang) + ["สตางค์"] if satang else [])
    return _num(raw) + [unit]


# ---------------------------------------------------------------- rewriting steps
_N = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)*"
_NOTNUM = r"(?<![\d.,A-Za-z])"
_alt = lambda ks: "|".join(re.escape(k) for k in sorted(ks, key=len, reverse=True))
_CUR = _alt(CURRENCY)
_URL = re.compile(r"https?://|www\.|[\w.+-]+@[\w-]+\.\w|\b[\w-]+\.(?:com|net|org|co|th|io)\b", re.I | re.A)
_DMY = re.compile(r"(วันที่\s*)?(?<![\d/])(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})(?![\d/])")
_YMD = re.compile(r"(วันที่\s*)?(?<![\d-])(\d{4})-(\d{2})-(\d{2})(?![\d-])")
_TIME = r"\d{1,2}(?:[:.]\d{2})?"
_OCLOCK = rf"\s*(?:น\.(?![ก-ฮ]{{1,4}}\.)|น(?![{TH}.])|นาฬิกา)"                                         # also 19.00 น without its full stop
_TO = r"(?:\s?[-–—]\s?|\s*ถึง\s*)"
_TIME_RANGE = re.compile(rf"(เวลา\s*)?(?<![\d:.,-])({_TIME})({_OCLOCK})?{_TO}({_TIME})(?![\d:])({_OCLOCK})?(?!\s?[-–]\s?\d)")
_CLOCK = re.compile(rf"(?<![\d:.])(\d{{1,2}}):(\d{{2}})(?::(\d{{2}}))?(?![\d:])(?:{_OCLOCK})?|(?<![\d:.])(\d{{1,2}})(?:\.(\d{{2}}))?\s*น\.(?![ก-ฮ]{{1,4}}\.)|"
                    rf"(?<![\d:.])(\d{{1,2}})\.(\d{{2}})\s*(?:นาฬิกา|น(?![{TH}.]))|(?:(?<=เวลา)|(?<=เวลาราว)|(?<=เวลาประมาณ))\s*(\d{{1,2}})\.(\d{{2}})"
                    rf"(?![\d.]|\s*(?:นาที|วินาที|วิ(?![{TH}])|ชั่วโมง|ชม))"
                    rf"(?:{_OCLOCK})?")                          # ... or the น. of เวลา 13.30 น. is left over and read as a letter
_PHONE = re.compile(r"(?<![\d-])(?:(?:\+66[- ]?\d{1,2}|0\d{1,2})[- ]\d{3,4}[- ]\d{3,4}|0\d{1,2}-\d{6,7}|1\d{3}-\d{3}-\d{3})(?![\d-])")
_PRE_CUR = re.compile(rf"({_CUR})\s?({_N})(?:\s?((?:{_MAG})+))?")
_SUF_CUR = re.compile(rf"{_NOTNUM}({_N})\s?({_CUR}|บาท)(?![A-Za-z])")
_CUR_RANGE = re.compile(rf"(?<![\d.,A-Za-z])({_CUR})?\s?({_N})\s?({_CUR}|บาท|\.-)?{_TO}({_CUR})?\s?({_N})(?:\s?((?:{_MAG})+))?\s?({_CUR}|บาท|\.-)?(?![A-Za-z])")
_DASH_BAHT = re.compile(rf"{_NOTNUM}({_N})\.-")
_RANGE = re.compile(rf"{_NOTNUM}({_N})\s?[-–]\s?({_N})(?![\d,.]*\d|-)")
_UNIT = re.compile(rf"(?<=\d)\s?({_alt(UNITS)})(?![A-Za-z{TH}.\d])|(?<=\d)\s?([%°])")
_ANY_UNIT = _alt({**UNITS, **{k: v for k, v in ABBREV.items() if v.endswith(("เมตร", "กรัม", "ลิตร", "วา", "ชั่วโมง"))}})
_UNIT_RANGE = re.compile(rf"({_N})\s?({_ANY_UNIT}){_TO}({_N})\s?(?=\2(?![A-Za-z{TH}]))")          # 20%-30% -> 20-30%
_LEVEL_RANGE = re.compile(r"(?<![ก-๎.])([ก-ฮ]{1,3}\.)\s?(\d{1,2})\s?[-–]\s?(\1\s?)?(\d{1,2})(?![\d.,-])")             # ป.1-ป.6
_DATE_RANGE = re.compile(rf"({_NE})\s?[-–—]\s?(?=วันที่{_NS})")
_MONTH = _alt(_MON + MONTHS)
_DAY = "จันทร์|อังคาร|พุธ|พฤหัสบดี|พฤหัส|ศุกร์|เสาร์|อาทิตย์"
_WEEKEND = re.compile(r"(เสาร์|ส\.)\s?[-–]\s?(?:วัน)?(อาทิตย์|อา\.(?![ก-ฮ]))")                          # a pair, not a range: said without ถึง
_NAME_RANGE = re.compile(rf"(?<![{TH}.])({_alt(_MON)})\s?[-–]\s?({_alt(_MON)})(?![{TH}]{{1,4}}\.)|"
                         rf"(?<![{TH}.])({_alt(WEEKDAYS)})\.\s?[-–]\s?({_alt(WEEKDAYS)})\.(?![{TH}]{{1,4}}\.)")
# The same in words, left side kept as written: 1 ม.ค.-5 ก.พ., ธ.ค. 2567-ม.ค. 2568, จันทร์-ศุกร์, 8 โมง-5 โมงเย็น, บทที่ 1-บทที่ 5.
_YEAR = r"(?:\s?(?:พ\.ศ\.|ค\.ศ\.)?\s?\d{2,4})?"
_HOUR = r"(?:\d{1,2}\s?(?:โมง|ทุ่ม)(?:เช้า|เย็น|ครึ่ง)?|บ่าย(?:\s?\d(?:\s?โมง)?)?(?:ครึ่ง)?|ตี\s?\d(?:ครึ่ง)?|เที่ยง(?:คืน|วัน|ครึ่ง)?)"
_WORD_DASHES = [re.compile(p) for p in (
    rf"((?:{_MONTH}){_YEAR})\s?[-–—]\s?(?=(?:\d{{1,2}}\s?)?(?:{_MONTH}))",
    rf"((?:{_DAY}))\s?[-–—]\s?(?=(?:วัน)?(?:{_DAY}))",
    rf"(วัน(?:{_DAY})ที่\s?\d{{1,2}}(?:\s?(?:{_MONTH}){_YEAR})?)\s?[-–—]\s?(?=วัน(?:{_DAY})ที่\s?\d)",
    rf"({_HOUR})\s?[-–—]\s?(?={_HOUR})",
    r"(\d)\s?[-–—]\s?(?=ปัจจุบัน)",
    rf"(วันนี้|บัดนี้|พรุ่งนี้)\s?[-–—]\s?(?=วันที่|{_NS}|\d{{1,2}}\s?(?:{_MONTH}))",                             # วันนี้-31 ธ.ค.
    r"(แรกเกิด)\s?[-–—]\s?(?=\d)",
    r"((?<![ก-๎.])(?:อนุบาล(?:\s?\d)?|(อ|ป|ม|ปวช|ปวส)\.\s?\d{1,2}))\s?[-–—]\s?(?!\2\.)(?=(?:ป|ม)\.\s?\d|(?:ปวช|ปวส)\.)")]  # ป.1-ม.6
# A dash that joins any other word to a number: ถึง, or a name? Names that are read without it:
_DASH_NAMES = (r"(?:โควิด|โคโรนา|โอเมก้?า|อะ?พอลโล)-",                        # the short ones only as a whole word: นาที-5 is no name
               rf"(?<![{TH}])(?:เครื่องบิน(?:ขับไล่|รบ)?|จรวด|ปืน|ขีปนาวุธ|รถถัง|วิตามิน)?(?:เอฟ|บี|ซี|ที|ยู|เอ็ม|มิก|ซู|เอเค)-")
_JOINED_DASH = re.compile(rf"[{TH}ๆ]+[-–]\s?(?:\d|{_NS})")
_SAME_WORD = re.compile(rf"({_N})(\s?)([{TH}]{{2,}})\s?[-–—]\s?({_N})\s?(?=\3)")                            # 10 คน-20 คน, 2 ล้าน-3 ล้านบาท
_SAME_LABEL = re.compile(rf"([{TH}]{{2,}})(\s?)({_N})\s?[-–—]\s?(?=\1\s?({_N}))")                         # ชั้น 2-ชั้น 5
# What is left between two counts cannot be read safely: 5 วัน-7 ชั่วโมง, 10 คน-20. Not every word: 2563 โควิด-19.
_OPEN_DASH = re.compile(rf"(?:\d+|{_NE})\s?(?:{_COUNTED}|ห้อง|ชั้น|ข้อ|แผ่น)+\s?[-–—]\s?(?:\d+|{_NS})")
_MOO_ADDRESS = re.compile(rf"(?<![{TH}.])ม\.\s?(\d{{1,2}})(?=\s*,?\s*(?:ต\.|ตำบล|อ\.|อำเภอ))")                    # บ้านหนองบัว ม.7 ต.โคกสูง
_SCHOOL = re.compile(r"(?:ชั้น|เรียน|จบ|ระดับ|วุฒิ|ครู|เด็ก|น้อง|พี่|หลักสูตร|ห้อง)\s*$")                                    # นักเรียน ม.3 อ.เมือง stays มอ สาม
_MOO = re.compile(rf"(?<=\d)\s?ม\.(\s?)(?=\d)")
_HOUSE = re.compile(r"(?:\d/\d+|(?:เลขที่|บ้าน|ที่อยู่)\s*\d+)$")
_AMPHOE = re.compile(rf"(?<![{TH}.])อ\.(?=\s?[{TH}])(?![{TH}]{{1,4}}\.)")
_PLACE = re.compile(rf"(?<![{TH}.])[ตจ]\.(?=\s?[{TH}])(?![{TH}]{{1,4}}\.)|ตำบล|จังหวัด|อ\.\s?เมือง")
_LEFT_DASH = re.compile(rf"(?:\d|{_NE})(?:\s?(?:{_ANY_UNIT})|{WB}(?:{_alt(set(UNITS.values()))}))?\s?[-–]\s?(?:{WB}?[฿$€£¥])?(?:\d|{_NS})")
_ALNUM = re.compile(r"(?<=[A-Za-z])-?(?=\d)|(?<=\d)-?(?=[A-Za-z])")
_NUMBER = re.compile(rf"(?:(?:(?<=\s)|^)-)?(?:{_N})")
_DOTTED = re.compile(rf"(?<![{TH}])((?:[{TH}]{{1,4}}\.){{2,}}|[{TH}]{{1,4}}\.|[ก-ฮ]{{5}}\.)")
# ปีค.ศ.: known ones are found inside a run of letters, but never as a part of a longer dotted one (ส.ค.ส. is not August).
_KNOWN_GLUED = re.compile(rf"(?<!\.)(?:{_alt(k for k in ABBREV if k.count('.') > 1)})(?!(?!พ\.ศ\.|ค\.ศ\.|ดร\.|นพ\.|ม\.จ\.|ม\.ล\.|ม\.ร\.ว\.)[{TH}]{{1,4}}\.)")
_PROF = re.compile(r"(?<![ก-๎.])ศ\.(?=\s?(?:ดร|นพ|พญ)\.|เกียรติคุณ)")
_TITLE_RUN = re.compile(rf"(?:{_alt(TITLES)}){{2,}}")
_TIMES = re.compile(r"(?<=\d)\s?[xX×]\s?(?=\d)")
_FRACTION = re.compile(r"(?<![\d/.,-])(?:(\d{1,2})\s)?([1-9])/([2-9]|1[0-6])(?=\s?(?:ถ้วย|ช้อน|แก้ว|กิโล|ลิตร|เมตร|นิ้ว|ไร่|ปอนด์|ออนซ์)(?!\d))")
# Numbers that are said digit by digit: short phone numbers after สายด่วน or โทร, postcodes after their word or after a province.
_DIGITWISE = re.compile(rf"((?:สายด่วน|(?<!ค่า)โทรศัพท์|(?<!ค่า)โทร\.?)\s*)(\d{{3,4}})(?![\d,.:/-]*\d|\s?(?:{_COUNTED}|รุ่น|เบอร์|สาย))|"
                        rf"(รหัสไปรษณีย์\s*|(?:กรุงเทพ(?:มหานคร)?|กทม\.?|ก\.ท\.ม\.|(?:จ\.|จังหวัด)\s?[{TH}]+)\s+)([1-9]\d{{4}})(?=\s*(?:$|[,.;)]|โทร))")
_BAHT_DOT = re.compile(rf"(?<=\d)(\s?(?:{_MAG})*)\s?บ\.(?![{TH}])")                                       # 100 ล้านบ.
_HALF_HOUR = re.compile(r"(?<![\d.,])\d{1,2}\.(?:15|30|45)\s?(?:ชม|ชั่วโมง)")                              # 1.30 ชม.: 1 h 30 min or 1.3 h?
# ฯ stands for words that are said (Royal Society dictionary: โปรดเกล้าโปรดกระหม่อม); elsewhere it is only dropped.
_PAIYAN = {f"{v}เกล้าฯ": f"{v}เกล้า{v}กระหม่อม" for v in ("โปรด", "ทูล", "น้อม")}
_LAND_TITLE = re.compile(r"(?<![ก-๎.])น\.ส\.(?=\s?\d)")                                                # น.ส.3, a land paper, not Miss
_LATIN = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
_OK = re.compile(rf"[{TH}ๆ ,.?!;:—{WB}]")
_PUNCT = ",.?!;:—"


def _date(prefix, d: int, m: int, y: int, raw: str) -> str:
    if not (1 <= d <= 31 and 1 <= m <= 12):
        raise NormalizeError("bad_date", raw)
    return "วันที่" + _w(number_words(d)) + WB + MONTHS[m - 1] + _w(number_words(y))


def _clock_words(h: int, mi: int = 0, sec: int = 0, raw: str = "") -> list[str]:
    if h > 24 or mi > 59 or sec > 59:
        raise NormalizeError("bad_time", raw)
    return (number_words(h) + ["นาฬิกา"] + (number_words(mi) + ["นาที"] if mi else [])
            + (number_words(sec) + ["วินาที"] if sec else []))


def _clock(m: re.Match) -> str:
    g = [int(x) if x else None for x in m.groups()]
    h, mi, sec = next((h, mi, sec) for h, mi, sec in ((g[0], g[1], g[2]), (g[3], g[4], 0), (g[5], g[6], 0), (g[7], g[8], 0)) if h is not None)
    return _w(_clock_words(h, mi or 0, sec or 0, m.group(0)))


def _time_range(m: re.Match) -> str:
    """08.00-17.00 น., 9-17 น., 13:00-15:00, เวลา 8.30-16.30. Without น., เวลา or two colons it is not a time."""
    before, a, mark_a, b, mark_b = m.groups()
    if not (mark_a or mark_b or before and "." in a + b or ":" in a and ":" in b):
        return m.group(0)
    ends = [_clock_words(*map(int, re.split("[:.]", t)), raw=m.group(0)) for t in (a, b)]
    return (before or "") + _w(ends[0] + ["ถึง"] + ends[1])


def _value(raw: str):
    return float(raw.replace(",", "")) if raw.count(".") < 2 else None


def _rising(a: str, b: str, raw: str) -> None:
    if _value(a) is None or _value(b) is None or _value(a) >= _value(b):
        raise NormalizeError("ambiguous_dash", f"{raw!r} is not a rising range; write it in words")


def _range(m: re.Match) -> str:
    _rising(m.group(1), m.group(2), m.group(0))
    return _w(_num(m.group(1)) + ["ถึง"] + _num(m.group(2)))


def _currency_range(m: re.Match) -> str:
    """100-200 บาท, $5-10, ฿100-฿200, 1-2 ล้านบาท, 99.50-199.50 บาท."""
    pre_a, a, suf_a, pre_b, b, mag, suf_b = m.groups()
    names = {"บาท" if u in ("บาท", ".-") else CURRENCY[u] for u in (pre_a, suf_a, pre_b, suf_b) if u}
    if not names or not (pre_a or suf_b):                    # no currency, or a unit on the first number only
        return m.group(0)
    if len(names) > 1 or mag and suf_a:                      # two currencies; 500 บาท-1 ล้านบาท
        raise NormalizeError("ambiguous_dash", m.group(0))
    _rising(a, b, m.group(0))
    unit = names.pop()
    if mag:
        return _w(_num(a) + ["ถึง"] + _num(b) + [mag, unit])
    satang = unit == "บาท" and any(re.search(r"\.\d\d$", x) for x in (a, b))
    return _w((_baht(a, unit) if satang else _num(a)) + ["ถึง"] + _baht(b, unit))


def _name_range(m: re.Match) -> str:
    a, b = (ABBREV[m[1]], ABBREV[m[2]]) if m[1] else (WEEKDAYS[m[3]], WEEKDAYS[m[4]])
    return WB + a + WB + "ถึง" + WB + b + WB


def _same_word(m: re.Match) -> str:
    _rising(m[1], m[4], m[0])
    return f"{m[1]}{m[2]}{m[3]}{WB}ถึง{WB}{m[4]}"


def _same_label(m: re.Match) -> str:
    _rising(m[3], m[4], m[0] + m[1] + m[4])
    return f"{m[1]}{m[2]}{m[3]}{WB}ถึง{WB}"


def _word_ranges(s: str) -> str:
    """Dashes between two dates, days, clock words or counted things: ถึง, never a silent gap."""
    s = _WEEKEND.sub(lambda m: ("เสาร์" if m[1] == "ส." else m[1]) + WB + "อาทิตย์" + WB, s)
    for rx in _WORD_DASHES:
        s = rx.sub(rf"\1{WB}ถึง{WB}", s)
    return _SAME_LABEL.sub(_same_label, _SAME_WORD.sub(_same_word, s))


def _fraction(m: re.Match) -> str:
    """1/2 ถ้วย, 1 1/2 ถ้วย. Only before a measure: 112/1 is a house number."""
    if int(m[2]) >= int(m[3]):
        return m[0]
    return _w((number_words(int(m[1])) if m[1] else []) + ["เศษ"] + number_words(int(m[2])) + ["ส่วน"] + number_words(int(m[3])))


def _moo_address(m: re.Match) -> str:
    return m[0] if _SCHOOL.search(m.string[:m.start()]) else f"{WB}หมู่{WB}{m[1]}"


def _level_range(m: re.Match) -> str:
    """ป.1-ป.6, ม.4-6"""
    _rising(m[2], m[4], m[0])
    return f"{m[1]}{m[2]}{WB}ถึง{WB}{m[3] or ''}{m[4]}"


def _moo(m: re.Match) -> str:
    """12 ม.4 in an address is หมู่ 4, not 12 metres."""
    if _HOUSE.search(m.string[:m.start()]) or re.match(rf"\d+\s*(?:[ตถซ]\.|ตำบล|ถนน|ซอย)", m.string[m.end():]):
        return " หมู่ "
    if m.group(1):                                           # ยาว 12 ม. 4 ด้าน: a metre
        return m.group(0)
    raise NormalizeError("ambiguous_abbreviation", f"{m.group(0)!r} between two numbers: metre or หมู่?")


def _amphoe(m: re.Match) -> str:
    if not _PLACE.search(m.string) or re.search(r"อาจารย์\s*$", m.string[:m.start()]):
        raise NormalizeError("ambiguous_abbreviation", "อ. before a name: อำเภอ or อาจารย์? write it in full")
    return WB + "อำเภอ" + WB


@lru_cache(maxsize=2)
def _word_list(min_count: int) -> frozenset:
    from pythainlp.corpus import thai_words
    from pythainlp.corpus.tnc import unigram_word_freqs
    freq = dict(unigram_word_freqs())                         # the word list also holds abbreviations (บขส สตช); they are rare
    return frozenset(w for w in thai_words() if re.fullmatch("[ก-ฮ]{2,5}", w) and freq.get(w, 0) >= min_count) - _ACRONYMS


def _is_word(letters: str) -> bool:
    """Letters without vowel signs that are ordinary Thai: ตลก, or two common words in a row (คนจน). กกต is not."""
    return letters in _word_list(100) or letters not in _ACRONYMS and any(
        {letters[:i], letters[i:]} <= _word_list(1000) for i in range(2, len(letters) - 1))


def _dotted(m: re.Match) -> str:
    s = m.group(1)
    if s in _TWO_RANKS:
        raise NormalizeError("ambiguous_abbreviation", f"{s}: นาวา... or นาวาอากาศ...? write it in full")
    if s in ABBREV:
        return WB + ABBREV[s] + WB
    if _TITLE_RUN.fullmatch(s):
        return WB + WB.join(TITLES[t + "."] for t in s.split(".")[:-1]) + WB
    letters = s.replace(".", "")
    if s.count(".") == 1 and len(letters) > 1:               # "กกต. ประกาศ" is an abbreviation, "ตลก. แล้ว" a full stop
        more = re.match(rf"\s*[{TH}\d{_NS}{WB}]", m.string[m.end():])
        if not re.fullmatch("[ก-ฮ]+", letters) or _is_word(letters) or not more and letters not in _ACRONYMS:
            return s
    if not re.fullmatch("[ก-ฮ]+", letters):
        raise NormalizeError("unknown_abbreviation", s)
    return WB + WB.join(THAI_LETTERS[c] for c in letters) + WB


def _latin(m: re.Match) -> str:
    s = m.group(0)
    hit = LATIN_WORDS.get(s.lower()) or LATIN_WORDS.get(s.lower().replace("-", ""))
    if hit:
        return WB + hit + WB
    if s.isupper() and len(s) <= 6 and s.isalpha() or len(s) == 1:
        return WB + WB.join(LATIN_LETTERS[c] for c in s.upper()) + WB
    raise NormalizeError("unknown_latin_word", f"{s!r}: add it to latin_words.tsv")


def _clean(text: str) -> str:
    s = unicodedata.normalize("NFC", text)
    s = s.translate({ord("๐") + i: str(i) for i in range(10)})
    s = re.sub("[\u200c\u200d\u2060\ufeff\u00ad\ufe0f]", "", s).replace("\u00a0", " ")
    s = s.replace("เเ", "แ").replace("ํา", "ำ")
    s = re.sub("ํ([่-๋])า", r"\1ำ", s)                       # nikhahit + tone + aa -> tone + sara am
    s = re.sub("ำ([่-๋])", r"\1ำ", s)                         # tone typed after sara am
    s = re.sub("([่-๋])([ัิ-ู])", r"\2\1", s)                  # tone typed before the vowel sign
    s = re.sub("([ะ-ู็-์])\\1+", r"\1", s)                     # doubled signs (ค่่ะ)
    s = re.sub("[\"“”„«»'‘’`~*_]", "", s)                      # quotes and decoration carry no sound
    s = re.sub(r"[()\[\]{}]", ",", s)
    return re.sub(r"\.{2,}|…", ",", s)


def _tidy(s: str) -> str:
    """One space at most, marks written 'a, b', one mark at a time (the strongest wins), none at the start."""
    s = re.sub(rf"(?<!{_NE}) *{_NS}", WB, s)                   # "ราคา 2500": the space is typography, not a phrase end
    s = re.sub(rf"{_NE} +(?={WB}*(?:{_COUNTED}))", WB, s)
    s = re.sub(f"[{_NS}{_NE}]", WB, s)
    s = re.sub(rf"\s+", " ", s)
    s = re.sub(rf"[ {WB}]*([{_PUNCT}])[ {WB}]*", r"\1 ", s)
    s = re.sub(rf"(?:[{_PUNCT}] ){{2,}}", lambda m: min(m.group(0)[::2], key="?!.—;:,".index) + " ", s)
    s = re.sub(rf"[ {WB}]* [ {WB}]*", " ", s)
    s = re.sub(rf"{WB}+", WB, s)
    return s.strip(" " + WB).lstrip(_PUNCT + " ")


def normalize_text(text: str) -> str:
    s = _clean(text)
    if _URL.search(s):
        raise NormalizeError("url_or_email", _URL.search(s).group(0))
    s = re.sub(r"\s*ๆ", "ๆ", s)
    for short, full in _PAIYAN.items():
        s = s.replace(short, full)
    s = s.replace("ฯลฯ", WB + "และอื่นๆ").replace("ฯพณฯ", "พะนะท่าน").replace("ฯ", "")   # กรุงเทพฯ is read กรุงเทพ
    s = re.sub(r"(?<=\d)\.-\s?บาท", ".-", s)                      # 1,299.- บาท: .- already says baht
    s = _BAHT_DOT.sub(r"\1บาท", s)
    if _HALF_HOUR.search(s):
        raise NormalizeError("ambiguous_time", f"{_HALF_HOUR.search(s)[0]!r}: write hours and minutes")
    s = _FRACTION.sub(_fraction, s)
    s = _TIMES.sub(WB + "คูณ" + WB, s)
    s = _DMY.sub(lambda m: _date(m[1], int(m[2]), int(m[3]), int(m[4]), m[0]), s)
    s = _YMD.sub(lambda m: _date(m[1], int(m[4]), int(m[3]), int(m[2]), m[0]), s)
    s = _DATE_RANGE.sub(rf"\1{WB}ถึง{WB}", s)
    s = _TIME_RANGE.sub(_time_range, s)
    s = _CLOCK.sub(_clock, s)
    s = _DIGITWISE.sub(lambda m: (m[1] or m[3]) + _w(_digits(m[2] or m[4])), s)
    s = _PHONE.sub(lambda m: _w((["บวก"] if m[0][0] == "+" else []) + _digits(m[0])), s)
    s = re.sub(rf"(?<=\d)\.-\s?[-–]?\s?(?=(?:{_N})\.-)", "-", s)        # 100.-200.-
    s = _CUR_RANGE.sub(_currency_range, s)
    s = _PRE_CUR.sub(lambda m: _w(_num(m[2]) + [m[3], CURRENCY[m[1]]] if m[3] else _baht(m[2], CURRENCY[m[1]])), s)
    s = _DASH_BAHT.sub(lambda m: _w(_num(m[1]) + ["บาท"]), s)
    s = _SUF_CUR.sub(lambda m: _w(_baht(m[1], CURRENCY.get(m[2], m[2]))), s)
    s = _UNIT_RANGE.sub(r"\1-\3", s)
    s = _word_ranges(s)
    s = _NAME_RANGE.sub(_name_range, s)
    s = _LEVEL_RANGE.sub(_level_range, s)
    s = _LAND_TITLE.sub(f"{WB}นอ{WB}สอ{WB}", s)
    s = _MOO.sub(_moo, _MOO_ADDRESS.sub(_moo_address, s))
    s = _UNIT.sub(lambda m: WB + UNITS[m[1] or m[2]], s)
    s = _RANGE.sub(_range, s)
    left = _LEFT_DASH.search(s) or _OPEN_DASH.search(s) or _JOINED_DASH.search(re.sub("|".join(_DASH_NAMES), "", s))
    if left:                                                   # never lose a dash between two numbers without saying so
        raise NormalizeError("ambiguous_dash", f"{re.sub(f'[{_NS}{_NE}{WB}]', '', left.group(0))!r}: write ถึง or a space")
    s = _ALNUM.sub(WB, s)
    s = re.sub(r"(?<=\d):(?=\d)", WB + "ต่อ" + WB, s)            # 16:9, 2:1 (clock times are gone by now)
    s = re.sub(r"(?<=\d)\s?/\s?(?=\d)", WB + "ทับ" + WB, s)       # 112/1, house numbers
    s = _NUMBER.sub(lambda m: _w(_num(m[0])), s)
    s = _PROF.sub(f"{WB}ศาสตราจารย์{WB}", s)
    s = _AMPHOE.sub(_amphoe, s)
    s = _KNOWN_GLUED.sub(lambda m: WB + ABBREV[m[0]] + WB, s)
    s = _DOTTED.sub(_dotted, s)
    glued = re.search(rf"[{TH}]+\.{WB}*[{TH}]", s)             # ปีก.ล.ต.: where the abbreviation starts is unknown
    if glued:
        raise NormalizeError("unknown_abbreviation", f"{glued.group(0)!r}: put a space before it or a space after a full stop")
    s = _LATIN.sub(_latin, s)
    s = re.sub(f"[{re.escape(''.join(SIGNS))}]", lambda m: WB + SIGNS[m[0]] + WB, s)
    s = re.sub(r"\s[-–—]+\s|[–—]+|--+", "—", s)
    s = s.replace("-", " ")
    s = _tidy(s)
    bad = sorted(set(_OK.sub("", s)))
    if bad:
        raise NormalizeError("unreadable_character", ", ".join(f"{c!r} {unicodedata.name(c, hex(ord(c)))}" for c in bad))
    if not re.search("[ก-ฮ]", s):
        raise NormalizeError("nothing_to_say", repr(text))
    orphan = re.search(rf"(?:^|[^ก-ฮัิ-ู])[่-๋]|(?:^|[ {WB}{_PUNCT}])[ะ-ู็-์ๆ]", s)
    if orphan:
        raise NormalizeError("broken_spelling", f"mark without its letter near {s[max(0, orphan.start() - 6):orphan.end() + 6]!r}")
    return s


def teacher_text(normalized: str) -> str:
    """The string to give VoxCPM2: same words, without the invisible word boundaries."""
    return normalized.replace(WB, "")


def manifest_fields(raw: str) -> dict:
    """The two strings a data manifest must keep: `teacher_text` for VoxCPM2, `text` (with U+200B) for phonemize()."""
    norm = normalize_text(raw)
    return {"teacher_text": teacher_text(norm), "text": norm}
