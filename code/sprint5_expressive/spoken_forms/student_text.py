"""student_text.py: text typed for a voice with feelings -> the form it learnt: เขา (he, she) -> เค้า, ไหม (question) -> มั้ย, ฉัน -> ชั้น, in every mode.
  python student_text.py "ประโยค" ["ประโยค" ...]          prints what the voice is given
The guards (spoken_v2.KEEP) and two lists, STAYS (not to be changed) and PERSON (changed although a guard takes it for a hill or a monk's meal), are hand-made and not complete. Normalise first, then the rule."""
import os, re, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path += [p for p in (H, os.path.abspath(H + "/../../sprint4_tiny/stage0/frontend")) if p not in sys.path]
from spoken_v2 import KEEP, SAY
from thai_frontend.normalize import normalize_text

TITLE = r"(?:น้อง|พี่|คุณ|หนู|ป้า|น้า|ครู|ยาย)"; BREAK = r"(?:^|[ .,!?;:—])"
# every pattern has ONE group: the word it speaks about
STAYS = (
    r"(?:ชาว|ขุน|ช่อง|เหลี่ยม|ง่าม|ซอก|โคน|โตรก|แนว|สวม)(เขา)",                                              # hills, and สวมเขา
    r"(เขา)(?=ชะเมา|สุกิม|สอยดาว|หินซ้อน|สามร้อยยอด|สามยอด|หลวง|พนมรุ้ง|กระโดง|พระแทว|อีโต้|อกทะลุ|รูปช้าง|หัวโล้น|ฉกรรจ์|สมิง|ช่องกระจก|ตะปู|พิงกัน|ชนไก่|กระทิง|แพะ|แรด|ลูกโน้น|ลูกนู้น|ลูกใหญ่|ลูกเล็ก|ลูกเตี้ย|ลูกสูง|ลูกย่อม|ลูกเดียว|ลูกโดด|ทั้งลูก|สองลูก|หลายลูก)",      # places, horns, "a hill"
    r"มี(เขา)(?=ยาว|แหลม|โค้ง|โง้ง|งอก|คู่|สองอัน|สองข้าง|ล้อม|โอบ)",                                              # an animal has horns; hills around
    r"(?:วัว|ควาย|กวาง|แพะ|แกะ)(?:ตัว(?:นี้|นั้น|โน้น))?(เขา)(?=หัก)",                                             # a broken horn (เขาหักหลัง stays a person)
    r"(?:ด้านหลัง|ข้างหน้า|รอบๆ)เป็น(เขา)(?=สูง)", r"(?:ลาม|ปกคลุม)(?:ไป)?ทั้ง(เขา)", r"ทั่วทั้ง(เขา)", r"ป่าและ(เขา)(?=$|[ .,!?;:—])",
    r"(?:แพร|ด้าย)(ไหม)", r"(ไหม)(?=ดิบ|แท้|เทียม|ปัก|แพรวา|สังเคราะห์)", r"ตัว(ไหม)(?=กิน|ชัก|ทำรัง|ฟัก)", r"(?:รัง|หนอน)(ไหม)(?=มี|สี|ของ|กิน|เป็น|และ)",      # silk
    r"(?<!มี)หนอน(ไหม)(?![ .,!?;:—]|ครับ|คะ|ค่ะ|จ๊ะ|ล่ะ|$)", r"(?:ถัก|ปัก|กรอ|ม้วน)(ไหม)(?=สี|เส้น|ทอง)",
    r"(?:^|[.!?] ?)(ไหม)",                                                                                     # no question word opens a sentence: a name or silk
    r"(?:ชาวบ้าน|เกษตรกร|อาชีพ|ฟาร์ม)(?:เลี้ยง|ทอ|สาว|ย้อม)(ไหม)", r"(?:^|[ ])การ(?:เลี้ยง|ทอ|สาว|ย้อม)(ไหม)",
    BREAK + TITLE + r"(ไหม)", TITLE + r"(ไหม)(?=บอก|ไป|มา|อยู่|เป็น|ชอบ|ฝาก|ถาม|กลับ|โทร|ทำ|พูด|ถึง)",          # ไหม as a name: at the start of a phrase, or with a verb behind it
    r"(?:ผม|ฉัน|ชั้น|หนู|เธอ|เค้า|เขา|เพื่อน|แมว|หมา|ลูก|สาว)ชื่อ(ไหม)",
    r"(?:พระ|พระอาจารย์|สงฆ์|หลวงพ่อ|หลวงตา|หลวงปู่|หลวงพี่|เณร)(?:กำลัง|จะ|ยังไม่|ได้)?(ฉัน)(?=ข้าว|อาหาร|เช้า|น้ำ|เสร็จ|แล้ว|เพล|มัง|ภัตตา)",      # a monk eats
    r"(?:พระ|สงฆ์|เณร|หลวง(?:พ่อ|ตา|ปู่|พี่))กำลัง(ฉัน)(?=อยู่)", r"นิมนต์(?:ท่าน|พระ|หลวง(?:พ่อ|ตา|ปู่|พี่))?(ฉัน)",
    r"(?:กัน|สัมพันธ์|รัก|นับถือ)(ฉัน)(?=มิตร|เพื่อน|พี่น้อง|ญาติ|สามีภรรยา|ชู้สาว)", r"(ฉัน)(?=ใด ?ก็ ?ฉันนั้น)", r"ฉันใด ?ก็ ?(ฉัน)(?=นั้น)", r"(ฉัน)(?=ทานุ|ทาคติ)",
)
PERSON = (
    r"(?:ตลาด|ฉลาด|ประหลาด|เจ้าชาย|มองข้าม|เกิดขึ้น|แปลง|สุดยอด|ทีหลัง)(เขา)",                                   # ตลาดเขา is not ลาดเขา
    BREAK + r"หลัง(เขา)(?=ไป|มา|กลับ|ออก|จาก|พูด|บอก)", r"(เขา)(?=สกปรก|สกัด|หลักแหลม|หลักการ|หลักฐาน|ใหญ่กว่า|ใหญ่โต|ค้อม|ค้อน|วังเวง)",
    r"(?:ซา|เบา|สงบ|ดึก|เย็น|ลด)ลง(เขา)", r"(?:โต|แก่|รวย|ดัง)ขึ้น(เขา)", r"ราคา(?:มัน)?ขึ้น(เขา)",                  # ..ลง, ..ขึ้น: the verb belongs to the words before
    r"ข้างบน(เขา)(?=บอก|สั่ง|ยังไม่รู้|ว่ามา)", r"(?:ฝ่าย|เพื่อน|แฟน)ชาย(เขา)",
    r"(ฉัน)(?=เพลีย|เพลิ|เพลง|ทะเล)",                                                                              # ฉันเพลีย is not ฉันเพล, ฉันทะเลาะ is not ฉันทะ
)


def rule(text):
    """the word rule alone, on text that is already normalised; invisible characters between letters are looked through"""
    at = [i for i, c in enumerate(text) if c not in "\u200b\u200c\u200d\ufeff"]; bare = "".join(text[i] for i in at)
    hit = {m.start(2) for m in re.finditer(f"({KEEP})|(เขา|ไหม|ฉัน)", bare) if m[2]}                              # exactly what spoken_v2.change changes
    for P, do in ((PERSON, hit.update), (STAYS, hit.difference_update)): do({m.start(1) for p in P for m in re.finditer(p, bare)})
    for i in sorted(hit, reverse=True):
        w = bare[i:i + 3]; text = text[:at[i]] + SAY[w] + text[at[i + len(w) - 1] + 1:]
    return text


def student_text(text):
    """what a student's text reader gets: normalised, then in spoken form"""
    return rule(normalize_text(text))


if __name__ == "__main__":
    for t in sys.argv[1:]: print(student_text(t))
