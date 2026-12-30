"""Ids for the engine, one sentence per line (phoneme tone place phoneme tone place ...), from the Python front end the voices are trained with.
  PYTHONPATH=code/sprint4_tiny/stage0/frontend python ids.py < TEXTS > IDS.txt"""
import sys
from thai_frontend import phonemize
for t in sys.stdin.read().split("\n"):
    if not t.strip(): continue
    u = phonemize(t); print(*(int(x) for ids in zip(u.phoneme_ids, u.tone_ids, u.syl_pos) for x in ids))
