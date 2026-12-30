"""Thai CER text form. normalise_th is IMPORTED from the frozen Sprint 1 judge file, never copied, so that the student,
the filters and the older results all use one definition. Upstream norm_cer() must not be used for Thai: its [^\\w\\s]
rule deletes every Thai tone mark and most vowel signs."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_JUDGES = Path(os.environ.get("THAI_JUDGES_DIR", Path(__file__).resolve().parents[4] / "sprint1" / "judges"))
if not (_JUDGES / "judge_api.py").exists():
    raise ImportError(f"judge_api.py not found in {_JUDGES}; set THAI_JUDGES_DIR")
if str(_JUDGES) not in sys.path:
    sys.path.append(str(_JUDGES))
from judge_api import normalise_th  # noqa: E402  (needs numpy only; the models load lazily)

from .normalize import NormalizeError, normalize_text  # noqa: E402


def norm_cer(text: str) -> str:
    """Drop-in for upstream norm_cer(). Digits stay digits, as frozen."""
    return normalise_th(text)


def norm_cer_spoken(text: str) -> tuple[str, bool]:
    """(form, spelled_out): digits, dates and abbreviations spelled out first, so an ASR that writes '25' for ยี่สิบห้า is
    not charged. If our normaliser refuses the text (ASR output can hold anything) the frozen form is returned with
    False; count those, do not hide them. Use it for the training filter; report the frozen norm_cer beside it."""
    try:
        return normalise_th(normalize_text(text)), True
    except NormalizeError:
        return normalise_th(text), False
