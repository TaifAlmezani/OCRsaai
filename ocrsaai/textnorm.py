"""Text normalization, used only to decide whether two readings are equal.

Settings come from the vote section of config.yaml. Tashkeel is kept and compared, and
punctuation is strict. Tatweel and invisible marks (bidi marks, ZWJ/ZWNJ, BOM) are removed and
Arabic presentation forms become base letters. Alef forms, ي/ى, ة/ه and Arabic-Indic vs Latin
digits are never merged. PUNCT_MAP is used only when strict_punct is false.
"""
from __future__ import annotations

import re
import unicodedata

TASHKEEL = re.compile("[ؐ-ًؚ-ٰٟۖ-ۜ۟-۪ۨ-ۭ]")
INVISIBLE = re.compile("[​-‏‪-‮⁦-⁩﻿؜­]")
TATWEEL = "ـ"
ARABIC_LETTER = re.compile("[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-ﻼ]")
LATIN_LETTER = re.compile("[A-Za-zÀ-ɏ]")

PUNCT_MAP = str.maketrans({
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
    "‘": "'", "’": "'", "‚": "'",
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
    "،": ",", "؛": ";", "؟": "?",
})


def _presentation_to_base(s: str) -> str:
    out = []
    for ch in s:
        if "ﭐ" <= ch <= "﷿" or "ﹰ" <= ch <= "ﻼ":
            out.append(unicodedata.normalize("NFKC", ch))
        else:
            out.append(ch)
    return "".join(out)


def normalize(text: str | None, cfg: dict) -> str:
    if text is None:
        return ""
    t = text
    if cfg.get("strip_invisible", True):
        t = INVISIBLE.sub("", t)
    if cfg.get("presentation_forms_to_base", True):
        t = _presentation_to_base(t)
    t = unicodedata.normalize("NFC", t)
    if cfg.get("strip_tatweel", True):
        t = t.replace(TATWEEL, "")
    if not cfg.get("keep_tashkeel", True):
        t = TASHKEEL.sub("", t)
    if not cfg.get("strict_punct", True):
        t = t.translate(PUNCT_MAP)
    return " ".join(t.split())


def script_of(text: str) -> str:
    ar = len(ARABIC_LETTER.findall(text))
    la = len(LATIN_LETTER.findall(text))
    if ar and la:
        return "mixed"
    if ar:
        return "ar"
    if la:
        return "en"
    return "other"


def arabic_ratio(texts) -> float:
    ar = la = 0
    for t in texts:
        ar += len(ARABIC_LETTER.findall(t or ""))
        la += len(LATIN_LETTER.findall(t or ""))
    return ar / (ar + la) if (ar + la) else 0.0
