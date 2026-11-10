"""Page voting: one failed box drops the whole page.

Two readings of a box agree when both have no text (no letter or digit after normalization:
icons, bullets, decorations), or both have text and the normalized strings are identical.

check_single  rejects a missing or multi-line answer from one voter.
compare       checks a voter against A; returns a drop reason, or None when they agree.
vote_page     returns (reason, detail) for the first failing box, or (None, None).
"""
from __future__ import annotations

import re

from ocrsaai.textnorm import normalize

HAS_CHAR = re.compile(r"[^\W_]")


def has_text(t: str) -> bool:
    return bool(HAS_CHAR.search(t or ""))


def check_single(raw: str | None, stage: str) -> str | None:
    if raw is None:
        return f"error_{stage}"
    if "\n" in raw.strip():
        return f"multiline_{stage}"
    return None


def compare(reference_raw: str | None, other_raw: str | None, cfg: dict, stage: str) -> str | None:
    bad = check_single(other_raw, stage)
    if bad:
        return bad
    ref = normalize(reference_raw, cfg)
    oth = normalize(other_raw, cfg)
    if not has_text(ref) and not has_text(oth):
        return None
    if has_text(ref) != has_text(oth):
        return f"text_vs_notext_{stage}"
    if len(oth) > cfg.get("max_len_ratio", 3.0) * max(len(ref), 1) + 5:
        return f"hallucination_{stage}"
    if ref != oth:
        return f"disagree_{stage}"
    return None


def vote_page(lines: list[dict], cfg: dict, stage: str, key: str) -> tuple[str | None, str | None]:
    for ln in lines:
        reason = compare(ln["a_text"], ln.get(key), cfg, stage)
        if reason:
            detail = f"box {ln['idx']} ({ln.get('kind')}): A={ln['a_text']!r} {stage}={ln.get(key)!r}"
            return reason, detail[:500]
    return None, None
