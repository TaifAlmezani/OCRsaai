"""R3 inventory: one row of PDF-only features per table box of the GASTAT and Umm Al-Qura pools, so we know how
many tables of each kind (direction, spans, row-header column, totals row, styling) exist before picking R3.
No model, no GPU, no network: pdfplumber on the text layer and drawing objects, pypdfium2 only for eye-check crops.

  python -m ocrsaai.tables.r3_inventory run --stage 1 [--workers 12]   # stage 1 sample (see below)
  python -m ocrsaai.tables.r3_inventory run --stage 2                  # every other table page of both pools
  python -m ocrsaai.tables.r3_inventory summary                        # rebuild summary.md from the JSONL
  python -m ocrsaai.tables.r3_inventory eyecheck                       # crops + contact sheets for a person
  python -m ocrsaai.tables.r3_inventory batch1                         # dir_guess against batch 1 labels

Output: DATA_ROOT/tables/r3/inventory/<source>.jsonl (appended, a run skips tables already there, a broken page
gives rows with "error") and summary.md. Table id = <page id>_t<k>, page id = <source>__<pdf stem>_p<page:04d>
whether or not the page is rendered, k = order of crops.py (deduped boxes sorted top to bottom, then right to
left). Batch 2 dropped chart boxes before numbering, so a k there can differ from k here on pages with a chart.

Stage 1 strata (sample field; weight = pages of the stratum / pages sampled, used for projections):
gastat_rendered (every rendered GASTAT table page), gastat_unrendered (1,500 random, seed 20261206),
ummalqura (1,500 random, same seed, batch pages excluded), batch_pages (Umm Al-Qura pages of batch 1 and 2, so
batch 1 labels can be compared). Stage 2 adds every remaining table page as "rest" (weight 1).

Coordinates: the layout scan rendered pages without applying /Rotate, so its pixels map straight onto the
pdfplumber page (same aspect); a page whose aspect differs is recorded as an error.

Features per table (PDF only; Arabic words are never trusted, only positions, scripts, digits and drawings):
- scan: fewer than 5 visible characters under the box (true scans, and also GASTAT pages whose text is drawn as
  outlines or images). text_broken: more than 30% of the characters are unmapped glyphs (cid), or under half are
  letters or digits. arabic_xt: Arabic stored in a Latin-1 font encoding (Arabic XT fonts in Umm Al-Qura), so
  the Latin count is overstated and bilingual is null. orient: glyph direction by majority, as
  crops.pdf_orientation ("0" upright). Glyphs whose matrix is a little skewed count as upright (pdfplumber
  would build vertical words from them).
- Letter and digit counts after NFKC (presentation forms become letters). bilingual: 15 or more letters of
  each script, each at least 15% of the letters.
- Grid: pdfgrid's find_tables order with a check: ruling lines ("lines"), else ruled rows with columns from
  text positions ("text_cols"), else text positions ("text"). A ruled grid is refused when more than 30% of
  its cells that hold words span several columns (a body without vertical rules). Cells are placed by
  pdfgrid.grid_from_cells with physical columns (c = 0 is the leftmost). has_spans: a non-empty cell with
  rowspan or colspan > 1, or a header phrase that covers two or more body number columns. header_rows: leading
  grid rows with no number cell (years do not count), or the rowspan of the first row's cells when larger.
  multi_header: on a ruled grid, two or more header rows or a colspan in the header; on a text grid (where
  wrapped and bilingual header lines look like extra rows) only a header phrase covering two or more number
  columns. Grid rows or columns under 4 pt (double rules) are left out of the styling check.
- Text lines: words grouped by vertical overlap, then into phrases (gap under 0.6 of the line height, so a code
  and its label such as "01 - Crop" stay one phrase). A phrase is a number (digits with . , ٫ ٬ / : separators,
  %, brackets, a dash or dots for an empty value, a trailing م or هـ), text (has a letter, an unmapped glyph,
  or is a range such as 15-19 or 65+) or other. Body lines: lines with a number phrase that is not a row of
  years. Header lines: lines above the first body line.
- stub_left / stub_right (label column): on a ruled grid, per body row the outermost non-empty cell on that
  side (a rowspan cell counts in every row it covers); else per body line the outermost phrase. A row counts
  when some other cell is a number (not a year); the side is a label column when its outermost cell is text in
  60% or more of 3 or more such rows. When both sides qualify and one side's text blocks (the outer run of
  text cells) repeat (under 30% distinct) while the other side's are at least twice as distinct, only the other
  side is kept; else stub_both. stub_distinct keeps the distinct shares. row_header: any of the three.
- serial: the leftmost (or rightmost) phrase of the body lines is a whole number going up by 1 down the table
  (at least 4 values, 60% of steps are +1, digits read either way round); serial_<side>_kind says "years",
  "from_1" or "continued". serial_head: the header phrase on that edge is the letter م, "No." or "#".
  key_left / key_right (index column): the edge holds numbers or codes (1.2, 8506.10) that go up in 80% of the
  steps, for at least half of the body lines; dates are not codes.
- totals_row: a body line holding a number and a text phrase that says total (اجمالي, جمالي, مجموع, الجمله,
  total), matched after NFKC, tatweel removal, alef/yaa/taa-marbuta folding and space removal, on the phrase
  and on the phrase reversed (visual order). null when there is no text layer, the text is broken, there are no
  body lines, or the text is Arabic XT without an English "Total". totals_how: forward, reversed or latin.
- Styling: filled rectangles and paths inside the box, skipping white and near-white (every RGB channel >=
  0.95), the page background (a fill over 80% of the page), lines drawn as rectangles (under 2 pt thick) and
  a panel behind the whole table (over 85% of the box). Each grid slot takes the colour that covers 60% of it.
  header_fill: a filled slot in the header rows. column_fill: one or more columns (at most half of them)
  filled in 60% or more of the body rows (2 or more). In the other columns a body row is filled when half its
  slots are: zebra: two or more filled rows and the row state (colour or none) changes on 60% or more of the
  steps between body rows (4 or more body rows); body_tint: 90% of body rows filled with one colour.
  cell_highlight: 1 to max(3, 15% of the slots) filled cells outside filled rows and columns. other: anything
  else (style_detail: row_fill for one or two filled rows, often a totals row; many_rows, body_tint,
  many_cells, no_grid, panel). none: no fill left. null for scans.
- long: 30 or more grid rows or body lines. chart_overlap: share of the box the layout model also marks chart
  or image.

Direction rule (dir_guess; a person confirms every direction later). The first column on the page is the
label column, the serial or index column, or the side a header year sequence starts from. Each signal votes:
  serial column (from_1, years, or header م/No.) left -> ltr, right -> rtl: 2; a serial that does not start at
  1 or 2: 1. index column on one side only (and no serial): 2 for that side.
  label column on one side only: 2, or 1 when its text blocks repeat (under 30% distinct); no vote when a
  serial column sits on the other side (in Umm Al-Qura notices the leftmost column is often text data such as
  dates, with the م column on the right). stub_both gives no label vote.
  header years ascending left to right -> ltr, descending -> rtl: W_YEARS (1).
  a total column at the far left / right: W_TOTAL (0). Measured on stage 1 against the label column side: a
  total column at the far right went with right-side labels 41 times and left-side labels 0 times, so it
  marks nothing; it stays in dir_evidence only. Script share is recorded but never votes.
  A side wins with 2 or more points and no point for the other side; anything else is "unsure". Sideways
  glyphs (orient not "0"), scans and boxes without text lines give "unsure".
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import signal
import sqlite3
import time
import unicodedata
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from .common import DATA, SOURCES, dedupe_boxes, read_jsonl
from .filters import overlap
from .pdfgrid import grid_from_cells
from .pdftext import AR_DIGITS, open_page

OUT = DATA / "tables" / "r3" / "inventory"
SEED = 20261206
STAGE1_N = 1500
PAGE_TIMEOUT = 180
W_YEARS = 1
W_TOTAL = 0

AR_LETTER = re.compile(r"[ء-غف-يٱ-ۓ]")
LAT_LETTER = re.compile(r"[A-Za-z]")
XT_CHAR = re.compile(r"[¡-ÿƒˆ˜‘-„†-‰ŒœŠšŸŽž]")
AR_DIG = re.compile(r"[٠-٩۰-۹]")
LAT_DIG = re.compile(r"[0-9]")
NUMTOK = re.compile(r"^[%٪]?[(\[]?[-–−+]?[0-9٠-٩۰-۹]+(?:[.,٫٬/:][0-9٠-٩۰-۹]+)*\s?[%٪]?[)\]]?[%٪*]?$")
RANGE = re.compile(r"^(?:[0-9٠-٩۰-۹]+\s?[-–]\s?[0-9٠-٩۰-۹]+|\+[0-9٠-٩۰-۹]+|[0-9٠-٩۰-۹]+\+)$")
NULLTOK = {"-", "–", "—", "−", "..", "...", "…", "*", "**", "x", "×", "--"}
TOTAL_RE = re.compile(r"اجمالي|جمالي|مجموع|الجمله|total", re.I)
SERIAL_HEAD = {"م", "no", "no.", "#", "s/n", "s.n"}


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").replace("ـ", "")
    return s.translate(str.maketrans("أإآٱىة", "اااايه"))


def total_match(s: str) -> str | None:
    f = fold(s).replace(" ", "")
    if TOTAL_RE.search(f):
        return "latin" if re.search(r"total", f, re.I) else "forward"
    if TOTAL_RE.search(f[::-1]):
        return "reversed"
    return None


def rgb(col) -> tuple | None:
    if col is None:
        return None
    if isinstance(col, (int, float)):
        col = (col,)
    try:
        v = [float(x) for x in col]
    except (TypeError, ValueError):
        return None
    if len(v) == 1:
        return (v[0],) * 3
    if len(v) == 3:
        return tuple(v)
    if len(v) == 4:
        c, m, y, k = v
        return ((1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k))
    return None


def hexcol(c: tuple) -> str:
    return "#" + "".join(f"{max(0, min(255, round(x * 255))):02x}" for x in c)


def tok_kind(t: str) -> str:
    s = fold(t).strip()
    if not s:
        return "other"
    if s in NULLTOK:
        return "num"
    core = s.strip("مه")
    if RANGE.match(core):
        return "text"
    if core and NUMTOK.match(core):
        return "num"
    if AR_LETTER.search(s) or LAT_LETTER.search(s) or XT_CHAR.search(s) or re.search(r"[\ue000-\uf8ff]", s):
        return "text"
    return "other"


def int_val(t: str) -> list[int]:
    d = re.sub(r"\D", "", fold(t).translate(AR_DIGITS))
    if not d or len(d) > 4:
        return []
    return sorted({int(d), int(d[::-1])})


def year_of(t: str) -> int | None:
    for v in int_val(t):
        if 1900 <= v <= 2100 or 1300 <= v <= 1500:
            return v
    return None


def is_seq(vals: list[list[int]]) -> bool:
    if len(vals) < 4:
        return False
    best = 0
    for pick in (0, -1):
        seq = [v[pick] for v in vals]
        best = max(best, sum(b == a + 1 for a, b in zip(seq, seq[1:])))
    alt = 0
    for a, b in zip(vals, vals[1:]):
        alt += any(y == x + 1 for x in a for y in b)
    best = max(best, alt)
    return best >= 3 and best >= 0.6 * (len(vals) - 1)


def key_of(t: str) -> tuple | None:
    s = fold(t).translate(AR_DIGITS).strip("()")
    if not re.fullmatch(r"\d{1,12}(?:[./-]\d{1,6}){0,3}", s):
        return None
    parts = tuple(int(x) for x in re.split(r"[./-]", s))
    if len(parts) > 1 and any(1300 <= x <= 1500 or 1900 <= x <= 2100 for x in parts):
        return None
    return parts


def is_key(keys: list[tuple]) -> bool:
    """An index column: codes or numbers that go up down the table (HS codes, article numbers, years, serials
    that skip rows)."""
    if len(keys) < 3 or len(set(keys)) < 3:
        return False
    up = sum(b > a for a, b in zip(keys, keys[1:]))
    return up >= 0.8 * (len(keys) - 1)


def text_lines(words: list[dict]) -> list[list[dict]]:
    ws = sorted(words, key=lambda w: (w["top"] + w["bottom"]) / 2)
    lines: list[list[dict]] = []
    for w in ws:
        cy, h = (w["top"] + w["bottom"]) / 2, max(1.0, w["bottom"] - w["top"])
        if lines:
            L = lines[-1]
            ly = sum((x["top"] + x["bottom"]) / 2 for x in L) / len(L)
            if abs(ly - cy) < 0.5 * h:
                L.append(w)
                continue
        lines.append([w])
    return [sorted(L, key=lambda w: w["x0"]) for L in lines]


def phrases(line: list[dict]) -> list[dict]:
    h = sorted(w["bottom"] - w["top"] for w in line)[len(line) // 2]
    out: list[dict] = []
    for w in line:
        k = tok_kind(w["text"])
        if out and w["x0"] - out[-1]["x1"] < 0.6 * h:
            p = out[-1]
            p["x1"] = max(p["x1"], w["x1"])
            p["words"].append(w["text"])
            p["kind"] = "text" if "text" in (k, p["kind"]) else "num" if "num" in (k, p["kind"]) else "other"
            continue
        out.append({"x0": w["x0"], "x1": w["x1"], "kind": k, "words": [w["text"]],
                    "top": w["top"], "bottom": w["bottom"]})
    return out


def num_columns(body: list[list[dict]]) -> list[tuple[float, float]]:
    iv = sorted((p["x0"], p["x1"]) for L in body for p in L if p["kind"] == "num")
    cols: list[list[float]] = []
    for a, b in iv:
        if cols and a <= cols[-1][1]:
            cols[-1][1] = max(cols[-1][1], b)
        else:
            cols.append([a, b])
    return [tuple(c) for c in cols]


def line_features(words: list[dict]) -> dict:
    lines = [phrases(L) for L in text_lines(words)]
    lines = [L for L in lines if L]

    def years_row(L):
        ys = [p for p in L if p["kind"] == "num"]
        return len(ys) >= 2 and all(len(p["words"]) == 1 and year_of(p["words"][0]) for p in ys)

    body_idx = [i for i, L in enumerate(lines) if any(p["kind"] == "num" for p in L) and not years_row(L)]
    first = body_idx[0] if body_idx else len(lines)
    body = [lines[i] for i in body_idx]
    head = lines[:first]
    f: dict = {"n_lines": len(lines), "n_body_lines": len(body), "n_header_lines": len(head)}
    serial = None
    for side, pick in (("left", 0), ("right", -1)):
        vals = []
        for L in body:
            p = L[pick]
            if p["kind"] == "num" and len(p["words"]) == 1 and re.fullmatch(r"[0-9٠-٩۰-۹]{1,4}", fold(p["words"][0])):
                vals.append(int_val(p["words"][0]))
        if is_seq(vals):
            serial = "both" if serial else side
            kind = "years" if all(any(year_of(str(x)) for x in v) for v in vals) else "from_1" if min(vals[0]) <= 2 else "continued"
            f[f"serial_{side}_kind"] = kind
    for side, pick in (("left", 0), ("right", -1)):
        keys = []
        for L in body:
            p = L[pick]
            if len(L) >= 2 and p["kind"] == "num" and len(p["words"]) == 1:
                k = key_of(p["words"][0])
                if k:
                    keys.append(k)
        f[f"key_{side}"] = is_key(keys) and len(keys) >= 0.5 * len(body)
    serial_head = None
    for L in head:
        if len(L) >= 2:
            for side, pick in (("left", 0), ("right", -1)):
                t = fold(" ".join(L[pick]["words"])).strip().lower()
                if t in SERIAL_HEAD:
                    serial_head = side
    f["serial"], f["serial_head"] = serial, serial_head

    def edge(L, side):
        i = 0 if side == "left" else -1
        if serial in (side, "both") and len(L) >= 3 and L[i]["kind"] == "num":
            i = 1 if side == "left" else -2
        return L[i]

    share, distinct, nq = [], [], []
    for side in ("left", "right"):
        es, q = [], 0
        for L in body:
            e = edge(L, side)
            ser = [L[0]] * (serial in ("left", "both")) + [L[-1]] * (serial in ("right", "both"))
            others = [p for p in L if p is not e and not any(p is x for x in ser)]
            if len(L) < 2 or not any(p["kind"] == "num" for p in others):
                continue
            q += 1
            if e["kind"] == "text":
                i = L.index(e)
                step = 1 if side == "left" else -1
                block = []
                while 0 <= i < len(L) and L[i]["kind"] == "text":
                    block.append(" ".join(L[i]["words"]))
                    i += step
                es.append(" | ".join(block))
        nq.append(q)
        share.append(len(es) / q if q else 0.0)
        distinct.append(len(set(es)) / len(es) if es else 0.0)
    f["stub_share"] = [round(x, 2) for x in share] if max(nq) else None
    f["stub_distinct"] = [round(x, 2) for x in distinct] if max(nq) else None
    left = nq[0] >= 3 and share[0] >= 0.6
    right = nq[1] >= 3 and share[1] >= 0.6
    if left and right:
        if distinct[0] < 0.3 and distinct[1] >= 2 * distinct[0]:
            left = False
        elif distinct[1] < 0.3 and distinct[0] >= 2 * distinct[1]:
            right = False
    f["stub_left"], f["stub_right"], f["stub_both"] = left and not right, right and not left, left and right

    cols = num_columns(body)
    f["n_num_cols"] = len(cols)

    def col_of(p):
        cx = (p["x0"] + p["x1"]) / 2
        return min(range(len(cols)), key=lambda i: 0 if cols[i][0] <= cx <= cols[i][1]
                   else min(abs(cols[i][0] - cx), abs(cols[i][1] - cx)))

    span_hdr = 0
    for L in head:
        for p in L:
            if p["kind"] != "text":
                continue
            covered = sum(p["x0"] <= (a + b) / 2 <= p["x1"] for a, b in cols)
            span_hdr += covered >= 2
    f["header_span_phrases"] = span_hdr

    total_col = None
    if len(cols) >= 3:
        for L in head:
            for p in L:
                if p["kind"] == "text" and total_match(" ".join(p["words"])):
                    i = col_of(p)
                    total_col = "left" if i == 0 else "right" if i == len(cols) - 1 else total_col or "middle"
    f["total_col"] = total_col

    years = None
    for L in head + [L for L in lines if years_row(L)]:
        ys = [(p["x0"], year_of(p["words"][0])) for p in L if p["kind"] == "num" and len(p["words"]) == 1
              and year_of(p["words"][0])]
        if len(ys) >= 3:
            seq = [y for _, y in sorted(ys)]
            if all(b > a for a, b in zip(seq, seq[1:])):
                years = "asc_lr"
                break
            if all(b < a for a, b in zip(seq, seq[1:])):
                years = "desc_lr"
                break
    f["years"] = years

    tot, how = [], set()
    for i, L in zip(body_idx, body):
        for p in L:
            if p["kind"] == "text":
                m = total_match(" ".join(p["words"]))
                if m:
                    tot.append(body_idx.index(i))
                    how.add(m)
                    break
    f["totals_lines"] = tot
    f["totals_how"] = sorted(how)
    return f


def decide_dir(f: dict, script: str) -> tuple[str, list[str], dict]:
    ev, score = [], {"ltr": 0, "rtl": 0}

    def vote(side: str, w: int, why: str):
        ev.append(f"{why} -> {side}" + ("" if w else " (no vote)"))
        score[side] += w

    s = f.get("serial") or f.get("serial_head")
    if s in ("left", "right"):
        kind = f.get(f"serial_{s}_kind") if f.get("serial") else "header"
        w = 1 if kind == "continued" else 2
        why = {"years": "year column", "from_1": "serial column", "continued": "number sequence not starting at 1",
               "header": "serial column (header م/No.)"}[kind]
        vote("ltr" if s == "left" else "rtl", w, f"{why} on the {s}")
    key = None
    if s not in ("left", "right") and f.get("key_left") != f.get("key_right"):
        key = "left" if f.get("key_left") else "right"
        vote("ltr" if key == "left" else "rtl", 2, f"index column (numbers or codes going up) on the {key}")
    dist = f.get("stub_distinct") or [0.0, 0.0]
    for side, d, i, other in (("left", "ltr", 0, "right"), ("right", "rtl", 1, "left")):
        if f.get(f"stub_{side}"):
            if s == other:
                vote(d, 0, f"label column on the {side} (serial column decides)")
            elif dist[i] < 0.3:
                vote(d, 1, f"label column on the {side}, values repeat")
            else:
                vote(d, 2, f"label column on the {side}")
    if f.get("stub_both"):
        ev.append("label columns on both sides (mirror layout)")
    if f.get("years") == "asc_lr":
        vote("ltr", W_YEARS, "header years ascend left to right")
    if f.get("years") == "desc_lr":
        vote("rtl", W_YEARS, "header years ascend right to left")
    if f.get("total_col") in ("left", "right"):
        vote("ltr" if f["total_col"] == "right" else "rtl", W_TOTAL, f"total column at the far {f['total_col']}")
    ev.append(f"script: {script}")
    if score["ltr"] >= 2 and score["rtl"] == 0:
        return "ltr", ev, score
    if score["rtl"] >= 2 and score["ltr"] == 0:
        return "rtl", ev, score
    return "unsure", ev, score


def suspicious(cells_bb: list, words: list[dict]) -> bool:
    """A ruled grid whose body lacks vertical rules: most cells with words span several columns."""
    g = grid_from_cells(cells_bb, rtl=False)
    full = [c for c in g["cells"] if any(inside(w, c["box"]) for w in words)]
    if g["n_cols"] < 2 or not full:
        return True
    return sum(c["cs"] > 1 for c in full) > 0.3 * len(full)


def grid_of(region, words: list[dict]) -> tuple[str, list] | None:
    found_any = None
    for name, v, h in (("lines", "lines", "lines"), ("text_cols", "text", "lines"), ("text", "text", "text")):
        ts = {"vertical_strategy": v, "horizontal_strategy": h}
        if v == "text":
            ts.update({"min_words_vertical": 2})
        if h == "text":
            ts.update({"min_words_horizontal": 1})
        try:
            found = region.find_tables(table_settings=ts)
        except Exception:
            found = []
        if not found:
            continue
        t = max(found, key=lambda t: (t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1]))
        if len(t.cells) < 4:
            continue
        cells = [tuple(c) for c in t.cells]
        if name == "text" or not suspicious(cells, words):
            return name, cells
        found_any = found_any or (name, cells)
    return found_any


def inside(w: dict, b) -> bool:
    cx, cy = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def grid_features(g: dict, strategy: str, words: list[dict], box_area: float) -> dict:
    cells = g["cells"]
    for c in cells:
        ks = Counter(tok_kind(w["text"]) for w in words if inside(w, c["box"]))
        ys = [w for w in words if inside(w, c["box"]) and tok_kind(w["text"]) == "num"]
        c["kind"] = "text" if ks["text"] else "num" if ks["num"] else "empty"
        c["year"] = bool(ys) and all(year_of(w["text"]) for w in ys) and not ks["text"]
    n_rows, n_cols = g["n_rows"], g["n_cols"]
    rows: dict[int, list] = defaultdict(list)
    for c in cells:
        rows[c["r"]].append(c)
    data_rows = [r for r in range(n_rows) if any(c["kind"] == "num" and not c["year"] for c in rows[r])]
    lead = data_rows[0] if data_rows else None
    span0 = max((c["rs"] for c in rows[0]), default=1)
    header = max(lead or 0, span0 if span0 > 1 else 0)
    if lead is None and span0 <= 1:
        header = None
    if header is not None:
        header = min(header, max(0, n_rows - 1))
    spans = [c for c in cells if (c["rs"] > 1 or c["cs"] > 1) and c["kind"] != "empty"]
    hdr_cs = any(c["cs"] > 1 and c["kind"] != "empty" and c["r"] < (header or 1) for c in cells)
    bb = [min(c["box"][0] for c in cells), min(c["box"][1] for c in cells),
          max(c["box"][2] for c in cells), max(c["box"][3] for c in cells)]
    return {"strategy": strategy, "n_rows": n_rows, "n_cols": n_cols, "n_cells": len(cells),
            "n_span_cells": len(spans), "header_rows": header, "header_colspan": hdr_cs,
            "cover": round((bb[2] - bb[0]) * (bb[3] - bb[1]) / max(1e-6, box_area), 2)}


def grid_stub(g: dict, header_rows: int | None, words: list[dict], serial: str | None) -> dict | None:
    """Label-column shares from a ruled grid: per body row, the outermost non-empty cell on each side
    (a rowspan cell counts in every row it covers), skipping a number cell when the serial column is there."""
    n_rows, n_cols = g["n_rows"], g["n_cols"]
    at: dict[tuple[int, int], dict] = {}
    for c in g["cells"]:
        c["words"] = " ".join(w["text"] for w in words if inside(w, c["box"]))
        for r in range(c["r"], c["r"] + c["rs"]):
            for k in range(c["c"], c["c"] + c["cs"]):
                at[(r, k)] = c
    out: dict = {}
    for side in ("left", "right"):
        es, q, hits, seen = [], 0, 0, set()
        for r in range(header_rows or 0, n_rows):
            row = []
            for k in (range(n_cols) if side == "left" else range(n_cols - 1, -1, -1)):
                c = at.get((r, k))
                if c is not None and c["kind"] != "empty" and (not row or row[-1] is not c):
                    row.append(c)
            if len(row) < 2:
                continue
            e = row[1] if serial in (side, "both") and row[0]["kind"] == "num" and len(row) >= 3 else row[0]
            if not any(c["kind"] == "num" and not c.get("year") for c in row if c is not e and c is not row[0]):
                continue
            q += 1
            if e["kind"] == "text":
                hits += 1
                i = row.index(e)
                block = []
                while i < len(row) and row[i]["kind"] == "text":
                    block.append(row[i])
                    i += 1
                key = tuple(id(c) for c in block)
                if key not in seen:
                    seen.add(key)
                    es.append(" | ".join(c["words"] for c in block))
        out[side] = (q, hits / q if q else 0.0, len(set(es)) / len(es) if es else 0.0)
    return out


def fills_in(region, box_pt, bg: tuple | None) -> tuple[list, list]:
    area = (box_pt[2] - box_pt[0]) * (box_pt[3] - box_pt[1])
    out, detail = [], []
    for o in list(region.rects) + list(region.curves):
        if not o.get("fill"):
            continue
        c = rgb(o.get("non_stroking_color"))
        if c is None or min(c) >= 0.95:
            continue
        if bg and max(abs(a - b) for a, b in zip(c, bg)) < 0.03:
            continue
        x0, y0, x1, y1 = o["x0"], o["top"], o["x1"], o["bottom"]
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        if (x1 - x0) * (y1 - y0) > 0.85 * area:
            detail.append("panel")
            continue
        out.append((x0, y0, x1, y1, tuple(round(v, 2) for v in c)))
    return out, sorted(set(detail))


def style_of(fills: list, g: dict | None, header_rows: int | None, box_pt) -> tuple[list, list]:
    if not fills:
        return ["none"], []
    if not g:
        h = box_pt[3] - box_pt[1]
        top = all((f[1] + f[3]) / 2 < box_pt[1] + 0.25 * h for f in fills)
        return (["header_fill"] if top else ["other"]), ["no_grid"]
    n_rows, n_cols = g["n_rows"], g["n_cols"]
    slot: dict[tuple[int, int], tuple | None] = {}
    cell_at: dict[tuple[int, int], int] = {}
    for i, c in enumerate(g["cells"]):
        x0, y0, x1, y1 = c["box"]
        a = max(1e-6, (x1 - x0) * (y1 - y0))
        cov: Counter = Counter()
        for f in fills:
            ix = max(0, min(x1, f[2]) - max(x0, f[0]))
            iy = max(0, min(y1, f[3]) - max(y0, f[1]))
            cov[f[4]] += ix * iy / a
        col = next((k for k, v in cov.most_common(1) if v >= 0.6), None)
        for r in range(c["r"], c["r"] + c["rs"]):
            for k in range(c["c"], c["c"] + c["cs"]):
                slot[(r, k)] = col
                cell_at[(r, k)] = i
    H = header_rows if header_rows else (1 if n_rows > 1 else 0)
    hts, wds = {}, {}
    for c in g["cells"]:
        if c["rs"] == 1:
            hts[c["r"]] = c["box"][3] - c["box"][1]
        if c["cs"] == 1:
            wds[c["c"]] = c["box"][2] - c["box"][0]
    med = sorted(hts.values())[len(hts) // 2] if hts else 0
    body = [r for r in range(H, n_rows) if hts.get(r, med) >= max(4.0, 0.4 * med)]
    cols = [k for k in range(n_cols) if wds.get(k, 99) >= 4.0]
    cls, det = set(), []
    if any(slot.get((r, k)) for r in range(H) for k in cols):
        cls.add("header_fill")
    fcols = [k for k in cols if len(body) >= 2 and sum(bool(slot.get((r, k))) for r in body) >= max(2, 0.6 * len(body))]
    if fcols and len(fcols) <= max(1, len(cols) // 2):
        cls.add("column_fill")
    else:
        fcols = []
    rcols = [k for k in cols if k not in fcols]

    def row_state(r):
        got = [slot.get((r, k)) for k in rcols if slot.get((r, k))]
        return Counter(got).most_common(1)[0][0] if rcols and len(got) >= 0.5 * len(rcols) else None

    state = {r: row_state(r) for r in body}
    full = [r for r in body if state[r]]
    if len(body) >= 3 and len(full) >= 0.9 * len(body) and len({state[r] for r in full}) == 1:
        det.append("body_tint")
        cls.add("other")
    elif len(body) >= 4 and len(full) >= 2 and \
            sum(state[a] != state[b] for a, b in zip(body, body[1:])) >= 0.6 * (len(body) - 1):
        cls.add("zebra")
    elif full:
        det.append("row_fill" if len(full) <= 2 else "many_rows")
        cls.add("other")
    rest = [r for r in body if not state[r]]
    hl = {cell_at[(r, k)] for r in rest for k in rcols if slot.get((r, k)) and (r, k) in cell_at}
    if hl:
        if len(hl) <= max(3, 0.15 * len(rest) * len(rcols)):
            cls.add("cell_highlight")
        else:
            cls.add("other")
            det.append("many_cells")
    if not cls:
        cls.add("other")
        det.append("fills outside the grid")
    return sorted(cls), det


def orientation(chars: list[dict]) -> str | None:
    ang = Counter(round(math.degrees(math.atan2(c["matrix"][1], c["matrix"][0])) / 90) * 90 % 360
                  for c in chars if c["text"].strip())
    if sum(ang.values()) < 10:
        return None
    return {0: "0", 270: "90", 90: "270", 180: "180"}[ang.most_common(1)[0][0]]


def table_features(pg, box_lay, lw: int, lh: int, bg) -> dict:
    sx, sy = float(pg.width) / lw, float(pg.height) / lh
    bb = (max(0, box_lay[0] * sx), max(0, box_lay[1] * sy), min(pg.width, box_lay[2] * sx),
          min(pg.height, box_lay[3] * sy))
    region = pg.crop(bb)
    chars = [c for c in region.chars if c["text"].strip()]
    txt = fold("".join(c["text"] for c in chars if not c["text"].startswith("(cid:")))
    cid = sum(c["text"].startswith("(cid:") for c in chars)
    ar, lat = len(AR_LETTER.findall(txt)), len(LAT_LETTER.findall(txt))
    readable = ar + lat + len(re.findall(r"[0-9٠-٩۰-۹]", txt))
    f: dict = {"n_chars": len(chars), "scan": len(chars) < 5, "orient": orientation(chars),
               "text_broken": bool(chars) and (cid / len(chars) > 0.3 or (len(chars) >= 20 and readable < 0.5 * len(txt)))}
    f.update({"ar_letters": ar, "lat_letters": lat, "ar_digits": len(AR_DIG.findall(txt)),
              "lat_digits": len(LAT_DIG.findall(txt)),
              "bilingual": ar >= 15 and lat >= 15 and min(ar, lat) >= 0.15 * (ar + lat),
              "has_ar_thousands": "٬" in txt, "has_ar_decimal": "٫" in txt,
              "has_percent": "%" in txt or "٪" in txt, "has_brackets": bool(re.search(r"[()\[\]]", txt))})
    xt = len(XT_CHAR.findall(txt))
    f["arabic_xt"] = xt >= 5 and xt >= 0.05 * (lat + xt)
    if f["arabic_xt"]:
        f["bilingual"] = None
    letters = ar + lat
    script = "none" if not letters else f"arabic {round(100 * ar / letters)}%, latin {round(100 * lat / letters)}%" + \
        (" (Arabic stored in a Latin-1 font encoding, so latin is overstated)" if f["arabic_xt"] else "")
    if f["scan"]:
        f.update({"grid": None, "style": None, "dir_guess": "unsure", "dir_evidence": ["no text layer"],
                  "totals_row": None})
        return f
    fills, panel = fills_in(region, bb, bg)
    try:
        if f["orient"] == "0":
            from pdfplumber.utils import extract_words
            words = extract_words([{**c, "upright": True} for c in region.chars], keep_blank_chars=False,
                                  use_text_flow=False)
        else:
            words = region.extract_words(keep_blank_chars=False, use_text_flow=False)
    except Exception:
        words = []
    found = grid_of(region, words)
    g = gf = None
    if found:
        g = grid_from_cells(found[1], rtl=False)
        gf = grid_features(g, found[0], words, (bb[2] - bb[0]) * (bb[3] - bb[1]))
    f["grid"] = gf
    lf = line_features(words) if f["orient"] in ("0", None) else {}
    lf["stub_from"] = "lines" if lf else None
    if lf and gf and gf["strategy"] in ("lines", "text_cols"):
        gs = grid_stub(g, gf["header_rows"], words, lf.get("serial"))
        if min(gs["left"][0], gs["right"][0]) >= 3:
            share = [gs["left"][1], gs["right"][1]]
            distinct = [gs["left"][2], gs["right"][2]]
            left, right = share[0] >= 0.6, share[1] >= 0.6
            if left and right:
                if distinct[0] < 0.3 and distinct[1] >= 2 * distinct[0]:
                    left = False
                elif distinct[1] < 0.3 and distinct[0] >= 2 * distinct[1]:
                    right = False
            lf.update({"stub_from": "grid", "stub_share": [round(x, 2) for x in share],
                       "stub_distinct": [round(x, 2) for x in distinct], "stub_left": left and not right,
                       "stub_right": right and not left, "stub_both": left and right})
    f.update({k: v for k, v in lf.items() if k not in ("totals_lines",)})
    hdr_rows = gf["header_rows"] if gf else None
    f["header_rows"] = hdr_rows
    f["has_spans"] = bool((gf and gf["n_span_cells"]) or lf.get("header_span_phrases"))
    ruled = bool(gf and gf["strategy"] in ("lines", "text_cols"))
    f["multi_header"] = bool((ruled and ((hdr_rows or 0) >= 2 or gf["header_colspan"]))
                             or lf.get("header_span_phrases"))
    f["row_header"] = bool(lf.get("stub_left") or lf.get("stub_right") or lf.get("stub_both"))
    if f["orient"] not in ("0", None):
        f.update({"dir_guess": "unsure", "dir_evidence": [f"glyphs turned {f['orient']} degrees"]})
    elif not lf.get("n_lines"):
        f.update({"dir_guess": "unsure", "dir_evidence": ["no text lines"]})
    else:
        d, ev, sc = decide_dir(lf, script)
        f.update({"dir_guess": d, "dir_evidence": ev, "dir_score": sc})
    if f["text_broken"] or not lf.get("n_body_lines") or (f["arabic_xt"] and not lf["totals_lines"]):
        f["totals_row"] = None
    else:
        f["totals_row"] = bool(lf["totals_lines"])
        f["totals_at"] = lf["totals_lines"][:5]
    rows = gf["n_rows"] if gf else 0
    f["long"] = max(rows, lf.get("n_body_lines", 0)) >= 30
    style, det = style_of(fills, g, hdr_rows, bb)
    f["style"], f["style_detail"] = style, sorted(set(det + panel))
    f["fill_colours"] = sorted({hexcol(x[4]) for x in fills})[:8]
    return f


def page_bg(pg) -> tuple | None:
    pa = float(pg.width) * float(pg.height)
    for o in pg.rects:
        if o.get("fill") and (o["x1"] - o["x0"]) * (o["bottom"] - o["top"]) >= 0.8 * pa:
            c = rgb(o.get("non_stroking_color"))
            if c:
                return c
    return None


def _alarm(*_):
    raise TimeoutError(f"page took more than {PAGE_TIMEOUT} s")


def do_page(task: dict) -> list[dict]:
    t0 = time.time()
    base = {k: task[k] for k in ("source", "pdf", "page", "page_id", "in_batch1", "in_batch2", "group",
                                 "sample", "weight", "rotation")}
    base["layout_wh"] = [task["w"], task["h"]]
    rows = [{"tid": f"{task['pid']}_t{k}", **base, "k": k, "box": b, "chart_overlap": task["chart_overlap"][k]}
            for k, b in enumerate(task["boxes"])]
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(PAGE_TIMEOUT)
    try:
        with open_page(str(DATA / task["pdf"]), task["page"]) as pg:
            if (task["w"] > task["h"]) != (pg.width > pg.height) and abs(task["w"] - task["h"]) > 5:
                raise ValueError(f"layout size {task['w']}x{task['h']} does not match the PDF page "
                                 f"{pg.width:.0f}x{pg.height:.0f}")
            bg = page_bg(pg)
            for r in rows:
                t1 = time.time()
                try:
                    r.update(table_features(pg, r["box"], task["w"], task["h"], bg))
                except TimeoutError:
                    raise
                except Exception as e:
                    r["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                r["seconds"] = round(time.time() - t1, 2)
    except Exception as e:
        for r in rows:
            if "seconds" not in r:
                r["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    finally:
        signal.alarm(0)
    for r in rows:
        r["page_seconds"] = round(time.time() - t0, 2)
    return rows


def crop_order(boxes: list) -> list:
    return sorted(boxes, key=lambda b: (round(b[1] / 40), -b[2]))


def pool_pages(source: str) -> list[dict]:
    out = []
    for line in open(SOURCES[source] / "layout.jsonl"):
        r = json.loads(line)
        t = dedupe_boxes([b[2:6] for b in r["boxes"] if b[0] == "table" and b[1] >= 0.5])
        if t:
            charts = [b[2:6] for b in r["boxes"] if b[0] in ("chart", "image")]
            t = crop_order(t)
            out.append({"source": source, "pdf": r["pdf"], "page": r["page"], "w": r["w"], "h": r["h"],
                        "rotation": r.get("rotation", 0), "text_chars": r.get("text_chars", 0),
                        "boxes": [[round(v, 1) for v in b] for b in t],
                        "chart_overlap": [round(max((overlap(b, c) for c in charts), default=0.0), 2) for b in t]})
    out.sort(key=lambda p: (p["pdf"], p["page"]))
    return out


def rendered_ids(source: str) -> set:
    return {r["id"] for r in read_jsonl(SOURCES[source] / "pages.jsonl")}


def batch_ids(batch: str) -> set:
    return {r["id"] for r in read_jsonl(DATA / "tables" / batch / "pages.jsonl")}


def page_id(source: str, pdf: str, page: int) -> str:
    return f"{source}__{Path(pdf).stem}_p{page:04d}"


def plan(stage: int) -> list[dict]:
    b1, b2 = batch_ids("batch1"), batch_ids("batch2")
    tasks = []
    for source in ("gastat", "ummalqura"):
        pages = pool_pages(source)
        rend = rendered_ids(source)
        for p in pages:
            p["pid"] = page_id(source, p["pdf"], p["page"])
            p["page_id"] = p["pid"] if p["pid"] in rend else None
            p["in_batch1"], p["in_batch2"] = p["pid"] in b1, p["pid"] in b2
            p["group"] = Path(p["pdf"]).stem
        strata: dict[str, list] = defaultdict(list)
        if source == "gastat":
            for p in pages:
                strata["gastat_rendered" if p["page_id"] else "gastat_unrendered"].append(p)
        else:
            for p in pages:
                strata["batch_pages" if p["in_batch1"] or p["in_batch2"] else "ummalqura"].append(p)
        chosen = set()
        for name, ps in strata.items():
            take = ps if name in ("gastat_rendered", "batch_pages") else \
                random.Random(SEED).sample(ps, min(STAGE1_N, len(ps)))
            w = len(ps) / max(1, len(take))
            for p in take:
                chosen.add(p["pid"])
                if stage == 1:
                    tasks.append({**p, "sample": name, "weight": round(w, 4)})
        if stage == 2:
            tasks += [{**p, "sample": "rest", "weight": 1.0} for p in pages if p["pid"] not in chosen]
    return tasks


def run(stage: int, workers: int, limit: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = plan(stage)
    done: dict[str, set] = {}
    for s in ("gastat", "ummalqura"):
        done[s] = {r["tid"] for r in read_jsonl(OUT / f"{s}.jsonl")}
    todo = [t for t in tasks if any(f"{t['pid']}_t{k}" not in done[t["source"]] for k in range(len(t["boxes"])))]
    if limit:
        todo = todo[:limit]
    print(f"stage {stage}: {len(tasks)} pages planned, {len(todo)} to do with {workers} workers", flush=True)
    t0 = time.time()
    files = {s: open(OUT / f"{s}.jsonl", "a", encoding="utf-8") for s in ("gastat", "ummalqura")}
    n = 0
    with Pool(workers, maxtasksperchild=200) as pool:
        for rows in pool.imap_unordered(do_page, todo, chunksize=2):
            for r in rows:
                if r["tid"] not in done[r["source"]]:
                    files[r["source"]].write(json.dumps(r, ensure_ascii=False) + "\n")
                    done[r["source"]].add(r["tid"])
            n += 1
            if n % 200 == 0:
                for f in files.values():
                    f.flush()
                el = time.time() - t0
                print(f"{n}/{len(todo)} pages, {el / 60:.1f} min, eta {el / n * (len(todo) - n) / 60:.1f} min",
                      flush=True)
    for f in files.values():
        f.close()
    print(f"done: {n} pages in {(time.time() - t0) / 60:.1f} min", flush=True)
    write_summary()


def styled_new(r: dict) -> bool:
    return bool(r.get("style") and ({"column_fill", "cell_highlight"} & set(r["style"])))


def spans_or_multi(r: dict) -> bool:
    return bool(r.get("has_spans") or r.get("multi_header"))


def table(head: list[str], rows: list) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
           ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def count_block(rows: list[dict], weighted: bool) -> list[tuple[str, float]]:
    w = (lambda r: r.get("weight", 1.0)) if weighted else (lambda r: 1.0)

    def c(pred) -> float:
        return sum(w(r) for r in rows if pred(r))

    out = [("tables", c(lambda r: True)), ("errors", c(lambda r: r.get("error"))),
           ("scans", c(lambda r: r.get("scan"))), ("text broken (cid glyphs)", c(lambda r: r.get("text_broken"))),
           ("sideways glyphs", c(lambda r: r.get("orient") not in ("0", None))),
           ("grid found", c(lambda r: r.get("grid"))),
           ("grid from ruling lines", c(lambda r: r.get("grid") and r["grid"]["strategy"] == "lines")),
           ("grid from ruled rows and text columns", c(lambda r: r.get("grid") and r["grid"]["strategy"] == "text_cols")),
           ("grid from text positions", c(lambda r: r.get("grid") and r["grid"]["strategy"] == "text"))]
    for d in ("ltr", "rtl", "unsure"):
        out.append((f"dir_guess {d}", c(lambda r, d=d: r.get("dir_guess") == d)))
    out += [("stub_left", c(lambda r: r.get("stub_left"))), ("stub_right", c(lambda r: r.get("stub_right"))),
            ("stub_both", c(lambda r: r.get("stub_both"))), ("row_header (any stub)", c(lambda r: r.get("row_header"))),
            ("serial column left", c(lambda r: (r.get("serial") or r.get("serial_head")) == "left")),
            ("serial column right", c(lambda r: (r.get("serial") or r.get("serial_head")) == "right")),
            ("has_spans", c(lambda r: r.get("has_spans"))), ("multi_header", c(lambda r: r.get("multi_header"))),
            ("spans or multi_header", c(spans_or_multi)),
            ("totals_row true", c(lambda r: r.get("totals_row") is True)),
            ("totals_row false", c(lambda r: r.get("totals_row") is False)),
            ("totals_row unknown", c(lambda r: r.get("totals_row") is None and not r.get("error")))]
    for s in ("none", "header_fill", "zebra", "column_fill", "cell_highlight", "other"):
        out.append((f"style {s}", c(lambda r, s=s: s in (r.get("style") or []))))
    out += [("styled, kinds R3 lacks (column_fill or cell_highlight)", c(styled_new)),
            ("bilingual", c(lambda r: r.get("bilingual"))), ("long (30+ rows)", c(lambda r: r.get("long"))),
            ("Arabic-Indic digits", c(lambda r: (r.get("ar_digits") or 0) >= 5)),
            ("٬ or ٫", c(lambda r: r.get("has_ar_thousands") or r.get("has_ar_decimal"))),
            ("% sign", c(lambda r: r.get("has_percent"))), ("brackets", c(lambda r: r.get("has_brackets"))),
            ("layout also marks it a chart or image (over 50%)", c(lambda r: (r.get("chart_overlap") or 0) > 0.5))]
    return out


def fmt(v: float) -> str:
    return f"{round(v):,}"


def write_summary() -> str:
    lines = ["# R3 inventory summary", "",
             "Built from DATA_ROOT/tables/r3/inventory/<source>.jsonl by `python -m ocrsaai.tables.r3_inventory "
             "summary`. All values are PDF-only guesses; dir_guess is a proposal a person confirms. "
             "Projected = each row counted with its stratum weight (pages in the stratum / pages sampled).", ""]
    for src in ("gastat", "ummalqura"):
        rows = read_jsonl(OUT / f"{src}.jsonl")
        if not rows:
            continue
        full = any(r["sample"] == "rest" for r in rows)
        strata = Counter(r["sample"] for r in rows)
        pages = len({(r["pdf"], r["page"]) for r in rows})
        lines += [f"## {src}", "", f"{len(rows):,} tables on {pages:,} pages, {len({r['group'] for r in rows}):,} "
                  f"PDFs. Strata: " + ", ".join(f"{k} {v:,}" for k, v in strata.items()) +
                  (". The whole pool is in the file, so counted = full pool." if full else "."), ""]
        raw = count_block(rows, False)
        proj = count_block(rows, True) if not full else raw
        lines += table(["", "counted", "projected full pool"],
                       [(k, fmt(v), fmt(p)) for (k, v), (_, p) in zip(raw, proj)]) + [""]
        lines += ["Distinct PDFs (groups) per dir_guess:", ""]
        lines += table(["dir_guess", "tables", "PDFs", "PDFs with 3+ such tables"],
                       [(d, sum(r.get("dir_guess") == d for r in rows),
                         len({r["group"] for r in rows if r.get("dir_guess") == d}),
                         sum(v >= 3 for v in Counter(r["group"] for r in rows if r.get("dir_guess") == d).values()))
                        for d in ("ltr", "rtl", "unsure")]) + [""]
        lines += ["Cross table (counted): dir_guess x spans or multi_header x styled (column_fill or "
                  "cell_highlight) x any style other than none:", ""]
        cross = []
        for d in ("ltr", "rtl", "unsure"):
            sub = [r for r in rows if r.get("dir_guess") == d and not r.get("error")]
            cross.append((d, len(sub), sum(spans_or_multi(r) for r in sub), sum(styled_new(r) for r in sub),
                          sum(spans_or_multi(r) and styled_new(r) for r in sub),
                          sum(bool(r.get("style")) and r["style"] != ["none"] for r in sub),
                          sum(bool(r.get("row_header")) for r in sub), sum(r.get("totals_row") is True for r in sub),
                          sum(bool(r.get("bilingual")) for r in sub)))
        lines += table(["dir_guess", "tables", "spans/multi", "styled new", "spans/multi and styled new",
                        "any fill", "row_header", "totals_row", "bilingual"], cross) + [""]
        ev = Counter(e.split(" -> ")[0].split(" (")[0] + (" -> " + e.split(" -> ")[1] if " -> " in e else "")
                     for r in rows for e in (r.get("dir_evidence") or []) if not e.startswith("script"))
        lines += ["Direction signals that fired (counted):", ""] + \
                 table(["signal", "tables"], ev.most_common(20)) + [""]
        lines += ["What decided each ltr / rtl guess (counted; the signals that voted, eye-check precision differs a "
                  "lot between them, see the report):", ""]
        dec = Counter()
        for r in rows:
            if r.get("dir_guess") in ("ltr", "rtl"):
                sig = sorted({e.split(" -> ")[0].split(" on the ")[0].split(",")[0] for e in r.get("dir_evidence") or []
                              if " -> " in e and "(no vote)" not in e and "serial column decides" not in e})
                dec[(r["dir_guess"], " + ".join(sig))] += 1
        lines += table(["dir_guess", "signals", "tables"], [(d, k, v) for (d, k), v in sorted(dec.items(),
                                                                                         key=lambda x: (x[0][0], -x[1]))])
        lines += [""]
        how = Counter(h for r in rows for h in (r.get("totals_how") or []))
        lines += ["Totals row: which form of the word matched: " + ", ".join(f"{k} {v}" for k, v in how.items()),
                  ""]
        secs = [r.get("page_seconds", 0) for r in rows]
        lines += [f"Seconds per page (one worker): mean "
                  f"{sum(secs) / max(1, len(secs)):.2f} over tables, max {max(secs or [0]):.1f}.", ""]
    md = "\n".join(lines) + "\n"
    (OUT / "summary.md").write_text(md)
    return md


def all_rows() -> list[dict]:
    return read_jsonl(OUT / "gastat.jsonl") + read_jsonl(OUT / "ummalqura.jsonl")


def crop_image(r: dict, margin: float = 0.03):
    import cv2
    import numpy as np
    img = None
    if r.get("page_id"):
        img = cv2.imread(str(SOURCES[r["source"]] / "images" / f"{r['page_id']}.png"))
    if img is None:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(str(DATA / r["pdf"]))
        try:
            pg = pdf[r["page"] - 1]
            bm = pg.render(scale=150 / 72, rotation=0, may_draw_forms=True)
            img = cv2.cvtColor(np.asarray(bm.to_pil().convert("RGB")), cv2.COLOR_RGB2BGR)
            pw, ph = pg.get_size()
            if (img.shape[1] > img.shape[0]) != (r["layout_wh"][0] > r["layout_wh"][1]):
                img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        finally:
            pdf.close()
    H, W = img.shape[:2]
    lw, lh = r["layout_wh"]
    b = r["box"]
    sx, sy = W / lw, H / lh
    mx, my = margin * W, margin * H
    x0, y0 = int(max(0, b[0] * sx - mx)), int(max(0, b[1] * sy - my))
    x1, y1 = int(min(W, b[2] * sx + mx)), int(min(H, b[3] * sy + my))
    return img[y0:y1, x0:x1]


def contact_sheet(items: list[tuple[str, str, object]], path: Path, tile: tuple[int, int] = (560, 420)) -> None:
    import cv2
    import numpy as np
    tw, th = tile
    sheet = np.full((th * 5, tw * 4, 3), 255, np.uint8)
    for i, (tid, label, im) in enumerate(items[:20]):
        r, c = divmod(i, 4)
        s = min((tw - 8) / im.shape[1], (th - 40) / im.shape[0])
        im2 = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        y, x = r * th + 36, c * tw + 4
        sheet[y:y + im2.shape[0], x:x + im2.shape[1]] = im2
        cv2.putText(sheet, tid[-38:], (x, r * th + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        cv2.putText(sheet, label[:60], (x, r * th + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
        cv2.rectangle(sheet, (c * tw, r * th), (c * tw + tw - 1, r * th + th - 1), (180, 180, 180), 1)
    cv2.imwrite(str(path), sheet)


def eyecheck(n_dir: int, n_style: int, seed: int, only: str = "") -> None:
    import cv2
    rows = sorted((r for r in all_rows() if not r.get("error") and not r.get("scan")), key=lambda r: r["tid"])
    classes = {
        "dir_ltr": [r for r in rows if r.get("dir_guess") == "ltr" and not r.get("stub_both")],
        "dir_rtl": [r for r in rows if r.get("dir_guess") == "rtl" and not r.get("stub_both")],
        "dir_stub_both": [r for r in rows if r.get("stub_both")],
        "dir_unsure": [r for r in rows if r.get("dir_guess") == "unsure" and not r.get("stub_both")],
    }
    for s in ("header_fill", "zebra", "column_fill", "cell_highlight", "other", "none"):
        classes[f"style_{s}"] = [r for r in rows if s in (r.get("style") or [])]
    rng = random.Random(seed)
    base = OUT / "eyecheck"
    for name, pool in classes.items():
        if only and not name.startswith(only):
            continue
        n = n_dir if name.startswith("dir_") else n_style
        pick = rng.sample(pool, min(n, len(pool)))
        d = base / name
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.png"):
            old.unlink()
        items, meta = [], []
        for r in pick:
            try:
                im = crop_image(r)
            except Exception as e:
                print(f"{r['tid']}: {e}")
                continue
            cv2.imwrite(str(d / f"{r['tid']}.png"), im)
            label = f"{r.get('dir_guess')} | {','.join(r.get('style') or [])}"
            items.append((r["tid"], label, im))
            meta.append({k: r.get(k) for k in ("tid", "dir_guess", "dir_evidence", "stub_share", "style",
                                               "style_detail", "fill_colours", "totals_row", "grid")})
        contact_sheet(items, base / f"{name}_sheet.png")
        (d / "picked.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in meta))
        print(f"{name}: {len(items)} of {len(pool)}")


def batch1_check() -> None:
    db = sqlite3.connect(f"file:{DATA / 'tables' / 'batch1' / 'tables.db'}?mode=ro", uri=True)
    lab = {}
    for tid, final in db.execute("SELECT id, final FROM tables WHERE final IS NOT NULL"):
        f = json.loads(final)
        lab[tid] = (f.get("dir"), f.get("by"))
    inv = {r["tid"]: r for r in all_rows()}
    for who, keep in (("T (person-checked)", lambda by: by == "T"), ("all other final labels", lambda by: by != "T")):
        pairs = [(lab[t][0], inv[t].get("dir_guess")) for t in lab if t in inv and keep(lab[t][1])]
        c = Counter(pairs)
        print(f"{who}: {len(pairs)} tables in both; label dir x dir_guess: {dict(c)}")
        missing = [t for t in lab if t not in inv and keep(lab[t][1])]
        print(f"  not in the inventory: {len(missing)} {missing[:5]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary", "eyecheck", "batch1"])
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-dir", type=int, default=20)
    ap.add_argument("--n-style", type=int, default=15)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--only", default="", help="eyecheck: only the classes whose name starts with this")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.stage, min(12, a.workers), a.limit)
    elif a.cmd == "summary":
        print(write_summary())
    elif a.cmd == "eyecheck":
        eyecheck(a.n_dir, a.n_style, a.seed, a.only)
    else:
        batch1_check()


if __name__ == "__main__":
    main()
