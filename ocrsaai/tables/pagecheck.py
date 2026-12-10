"""Page check: tests Gemini's grid of a table against the page itself, with no model (CPU, about 0.3 s a table).

  python -m ocrsaai.tables.pagecheck <batch> [--redo]

Built from the T20 prototype (docs/reviews/T20-structure-check.md, section 3). The grid is the hypothesis. It is
Gemini's grid brought to the table's direction exactly as the structure vote does it (structure.directed). It is
laid on the crop and then tested against evidence that the placement did not use to decide the grid. Evidence comes
from the PDF only: the words of the text layer and the vector rules and rectangle edges (cellboxes.page_evidence).
Scans, crops turned upright and pages without a text layer get "no_evidence". A text layer of glyph codes
(pdfnumbers.GLYPHS) still gives word positions; its row check does not run, so such a table is never "verified". The same check with OpenCV lines from
the image was tried in T20 and was not usable (it contradicted 70 of 155 tables the vote does not flag).

Visible rules: a PDF rule counts only along the parts where it shows in the crop (the pixels on the rule differ from
those 4 px to either side by more than 30 grey levels, or the two sides differ: the edge of a filled area). GASTAT
draws row rules under filled merged cells; counted, they made real merged cells look cut.

Title block: SAMA's older bulletins (December 2020, December 2022) print the table title and the unit line inside
the table frame, above a rule that crosses the whole table, and the layout box takes them in. Gemini's grid rightly
starts at the header, so those words fell into the first header row and the frame rule ran "through" its cells (155
of 178 tables of r3s2 contradicted). without_title drops the words and rules above such a rule before the grid is
placed: the lowest rule over at least 0.8 of the width, in the top 0.3 of the words' height, with at most 0.15 of
the words above it, of which at most 0.3 are words of the grid (a header row above a rule is not a title), below
which every first-row word of the grid that the page has at all is still found. Words are compared by their
letters without order, since the text layer often holds Arabic words back to front and in presentation forms.

Placement: cellboxes.fill places row and column bands (text lines, word clusters, rules); each band edge is the
middle between its two bands, and each inner edge then moves to a long visible rule (at least 0.3 of the table)
within 1.5 text heights, since fill sometimes leaves an edge beside its rule. A grid fill cannot place (a band
collapses) is "unsure", not contradicted: on tables the PDF grid already confirms, fill fails on multi-line cells as
often as on wrong grids.

Empty printed column: a table may print a column that holds no word in any row (GASTAT 890fc9c2687f page 191, batch
1: an empty column between the numbers and the "sex" column). Gemini and T leave it out. There the column dealing of
cellboxes.fill had two equally cheap answers and gave the words of the "sex" column to the name column next to it
(the names are centred over two rows), so the "sex" band fell on the empty strip and the name band took two columns;
T20 saw a rule through that header cell and called the table "contradicted". The page check therefore places with
cellboxes.fill(match_text=True): a word cluster whose words are the cell words of exactly one column is tied to that
column. That table is now "unsure" (a span over a ruled empty part), with no hole.

Contradictions (any one makes the table "contradicted"):
- width: a row of the grid does not add up to the column count (grid.from_cells problems; no page needed);
- rule_in_row / rule_in_col: a long rule runs through the inside of a header-row or spanning cell with words on both
  sides in the same cell, so the band is two rows (columns). Arabic words on one side and Latin on the other (a
  bilingual header printed on two ruled lines and labelled as one cell, as T kept it in batch 1) is only a note;
- span_cut: a rule runs along an inner band edge of a spanning cell for most of the cell's length, across the cell's
  own words, with words of the cell on both sides (a rule that only fences off an empty part is a note);
- end_row: a row of number tokens in the grid's number columns lies above the first or below the last row band (a
  row the grid lacks at an end; pdfnumbers does not see those);
- holes: at least 3 cells (and a tenth of the cells) whose text and words disagree: an empty cell over a word of more
  than one character, or a filled body cell over none (header cells are left out, their text is often rotated and
  not in the word list).
Notes (no contradiction): rules through a plain body cell (not a header, not spanning), words crossing the edge
between two body cells by a third of their width, bilingual_split, span_empty_part, pdf_rows (pdfnumbers finds
missing, extra or mixed number rows). On the tables looked at in T20 these came from a misplaced band edge, not
from a wrong grid. pdf_rows and span_empty_part still keep a table from "verified".

Support of a span: by rules when its inner edge has no rule there but the same edge carries a rule elsewhere in the
table (the rule stops at the span); by text when a word crosses its inner edge, or its words are centred across the
span and not inside one of its bands; a span with neither has no evidence.
Rows are supported when pdfnumbers.check_table paired every number row (no missing, extra or mixed rows) and at
least 0.8 of the number cells match in digits.

Verdict:
- verified: every box placed from PDF evidence (box_how "pdf"), no contradiction, every span supported, no span over
  a ruled empty part, rows supported;
- contradicted: one of the contradictions above (the first reasons kept);
- unsure: everything else, with why;
- no_evidence: no text layer (scan, turned crop or no words in the table box), or no Gemini grid.
Column order (column_order, ported from T20's colorder.py): the order of each row's numbers on the page against the
order of the row's cells, run on the grid the structure step chose (the grid that is delivered); see its doc. It is
not part of the verdict; r3_confirm.py reads it.
Text check (structure.text_check, R3 only, default off; T33): the row support of a table with words and few or no
numbers. When the number check did not run (rows_ok None) and the text layer is not glyph codes, the rows are
supported (rows_by "text") when the text check passes and its mirror test does not say "both ways". On the placed grid
every cell's text is compared with the PDF words whose centre lies in its box, by their letters and digits without
order (bag: NFKC, Arabic-Indic digits as Latin, hamza seats, alef maqsura and ta marbuta folded; the text layer holds
Arabic words back to front and in presentation forms): a filled cell matches when its digits are the same and the
letters agree to at least MATCH (0.8, 2 x shared / total); a header cell may match on its Arabic or its Latin part
alone (bilingual headers whose text layer holds one language); a header cell whose box holds no word is left out
(header text not in the layer); an empty cell matches when its box holds no word of two letters. It passes when at
least 2 cells and 2 body rows are tested and every row matches, and none of these holds: a body row in which every
filled cell holds the same 2 or more printed lines, or a rule across the table runs through it with words above and
below (two rows written as one); a word of two letters beside the grid (a column the grid lacks); a line of words
above or below the grid inside the outer rules of the frame or in two column bands (a row the grid lacks); a word
left out as a title block (without_title cannot tell a title from a header row the grid lacks). Mirror test: the grid
with its columns mirrored is placed again and checked the same way; "proved" when it fails, "both ways" when it passes
too (no proof), "same both ways" when the mirror has the same text in every slot. A cell's words are never used to
place it, apart from fill's match_text tie of a word cluster to the one column whose words it holds (fill deals bands
in order, so this cannot swap two columns). On deliberately wrong grids made from the five R3 batches and batch 1
(columns mirrored, two columns swapped, a row removed at the top, middle or end, two rows swapped, two rows merged, a
span moved) the text check made 0 of them verified that were not verified without it (T33,
docs/reviews/T33-sheets/README.md). Result field "text": {ok, cells, match, rows, rows_ok, distinct_rows, why,
direction, mirror}; r3_confirm.py takes distinct_rows (rows with 2 different texts that match) of a passing,
direction-proved check as tested column order.
Result source "pagecheck": {verdict, dir, contra, soft, why, spans {n, rules, text, none, cut}, holes, numbers,
rows_ok, rows_by, text, snapped, fill, order {rows_ok, rows_reversed, rows_unknown, reversed} or null without a text
layer}. Nothing else is written; tables a person saved are
checked too (the result is only read by r3_confirm.py).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import unicodedata
from collections import Counter

import cv2
import numpy as np

from . import cellboxes, grid, pdfnumbers, structure
from .common import add_cfg_args, batch_dir, load_cfg, local
from .db import DB
from .pdftext import AR_DIGITS


def visible_rules(ev: dict, crop_path: str, min_run: float = 6.0) -> dict:
    """The parts of the PDF rules that show in the crop (see the module doc). A crop that cannot be read leaves the
    evidence as it is."""
    im = cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return ev
    im = im.astype(np.int16)
    H, W = im.shape

    def shows(horizontal: bool, p: float, t: float) -> bool:
        p, t = int(round(p)), int(round(t))
        if horizontal:
            if not (0 <= t < W and 5 <= p < H - 5):
                return False
            line, a, b = im[p - 1:p + 2, t], im[p - 4, t], im[p + 4, t]
        else:
            if not (0 <= t < H and 5 <= p < W - 5):
                return False
            line, a, b = im[t, p - 1:p + 2], im[t, p - 4], im[t, p + 4]
        v = line.min() if abs(int(line.min()) - int(a)) > abs(int(line.max()) - int(a)) else line.max()
        return max(abs(int(v) - int(a)), abs(int(v) - int(b)), abs(int(a) - int(b))) > 30

    out = dict(ev)
    for key, horizontal in (("h_rules", True), ("v_rules", False)):
        keep = []
        for p, a, z in ev[key]:
            run, t = None, a
            while t <= z:
                if shows(horizontal, p, t):
                    run = [t, t] if run is None else [run[0], t]
                elif run is not None and t - run[1] > 6:
                    if run[1] - run[0] >= min_run:
                        keep.append((p, run[0], run[1]))
                    run = None
                t += 2
            if run is not None and run[1] - run[0] >= min_run:
                keep.append((p, run[0], run[1]))
        out[key] = cellboxes.merge_rules(keep)
    return out


def script(ws: list[dict]) -> str:
    t = "".join(w["text"] for w in ws)
    ar = sum(1 for ch in t if "؀" <= ch <= "ۿ" or "ﭐ" <= ch <= "﻿")
    la = sum(1 for ch in t if ch.isascii() and ch.isalpha())
    return "ar" if ar and not la else ("latin" if la and not ar else "mixed")


def bands(g: dict, axis: int, rtl: bool) -> tuple[list, list]:
    """Low and high edge of each row (axis 0) or physical column (axis 1) from the placed boxes of single cells."""
    n = g["n_rows"] if axis == 0 else g["n_cols"]
    lo, hi = [None] * n, [None] * n
    for c in g["cells"]:
        b = c.get("box")
        if not b:
            continue
        if axis == 0 and c["rs"] == 1:
            i, a, z = c["r"], b[1], b[3]
        elif axis == 1 and c["cs"] == 1:
            i, a, z = cellboxes.physical(c, n, rtl), b[0], b[2]
        else:
            continue
        lo[i] = a if lo[i] is None else min(lo[i], a)
        hi[i] = z if hi[i] is None else max(hi[i], z)
    return lo, hi


def rule_cover(rules: list, pos: float, a: float, z: float, tol: float) -> float:
    """Length of the rule segments within tol of position pos, clipped to [a, z]."""
    return sum(max(0.0, min(r1, z) - max(r0, a)) for p, r0, r1 in rules if abs(p - pos) <= tol)


def inside(w: dict, b: list) -> bool:
    cx, cy = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def place(g: dict, ev: dict, crop_wh, table_box, scale: float, th: float, out: dict) -> tuple[list, list] | None:
    """Lays the grid on the crop: cell boxes from the band edges, inner edges snapped to long rules. Returns the row
    and column edges, or None (out says why)."""
    info = cellboxes.fill(g, crop_wh, ev, None, table_box, scale, match_text=True)
    out["fill"] = {k: info.get(k) for k in ("placed", "collapsed", "why") if k in info}
    if info.get("collapsed") or not info.get("placed"):
        out["why"] = "could not place the grid: " + (info.get("why") or f"{info.get('collapsed')} cells collapsed")
        return None
    rtl = g.get("dir") == "rtl"
    rlo, rhi = bands(g, 0, rtl)
    clo, chi = bands(g, 1, rtl)
    if None in rlo or None in clo:
        out["why"] = "a band without a single cell"
        return None
    ER = [rlo[0]] + [(rhi[i] + rlo[i + 1]) / 2 for i in range(len(rlo) - 1)] + [rhi[-1]]
    EC = [clo[0]] + [(chi[i] + clo[i + 1]) / 2 for i in range(len(clo) - 1)] + [chi[-1]]
    width, height = EC[-1] - EC[0], ER[-1] - ER[0]
    tol = max(2.0, 0.35 * th)
    H_, V_ = ev["h_rules"], ev["v_rules"]
    long_h = [p for p in {round(p, 1) for p, _, _ in H_} if rule_cover(H_, p, EC[0], EC[-1], 1.0) >= 0.3 * width]
    long_v = [p for p in {round(p, 1) for p, _, _ in V_} if rule_cover(V_, p, ER[0], ER[-1], 1.0) >= 0.3 * height]
    snapped = 0
    for E, L in ((ER, long_h), (EC, long_v)):
        for i in range(1, len(E) - 1):
            near = [p for p in L if abs(p - E[i]) <= 1.5 * th and E[i - 1] < p < E[i + 1]]
            if near:
                q = min(near, key=lambda p: abs(p - E[i]))
                snapped += int(abs(q - E[i]) > tol)
                E[i] = q
    out["snapped"] = snapped
    for c in g["cells"]:
        a = cellboxes.physical(c, g["n_cols"], rtl)
        c["box"] = [EC[a], ER[c["r"]], EC[min(len(EC) - 1, a + c["cs"])], ER[min(len(ER) - 1, c["r"] + c["rs"])]]
    return ER, EC


def rules_through(g: dict, words_in: dict, H_: list, V_: list, tol: float, out: dict) -> None:
    n_head = grid.header_rows(g)
    for c in g["cells"]:
        b, ws = c["box"], words_in[(c["r"], c["c"])]
        if len(ws) < 2:
            continue
        strong = c["r"] < n_head or c["rs"] > 1 or c["cs"] > 1
        for p, a, z in H_:
            if b[1] + tol < p < b[3] - tol and min(z, b[2]) - max(a, b[0]) >= 0.8 * (b[2] - b[0]):
                up, down = [w for w in ws if w["bottom"] <= p], [w for w in ws if w["top"] >= p]
                if up and down:
                    if {script(up), script(down)} == {"ar", "latin"}:
                        out["soft"].append(f"bilingual_split: r{c['r']} c{c['c']}")
                    elif strong:
                        out["contra"].append(f"rule_in_row: cell r{c['r']} c{c['c']} y={p:.0f}")
                    else:
                        out["soft"].append(f"body_rule_in_row: r{c['r']} c{c['c']}")
                    break
        for p, a, z in V_:
            if b[0] + tol < p < b[2] - tol and min(z, b[3]) - max(a, b[1]) >= 0.8 * (b[3] - b[1]):
                if any(w["x1"] <= p for w in ws) and any(w["x0"] >= p for w in ws):
                    if strong:
                        out["contra"].append(f"rule_in_col: cell r{c['r']} c{c['c']} x={p:.0f}")
                    else:
                        out["soft"].append(f"body_rule_in_col: r{c['r']} c{c['c']}")
                    break


def span_checks(g: dict, words_in: dict, ER: list, EC: list, H_: list, V_: list, tol: float, out: dict) -> None:
    rtl = g.get("dir") == "rtl"
    rhi, chi = ER[1:], EC[1:]
    x_ext, y_ext = (EC[0], EC[-1]), (ER[0], ER[-1])
    for c in g["cells"]:
        if c["rs"] == 1 and c["cs"] == 1:
            continue
        out["spans"]["n"] += 1
        b, ws = c["box"], words_in[(c["r"], c["c"])]
        a0 = cellboxes.physical(c, g["n_cols"], rtl)
        inner_x = [chi[a0 + i] for i in range(c["cs"] - 1)]
        inner_y = [rhi[c["r"] + i] for i in range(c["rs"] - 1)]
        cut = sup_r = sup_t = empty_part = False
        for x in inner_x:
            if rule_cover(V_, x, b[1], b[3], tol) >= 0.6 * (b[3] - b[1]):
                lw, rw = [w for w in ws if w["x1"] <= x + tol], [w for w in ws if w["x0"] >= x - tol]
                if lw and rw and rule_cover(V_, x, min(w["top"] for w in ws), max(w["bottom"] for w in ws), tol) > 0:
                    cut = True
                else:
                    empty_part = True
            elif rule_cover(V_, x, y_ext[0], y_ext[1], 2.5 * tol) >= 0.2 * (y_ext[1] - y_ext[0]):
                sup_r = True
            if any(w["x0"] < x - tol and w["x1"] > x + tol for w in ws):
                sup_t = True
        for y in inner_y:
            if rule_cover(H_, y, b[0], b[2], tol) >= 0.6 * (b[2] - b[0]):
                uw, dw = [w for w in ws if w["bottom"] <= y + tol], [w for w in ws if w["top"] >= y - tol]
                if uw and dw and rule_cover(H_, y, min(w["x0"] for w in ws), max(w["x1"] for w in ws), tol) > 0:
                    cut = True
                else:
                    empty_part = True
            elif rule_cover(H_, y, x_ext[0], x_ext[1], 2.5 * tol) >= 0.2 * (x_ext[1] - x_ext[0]):
                sup_r = True
            if any(w["top"] < y - tol and w["bottom"] > y + tol for w in ws):
                sup_t = True
        if ws and not sup_t:
            for axis, inner in ((0, inner_y), (1, inner_x)):
                if not inner:
                    continue
                lo_, hi_ = (b[1], b[3]) if axis == 0 else (b[0], b[2])
                edges = [lo_] + inner + [hi_]
                tc = statistics.fmean(((w["top"] + w["bottom"]) / 2) if axis == 0 else ((w["x0"] + w["x1"]) / 2)
                                      for w in ws)
                if abs(tc - (lo_ + hi_) / 2) <= 0.2 * (hi_ - lo_) and all(
                        abs(tc - (e0 + e1) / 2) > 0.25 * (e1 - e0) for e0, e1 in zip(edges, edges[1:])):
                    sup_t = True
        if empty_part and not cut:
            out["soft"].append(f"span_empty_part: r{c['r']} c{c['c']}")
        if cut:
            out["spans"]["cut"] += 1
            out["contra"].append(f"span_cut: r{c['r']} c{c['c']} rs{c['rs']} cs{c['cs']}")
        elif sup_r:
            out["spans"]["rules"] += 1
        elif sup_t:
            out["spans"]["text"] += 1
        else:
            out["spans"]["none"] += 1


def straddles(g: dict, words_in: dict, EC: list, tol: float, out: dict) -> None:
    head = grid.header_rows(g)
    n = 0
    for c in g["cells"]:
        if c["rs"] != 1 or c["r"] < head:
            continue
        b = c["box"]
        for w in words_in[(c["r"], c["c"])]:
            ww = w["x1"] - w["x0"]
            for e in (b[0], b[2]):
                if e not in (EC[0], EC[-1]) and w["x0"] < e - max(tol, ww / 3) and w["x1"] > e + max(tol, ww / 3):
                    n += 1
    if n:
        out["soft"].append(f"straddle: {n} words cross a body cell edge")


def end_rows(g: dict, words: list, ER: list, EC: list, tol: float, out: dict) -> None:
    rtl = g.get("dir") == "rtl"
    clo, chi = EC[:-1], EC[1:]
    nums = [w for w in words if pdfnumbers.one_number(w["text"]) and any(ch.isdigit() for ch in w["text"])]
    num_rows: dict = {}
    for c in g["cells"]:
        if c["cs"] == 1 and any(ch.isdigit() for ch in (c.get("text") or "")):
            num_rows.setdefault(cellboxes.physical(c, g["n_cols"], rtl), set()).add(c["r"])
    num_cols = [a for a, rr in num_rows.items() if len(rr) >= 2]

    def col_of(w):
        cx = (w["x0"] + w["x1"]) / 2
        return next((a for a in num_cols if clo[a] <= cx <= chi[a]), None)

    outside = [w for w in nums if col_of(w) is not None and
               ((w["top"] + w["bottom"]) / 2 > ER[-1] + tol or (w["top"] + w["bottom"]) / 2 < ER[0] - tol)]
    found = 0
    for L in cellboxes.text_lines(outside):
        if len({col_of(w) for w in L["words"]}) < max(2, 0.5 * len(num_cols)):
            continue
        same = [w for w in words if L["top"] - tol <= (w["top"] + w["bottom"]) / 2 <= L["bottom"] + tol
                and EC[0] <= (w["x0"] + w["x1"]) / 2 <= EC[-1]]
        if len(L["words"]) >= 0.6 * len(same):
            found += 1
    if found:
        out["contra"].append(f"end_row: {found} number rows outside the grid")


def holes(g: dict, words_in: dict, out: dict) -> None:
    n = 0
    for c in g["cells"]:
        ws = words_in[(c["r"], c["c"])]
        txt = (c.get("text") or "").strip()
        if (not txt and any(len(w["text"]) > 1 for w in ws)) or (txt and not ws and not c["th"]):
            n += 1
    out["holes"] = n
    if n >= max(3, 0.1 * len(g["cells"])):
        out["contra"].append(f"holes: {n} cells whose text and words disagree")


def row_support(numbers: dict | None, out: dict) -> bool | None:
    if not numbers or not numbers.get("ran"):
        out["numbers"] = {"ran": False, "reason": (numbers or {}).get("reason")}
        return None
    lay = numbers.get("layout") or {}
    cnt = numbers["counts"]
    bad = len(lay.get("missing", [])) + len(lay.get("extra", [])) + len(lay.get("mixed", []))
    if bad:
        out["soft"].append(f"pdf_rows: missing {len(lay.get('missing', []))}, extra {len(lay.get('extra', []))}, "
                           f"mixed {len(lay.get('mixed', []))}")
    good = cnt.get("match", 0) + cnt.get("digits_match", 0)
    out["numbers"] = {"cells": cnt.get("number_cells"), "good": good, "differs": cnt.get("differs", 0)}
    return not bad and good >= 0.8 * max(1, cnt.get("number_cells", 0))


def letters(s: str) -> str:
    return "".join(sorted(ch for ch in unicodedata.normalize("NFKC", s) if ch.isalnum()))


FOLD = str.maketrans("أإآٱىةؤئ", "اااايهوي")
MATCH = 0.8


def bag(s: str) -> Counter:
    """The letters and digits of a text without order: NFKC (presentation forms as base letters), Arabic-Indic
    digits as Latin, hamza seats, alef maqsura and ta marbuta folded."""
    s = unicodedata.normalize("NFKC", (s or "").replace("(cid:", " ")).translate(AR_DIGITS).translate(FOLD)
    return Counter(ch for ch in s if ch.isalnum())


def same_text(a: Counter, b: Counter) -> float:
    n = sum(a.values()) + sum(b.values())
    return 2 * sum((a & b).values()) / n if n else 1.0


def digits(b: Counter) -> Counter:
    return Counter({k: v for k, v in b.items() if k.isdigit()})


def halves(b: Counter) -> tuple[Counter, Counter]:
    """The Arabic and the Latin letters of a bag, digits in both (a bilingual header cell whose text layer holds
    one language only)."""
    ar = Counter({k: v for k, v in b.items() if "\u0600" <= k <= "\u06ff" or k.isdigit()})
    return ar, b - ar + digits(b)


def letter_count(w: dict) -> int:
    return sum(bag(w["text"]).values())


def text_rows(g: dict, words: list, ER: list, EC: list, H_: list, th: float, cut: tuple = ()) -> dict:
    """The text check of a placed grid (cell boxes set): see the module doc. Returns {ok, cells, match, rows,
    rows_ok, distinct_rows, why}."""
    tol = max(2.0, 0.35 * th)
    rows: dict = {}
    bad: list = []
    n_chk = n_ok = 0
    for c in g["cells"]:
        ws = [w for w in words if inside(w, c["box"])]
        want = bag(c.get("text") or "")
        n = sum(want.values())
        row = rows.setdefault(c["r"], {"head": True, "ok": True, "bags": set(), "cells": []})
        row["head"] &= bool(c.get("th"))
        row["cells"].append((c, ws))
        if n:
            have = bag(" ".join(w["text"] for w in ws))
            ok = digits(want) == digits(have) and (same_text(want, have) >= MATCH or bool(c.get("th")) and any(
                sum(part.values()) >= 2 and same_text(part, have) >= MATCH for part in halves(want)))
            if not ok and c.get("th") and not ws:
                continue
            n_chk += 1
            n_ok += ok
            row["bags"].add(tuple(sorted(want.items())))
        else:
            ok = not any(letter_count(w) >= 2 for w in ws)
        row["ok"] &= ok
        if not ok and len(bad) < 3:
            bad.append(f"r{c['r']} c{c['c']} " + ("text differs" if n else "empty cell over words"))
    body = {r: x for r, x in rows.items() if not x["head"] and x["bags"]}
    long_h = [p for p, a, z in H_ if min(z, EC[-1]) - max(a, EC[0]) >= 0.8 * (EC[-1] - EC[0])]
    for r, x in body.items():
        cs = x["cells"]
        if any(c["rs"] > 1 for c, _ in cs):
            continue
        lines = [sorted((L["top"] + L["bottom"]) / 2 for L in cellboxes.text_lines(ws, strict=True))
                 for c, ws in cs if (c.get("text") or "").strip()]
        if len(lines) >= 2 and all(len(y) >= 2 and len(y) == len(lines[0]) and
                                   all(abs(a - b) <= 0.5 * th for a, b in zip(y, lines[0])) for y in lines):
            x["ok"] = False
            bad.append(f"r{r}: every cell holds the same {len(lines[0])} printed lines")
            continue
        y0, y1 = min(c["box"][1] for c, _ in cs) + tol, max(c["box"][3] for c, _ in cs) - tol
        ys = [(w["top"] + w["bottom"]) / 2 for _, ws in cs for w in ws]
        if any(y0 < p < y1 and any(y < p for y in ys) and any(y > p for y in ys) for p in long_h):
            x["ok"] = False
            bad.append(f"r{r}: a rule across the table runs through the row")
    out_x = [w for w in words if letter_count(w) >= 2 and ER[0] <= (w["top"] + w["bottom"]) / 2 <= ER[-1]
             and not EC[0] - tol <= (w["x0"] + w["x1"]) / 2 <= EC[-1] + tol]
    if out_x:
        bad.append(f"{len(out_x)} words beside the grid")
    title = [w for w in cut if letter_count(w) >= 2]
    if title:
        bad.append(f"{len(title)} words left out as a title block above the grid")
    out_y = [w for w in words if letter_count(w) >= 2 and
             not ER[0] - tol <= (w["top"] + w["bottom"]) / 2 <= ER[-1] + tol]
    row_like = 0
    for L in cellboxes.text_lines(out_y):
        yc = (L["top"] + L["bottom"]) / 2
        bands = set()
        for k in cellboxes.clusters_of(L["words"], th):
            bands.update(i for i in range(len(EC) - 1) if EC[i] - tol <= k["x0"] and k["x1"] <= EC[i + 1] + tol)
        row_like += (len(long_h) >= 2 and min(long_h) < yc < max(long_h)) or len(bands) >= 2
    if row_like:
        bad.append(f"{row_like} lines of words above or below the grid inside the frame or in two columns")
    rows_ok = sum(1 for x in body.values() if x["ok"])
    ok = n_chk >= 2 and len(body) >= 2 and all(x["ok"] for x in rows.values()) and not out_x and not row_like and \
        not title
    return {"ok": ok, "cells": n_chk, "match": n_ok, "rows": len(body), "rows_ok": rows_ok,
            "distinct_rows": sum(1 for x in body.values() if x["ok"] and len(x["bags"]) >= 2), "why": bad[:3]}


def text_check(g: dict, ev: dict, crop_wh, table_box, scale: float, th: float, ER: list, EC: list) -> dict:
    """The text check of the placed grid g and its mirror test (see the module doc)."""
    words, H_ = ev["words"], ev["h_rules"]
    cut = ev.get("title_words") or ()
    out = text_rows(g, words, ER, EC, H_, th, cut)
    m = grid.mirror(json.loads(json.dumps(g)))
    by = {(c["r"], c["c"], c["rs"], c["cs"]): bag(c.get("text") or "") for c in g["cells"]}
    if all(by.get((c["r"], c["c"], c["rs"], c["cs"])) == bag(c.get("text") or "") for c in m["cells"]):
        out["direction"] = "same both ways"
        return out
    for c in m["cells"]:
        c.pop("box", None)
        c.pop("box_how", None)
    m["box_agrees"] = None
    edges = place(m, ev, crop_wh, table_box, scale, th, {})
    mo = text_rows(m, words, *edges, H_, th, cut) if edges else {"ok": False, "match": 0}
    out["mirror"] = {"ok": mo["ok"], "match": mo["match"]}
    out["direction"] = "both ways" if mo["ok"] else "proved" if out["ok"] else "unproved"
    return out


def without_title(ev: dict, g: dict) -> dict:
    """The evidence without a title block printed inside the table frame (see the module doc)."""
    words = ev["words"]
    keys = [letters(w["text"]) for w in words]
    mid = [(w["top"] + w["bottom"]) / 2 for w in words]
    head = {letters(x) for c in g["cells"] if c["r"] == 0 for x in (c.get("text") or "").split()} - {""}
    known = {letters(x) for c in g["cells"] for x in (c.get("text") or "").split()}
    found = head & set(keys)
    if not found:
        return ev
    x0, x1 = min(w["x0"] for w in words), max(w["x1"] for w in words)
    y0, y1 = min(w["top"] for w in words), max(w["bottom"] for w in words)
    cut = None
    for p in sorted({p for p, a, z in ev["h_rules"] if min(z, x1) - max(a, x0) >= 0.8 * (x1 - x0)}):
        if p > y0 + 0.3 * (y1 - y0):
            break
        over = [k in known for k, m in zip(keys, mid) if m < p and k]
        if over and len(over) <= 0.15 * len(words) and sum(over) <= 0.3 * len(over) and \
                found <= {k for k, m in zip(keys, mid) if m >= p}:
            cut = p
    if cut is None:
        return ev
    keep = [i for i, m in enumerate(mid) if m >= cut]
    out = dict(ev, words=[words[i] for i in keep], h_rules=[r for r in ev["h_rules"] if r[0] >= cut - 1],
               title_cut=cut, title_words=[w for w, m in zip(words, mid) if m < cut])
    if len(ev.get("page_words") or []) == len(words):
        out["page_words"] = [ev["page_words"][i] for i in keep]
    return out


def check(g: dict, ev: dict | None, crop_wh, numbers: dict | None = None, table_box=(0, 0),
          scale: float = 1.0, text: bool = False) -> dict:
    """The page check of grid g (cells r, c, rs, cs, th, text; dir) against the PDF evidence ev in crop pixels
    (words, h_rules, v_rules, page_words), with the row check's answer `numbers` (pdfnumbers.check_table); text: run
    the text check (structure.text_check)."""
    g = grid.from_cells(json.loads(json.dumps(g)))
    for c in g["cells"]:
        c.pop("box", None)
        c.pop("box_how", None)
    g["box_agrees"] = None
    out = {"dir": g.get("dir"), "contra": [], "soft": [], "spans": {"n": 0, "rules": 0, "text": 0, "none": 0,
                                                                     "cut": 0}}
    if g["problems"]:
        out["contra"].append("width: " + "; ".join(g["problems"][:2]))
        out["verdict"] = "contradicted"
        return out
    words = (ev or {}).get("words") or []
    if not words:
        out["verdict"], out["why"] = "no_evidence", "no words of a text layer in the table box"
        return out
    th = statistics.median(max(1.0, w["bottom"] - w["top"]) for w in words)
    tol = max(2.0, 0.35 * th)
    edges = place(g, ev, crop_wh, table_box, scale, th, out)
    if edges is None:
        out["verdict"] = "unsure"
        return out
    hows = [c.get("box_how") for c in g["cells"]]
    ER, EC = edges
    H_, V_ = ev["h_rules"], ev["v_rules"]
    words_in = {(c["r"], c["c"]): [w for w in words if inside(w, c["box"])] for c in g["cells"]}
    rules_through(g, words_in, H_, V_, tol, out)
    span_checks(g, words_in, ER, EC, H_, V_, tol, out)
    straddles(g, words_in, EC, tol, out)
    end_rows(g, words, ER, EC, tol, out)
    holes(g, words_in, out)
    rows_ok = row_support(numbers, out)
    if text and (numbers or {}).get("reason") != pdfnumbers.GLYPHS:
        out["text"] = text_check(g, ev, crop_wh, table_box, scale, th, ER, EC)
        if rows_ok is None and out["text"]["ok"] and out["text"]["direction"] != "both ways":
            rows_ok = True
            out["rows_by"] = "text"
    out["rows_ok"] = rows_ok
    from_pdf = all(h == "pdf" for h in hows if h)
    empty_part = any(x.startswith("span_empty") for x in out["soft"])
    if out["contra"]:
        out["verdict"] = "contradicted"
    elif from_pdf and not out["spans"]["none"] and not empty_part and rows_ok:
        out["verdict"] = "verified"
    else:
        out["verdict"] = "unsure"
        why = []
        if not from_pdf:
            why.append("some edges interpolated")
        if empty_part:
            why.append("a span covers a ruled empty part")
        if out["spans"]["none"]:
            why.append(f"{out['spans']['none']} spans without evidence")
        if not rows_ok:
            why.append("number rows not all paired" if rows_ok is False else
                       "no number check" if "text" not in out else "no number check, text check: " +
                       (", ".join(out["text"]["why"]) or out["text"]["direction"]))
        out["why"] = "; ".join(why)
    return out


ORDER_KEY = re.compile(r"[^0-9٠-٩.\-]")


def order_key(s: str) -> str | None:
    """The number of a cell text or PDF word for the column order check: digits (Arabic-Indic as Latin), dots and
    minus signs only, kept when it has two digits or more."""
    k = ORDER_KEY.sub("", s or "").translate(AR_DIGITS)
    return k if sum(ch.isdigit() for ch in k) >= 2 else None


def page_lines(words: list[dict]) -> list[list[dict]]:
    """Words in printed lines: a word whose top is within 3 px of the line's first word joins it."""
    out: list = []
    for w in sorted(words, key=lambda w: w["top"]):
        if out and abs(out[-1][0] - w["top"]) < 3:
            out[-1][1].append(w)
        else:
            out.append([w["top"], [w]])
    return [ws for _, ws in out]


def column_order(g: dict, words: list[dict]) -> dict:
    """Column order check (T20 section 9, colorder.py): for each grid row, the numbers that occur once in the row are
    looked up in the printed line that holds most of them once, and the order of their cells (c) is compared with
    their order on the page (x, falling for a right-to-left grid). A row needs 3 such numbers found, and at least half
    of its once-only numbers. A row is reversed when more pairs of numbers are in the opposite order than in the same
    order, in order when at least 0.8 of the pairs are in the same order, else unknown; a row that cannot be tested
    is unknown too. Shape comparisons (PDF grid, PaddleOCR-VL, the vote) cannot see a row written in mirrored column
    order (r3s1: 22 of 95 decided grids); the text layer can."""
    lines = []
    for ws in page_lines(words):
        pos: dict = {}
        for w in ws:
            k = order_key(w["text"])
            if k:
                pos.setdefault(k, []).append((w["x0"] + w["x1"]) / 2)
        lines.append(pos)
    sign = -1 if g.get("dir") == "rtl" else 1
    rows: dict = {}
    for c in g["cells"]:
        k = order_key(c.get("text") or "")
        if k:
            rows.setdefault(c["r"], []).append((c["c"], k))
    ok, rev, unk, reversed_rows = 0, 0, 0, []
    for r, cells in sorted(rows.items()):
        once = Counter(k for _, k in cells)
        cells = [(c, k) for c, k in cells if once[k] == 1]
        if len(cells) < 3:
            continue
        best = max(lines, key=lambda pos: sum(1 for _, k in cells if len(pos.get(k, [])) == 1), default=None)
        pts = [(c, best[k][0]) for c, k in cells if best and len(best.get(k, [])) == 1]
        if len(pts) < 3 or len(pts) < 0.5 * len(cells):
            unk += 1
            continue
        con = dis = 0
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                a = (pts[i][0] - pts[j][0]) * (pts[i][1] - pts[j][1]) * sign
                con += a > 0
                dis += a < 0
        if dis > con:
            rev += 1
            reversed_rows.append(r)
        elif con >= 0.8 * (con + dis):
            ok += 1
        else:
            unk += 1
    return {"rows_ok": ok, "rows_reversed": rev, "rows_unknown": unk, "reversed": reversed_rows}


TEXT = False  # structure.text_check (R3 only, default off): run the text check


def gemini_grid(db: DB, t, rec: dict) -> dict | None:
    """Gemini's grid of a table in the chosen direction, as the structure vote saw it, or None."""
    _, _, have, _ = structure.directed(t, rec, structure.sources(db, t, rec))
    g = have.get("gemini")
    return json.loads(json.dumps(g)) if g else None


def check_table(db: DB, t, rec: dict, g: dict | None = None, order_grid: dict | None = None,
                title: bool = True) -> dict:
    """The page check of one table of a batch (Gemini's grid unless g is given), with the column order check of
    order_grid (the grid the structure step chose, from result "structure", unless given) as "order" when the page
    has a text layer."""
    g = g if g is not None else gemini_grid(db, t, rec)
    if order_grid is None:
        s = (db.get(t["id"], "structure") or {}).get("data") or {}
        order_grid = s.get("grid")
    box, scale = json.loads(t["box"]), t["scale"] or 1.0
    size = json.loads(db.page(t["page"])["size"])
    ev = cellboxes.table_evidence(db, t, rec, size)
    if not ev or not ev["words"]:
        out = check(g, None, (0, 0)) if g is not None else {"verdict": "no_evidence", "contra": [], "soft": []}
        if out["verdict"] == "no_evidence":
            out["why"] = "no Gemini grid" if g is None else \
                "scan, turned crop or no text layer" if not ev else "no words of a text layer in the box"
        out["order"] = None
        return out
    order = column_order(order_grid, ev["words"]) if order_grid and order_grid.get("cells") else None
    if g is None:
        return {"verdict": "no_evidence", "why": "no Gemini grid", "contra": [], "soft": [], "order": order}
    ev = visible_rules(ev, local(t["crop"]))
    if title:
        ev = without_title(ev, g)
    try:
        numbers = pdfnumbers.check_table(db, t, grid.from_cells(json.loads(json.dumps(g))))
    except Exception as e:
        numbers = {"ran": False, "reason": f"error {str(e)[:100]}"}
    w, h = (box[2] - box[0]) * scale, (box[3] - box[1]) * scale
    return {**check(g, ev, (w, h), numbers, box, scale, TEXT), "order": order}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--redo", action="store_true")
    add_cfg_args(ap)
    a = ap.parse_args()
    global TEXT
    TEXT = bool((load_cfg(a.batch, a.sets).get("structure") or {}).get("text_check", False))
    db = DB(batch_dir(a.batch) / "tables.db")
    n: dict = {}
    for t in db.tables():
        if t["status"] in ("skipped", "not_table") or (not a.redo and db.get(t["id"], "pagecheck")):
            continue
        rec = json.loads(db.page(t["page"])["rec"])
        t0 = time.time()
        try:
            out = check_table(db, t, rec)
        except Exception as e:
            db.put(t["id"], "pagecheck", False, None, error=f"error: {str(e)[:200]}", seconds=time.time() - t0)
            n["error"] = n.get("error", 0) + 1
            continue
        db.put(t["id"], "pagecheck", True, out, seconds=time.time() - t0)
        n[out["verdict"]] = n.get(out["verdict"], 0) + 1
    print("page check: " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())))


if __name__ == "__main__":
    main()
