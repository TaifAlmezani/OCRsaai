"""Approximate cell boxes for the chosen grid when no grid with boxes agrees with it (structure.approx_boxes).

Many GASTAT tables have no vertical rules, so the PDF grid and the table model find another grid than Gemini's
and the cells of the chosen grid get no box (or the box of another cell, matched by slot). This module places
every row of the chosen grid between a top and a bottom edge and every physical column between a left and a
right edge, from the position evidence that exists; a cell's box is its row band x its column band (a span covers
several bands), in crop pixels.

Evidence, strongest first:
- exact boxes already on the grid (from the chosen grid itself or a grid that agrees with it): their rows and
  columns are taken as they are, and these boxes are never replaced;
- number cells paired with a PDF number token (pdfnumbers.check: verdict match, digits_match or differs; the
  token passed the column test): the token's line belongs to the cell's row and its x to the cell's column;
- PDF text lines (words of the text layer grouped by vertical overlap, so a label written on two lines next to a
  number centred between them is one line): the lines are dealt to the grid rows in order (dynamic programming),
  each row expecting as many lines as its tallest cell has in Gemini's text (cell "lines", else 1 for text, 0 for
  an empty row); a line can be left out (a title above the table, a source note under it) at a cost, a line that
  holds a row's number token cannot go to another row;
- word clusters for columns: the words of the rows with no column span and at least two filled cells, projected
  on the x axis; gaps wider than a third of the text height cut clusters; clusters are dealt to the physical
  columns in order the same way (a cluster holding a column's number token stays with that column; one holding
  tokens of two columns is cut between them);
- ruling lines and rectangle edges of the PDF inside the table box: the edge between two rows (columns) with
  located text is the rule in the gap nearest its middle, else the middle of the gap; the outer edge of a row with
  text next to a row without is the rule within one pad of its text, else the text edge plus a pad (half the
  typical gap);
- the table model's cells (source "tsr", left to right, also on scans): its row (column) bands when it has as
  many rows (columns) as the grid, else its edges inside a run of unplaced bands when there are exactly as many as
  the run needs;
- even spacing between known edges, last.
Quality per box (cell "box_how"): "pdf" when all four edges come from exact boxes, PDF text or PDF rules; "tsr"
when the table model placed an edge and nothing was interpolated; "interpolated" when an edge was spaced evenly.
When some band of a table collapses to nothing (cells left without a box: the rows or columns were dealt wrongly,
pilot r3p1: 2 tables, where most disagreements came from boxes one row or column off), every approximate box of
that table is marked "interpolated", so it is shown but never confirms.
A table with no evidence at all (no words, no table model, no exact box), or whose edges on one axis would all be
spaced evenly (a scan whose table model has another row or column count: pilot r3p1, one scan, almost no box on its
cell), gets no approximate box.
"box_words" is the number of PDF words whose centre lies inside the box (only when the page has a text layer):
decide.py uses it to refuse confirming an empty cell whose box holds words, or a text cell whose box holds none.
Crops turned upright (tables.rotation) and rotated pages use no PDF evidence (positions do not map), only the
table model. Boxes the table model gave the grid (box_source "tsr") are replaced as well: SLANeXt (tsr.py) returns
boxes stretched on the short side of the crop to the length of the long side (tsr_upright undoes that for its use
as evidence) and loose even then.
match_text (default off; only the page check, pagecheck.py, sets it): a word cluster that no number token ties to a
column, whose words are all words of the cell texts of exactly one column, is tied to that column. Without it a tie in
the dealing costs can give a column's words to its neighbour (batch 1, GASTAT 890fc9c2687f page 191: the words of the
"sex" column went to the name column next to it, whose names are centred over two rows and so not in the plain rows).
Dealing costs (row_content, col_content, skips): leaving a line out costs 0.3 outside the ruled part of the table
(between its first and last long rule, a rule being at least 0.4 of the text width once collinear pieces are
joined), 1 between rows and 1.5 inside the ruled part; taking a line outside it costs 1.5; a long rule between two
lines of one row costs 5 (0.4 in header rows); a gap between them wider than 0.6 text heights (3 in header rows)
costs its excess; a row with text that gets no line costs 1, one more line than expected 1. Words under 0.4 text
heights tall are not lines. When a run of unplaced bands has exactly as many long rules inside it as it needs
edges, the rules are its edges; an outer edge of an unplaced band is the outermost long rule.
Measured on pilot r3p1 (structure.approx_boxes on a copy): 1,464 cells of 18 tables whose PDF grid agrees with
Gemini's, exact boxes hidden: median IoU 0.99, all centres inside the exact box; with the PDF rules hidden too (as on
a table without rules): median IoU 0.79, 94% of centres inside.
"""
from __future__ import annotations

import json
import statistics

from ocrsaai.textnorm import _presentation_to_base

from . import grid, pdfnumbers
from .pdftext import open_page

RANK = {"pdf": 0, "tsr": 1, "interpolated": 2}
INF = float("inf")


def worst(*qs: str) -> str:
    return max(qs, key=lambda q: RANK[q])


def page_evidence(pdf_path: str, page_no: int, table_box, page_size, scale: float) -> dict | None:
    """Words (page and crop pixels) and rules (crop pixels) of the PDF inside the table box, or None."""
    W, H = page_size
    with open_page(pdf_path, page_no) as pg:
        if (pg.rotation or 0) % 360 or not pg.chars:
            return None
        sx, sy = float(pg.width) / W, float(pg.height) / H
        bb = (max(0, table_box[0] * sx), max(0, table_box[1] * sy), min(pg.width, table_box[2] * sx),
              min(pg.height, table_box[3] * sy))
        try:
            cut = pg.crop(bb)
            ws = cut.dedupe_chars().extract_words(keep_blank_chars=False, use_text_flow=False)
            lines, rects = list(cut.lines), list(cut.rects)
        except Exception:
            return None
    X = lambda x: (x / sx - table_box[0]) * scale
    Y = lambda y: (y / sy - table_box[1]) * scale
    page_words = [{"text": w["text"], "x0": w["x0"] / sx, "x1": w["x1"] / sx, "top": w["top"] / sy,
                   "bottom": w["bottom"] / sy} for w in ws if w.get("upright", True)]
    words = [{"text": w["text"], "x0": X(w["x0"]), "x1": X(w["x1"]), "top": Y(w["top"]), "bottom": Y(w["bottom"])}
             for w in ws if w.get("upright", True)]
    h_rules, v_rules = [], []
    for o in lines:
        if abs(o["bottom"] - o["top"]) < 1.5:
            h_rules.append((Y((o["top"] + o["bottom"]) / 2), X(o["x0"]), X(o["x1"])))
        elif abs(o["x1"] - o["x0"]) < 1.5:
            v_rules.append((X((o["x0"] + o["x1"]) / 2), Y(o["top"]), Y(o["bottom"])))
    for o in rects:
        if o["bottom"] - o["top"] < 2:
            h_rules.append((Y((o["top"] + o["bottom"]) / 2), X(o["x0"]), X(o["x1"])))
        elif o["x1"] - o["x0"] < 2:
            v_rules.append((X((o["x0"] + o["x1"]) / 2), Y(o["top"]), Y(o["bottom"])))
        else:
            h_rules += [(Y(o["top"]), X(o["x0"]), X(o["x1"])), (Y(o["bottom"]), X(o["x0"]), X(o["x1"]))]
            v_rules += [(X(o["x0"]), Y(o["top"]), Y(o["bottom"])), (X(o["x1"]), Y(o["top"]), Y(o["bottom"]))]
    return {"page_words": page_words, "words": words, "h_rules": merge_rules(h_rules), "v_rules": merge_rules(v_rules)}


def merge_rules(segs: list[tuple[float, float, float]], tol: float = 2.0, join: float = 8.0) -> list[tuple]:
    """Rule segments (position, start, end) at the same position (within tol) joined into one when they meet or
    leave a gap of at most `join` (tables drawn as one rectangle per cell)."""
    groups: list[list] = []
    for seg in sorted(segs):
        if groups and seg[0] - groups[-1][-1][0] <= tol:
            groups[-1].append(seg)
        else:
            groups.append([seg])
    out = []
    for grp in groups:
        pos = statistics.median(x[0] for x in grp)
        run: list = []
        for _, a, b in sorted(grp, key=lambda x: x[1]):
            if run and a <= run[1] + join:
                run[1] = max(run[1], b)
            else:
                if run:
                    out.append((pos, run[0], run[1]))
                run = [a, b]
        out.append((pos, run[0], run[1]))
    return out


def rule_positions(segs: list[tuple], min_total: float, tol: float = 2.0) -> list[float]:
    """Positions where the rule segments (within tol) add up to at least min_total (a column edge drawn as the
    side of every other shaded row counts)."""
    out: list[list] = []
    for pos, a, b in sorted(segs):
        if out and pos - out[-1][0] <= tol:
            out[-1][1] += b - a
        else:
            out.append([pos, b - a])
    return [p for p, total in out if total >= min_total]


def table_evidence(db, t, rec: dict, page_size) -> dict | None:
    """page_evidence for one table of a batch, or None on scans, turned crops and pages without a text layer."""
    from .common import local
    if rec.get("scan") or t["rotation"]:
        return None
    try:
        return page_evidence(str(local(rec["pdf"])), rec["page"], json.loads(t["box"]), page_size, t["scale"] or 1.0)
    except Exception:
        return None


def physical(c: dict, n_cols: int, rtl: bool) -> int:
    return n_cols - c["c"] - c.get("cs", 1) if rtl else c["c"]


def text_lines(words: list[dict], strict: bool = False) -> list[dict]:
    """Words grouped into printed lines, top to bottom. A word joins the line above when it overlaps it by half
    its height by 0.3 (the line grows, so a centred number joins the two lines of a label beside it); strict: when its
    centre is within half a text height of the line's centre."""
    if not words:
        return []
    h = statistics.median(max(1.0, w["bottom"] - w["top"]) for w in words)
    out: list[dict] = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        wh = max(1.0, w["bottom"] - w["top"])
        if out:
            L = out[-1]
            if strict:
                join = abs((w["top"] + w["bottom"]) / 2 - statistics.fmean(
                    (u["top"] + u["bottom"]) / 2 for u in L["words"])) < 0.5 * h
            else:
                join = min(L["bottom"], w["bottom"]) - max(L["top"], w["top"]) >= 0.3 * wh
            if join:
                L["words"].append(w)
                L["top"], L["bottom"] = min(L["top"], w["top"]), max(L["bottom"], w["bottom"])
                continue
        out.append({"top": w["top"], "bottom": w["bottom"], "words": [w]})
    return out


def expected_lines(g: dict) -> list[int]:
    """Per grid row: the line count of its tallest single-row cell in Gemini's text (0 for an empty row)."""
    e = [0] * g["n_rows"]
    for c in g["cells"]:
        if c.get("rs", 1) != 1 or c["r"] >= g["n_rows"]:
            continue
        n = len(c["lines"]) if c.get("lines") else (1 if (c.get("text") or "").strip() else 0)
        e[c["r"]] = max(e[c["r"]], n)
    return e


def deal(n_bands: int, n_items: int, take_cost, owner: list[set], skip_out: list[float], skip_in: list[float],
         max_take: int) -> list[tuple[int, int]] | None:
    """Monotone dealing of items (lines, clusters) to bands: [(first, end)] per band, or None when the hard
    constraints cannot be met: an item owned by a band goes to that band. take_cost(band, first, end) also prices
    the breaks (rules) between the items a band takes; leaving item j out costs skip_out[j] before the first or
    after the last band, skip_in[j] between bands."""
    need: dict[int, tuple[int, int]] = {}
    for j, s in enumerate(owner):
        for b in s:
            lo, hi = need.get(b, (j, j))
            need[b] = (min(lo, j), max(hi, j))
    f = [[INF] * (n_items + 1) for _ in range(n_bands + 1)]
    back: list[list] = [[None] * (n_items + 1) for _ in range(n_bands + 1)]
    f[0][0] = 0.0
    for r in range(n_bands + 1):
        for j in range(n_items + 1):
            if f[r][j] == INF:
                continue
            if j < n_items and not owner[j]:
                c = f[r][j] + (skip_out[j] if r in (0, n_bands) else skip_in[j])
                if c < f[r][j + 1]:
                    f[r][j + 1], back[r][j + 1] = c, ("skip", r, j)
            if r == n_bands:
                continue
            for k in range(j, min(n_items, j + max_take) + 1):
                if k > j and owner[k - 1] and owner[k - 1] != {r}:
                    break
                if r in need and not (j <= need[r][0] and need[r][1] < k):
                    continue
                c = f[r][j] + take_cost(r, j, k)
                if c < f[r + 1][k]:
                    f[r + 1][k], back[r + 1][k] = c, ("take", r, j)
    if f[n_bands][n_items] == INF:
        return None
    out: list = [None] * n_bands
    r, j = n_bands, n_items
    while r or j:
        kind, pr, pj = back[r][j]
        if kind == "take":
            out[pr] = (pj, j)
        r, j = pr, pj
    return out


def count_cost(e: int, n: int, extra: float) -> float:
    """A band expecting e items (0 = empty) that takes n: 1 for a missing band, `extra` per item too many."""
    if e == 0:
        return float(n)
    if n == 0:
        return 1.0
    return 0.01 * (e - n) if n <= e else extra * (n - e)


def gap_cost(spans: list[tuple[float, float]], j: int, k: int, size: float, free: float) -> float:
    """Items j..k-1 in one band: each gap between them wider than `free` text heights costs its excess."""
    return sum(max(0.0, (spans[i + 1][0] - spans[i][1]) / size - free) for i in range(j, k - 1))


def skips(spans: list[tuple[float, float]], rules: list[float]) -> tuple[list[float], list[float], list[bool],
                                                                       list[bool]]:
    """Costs of leaving each item out (outside, between bands), the breaks between neighbours and whether each
    item lies outside the ruled part of the table (between its first and last long rule; all inside when there are
    fewer than two), for items given as (start, end) along the axis. Leaving an item out costs 1 between bands,
    0.3 before the first or after the last band, and 1.5 anywhere when it lies inside the ruled part."""
    lo, hi = (rules[0], rules[-1]) if len(rules) >= 2 else (-INF, INF)
    inside = [lo < (a + b) / 2 < hi for a, b in spans]
    out = [1.5 if x and len(rules) >= 2 else 0.3 for x in inside]
    brk = [any(spans[j][1] - 1 <= x <= spans[j + 1][0] + 1 for x in rules) for j in range(len(spans) - 1)]
    return out, [max(1.0, x) for x in out], brk, [not x for x in inside]


def row_content(g: dict, words: list[dict], anchors: dict, rules: list[float]) -> tuple[list, list]:
    """Per grid row: (top, bottom) of its PDF text or None, and the lines dealt to each row. Words less than 0.4
    text heights tall (leader dots, drawn lines set as text) are left out. A row taking several lines pays for
    each gap between them wider than 0.6 text heights (a header line and the first body line are not one row) and 5
    for each long rule between them; in the header rows, whose Arabic and English lines are often printed far apart
    and in two shaded boxes, 3 text heights are free and a rule costs 0.4. A line outside the ruled part of the
    table (a title above its top rule) costs 1.5 to take and 0.3 to leave out."""
    R = g["n_rows"]
    e = expected_lines(g)
    if words:
        h = statistics.median(max(1.0, w["bottom"] - w["top"]) for w in words)
        words = [w for w in words if w["bottom"] - w["top"] >= 0.4 * h]
    for strict in (False, True):
        lines = text_lines(words, strict)
        owner = [set() for _ in lines]
        for (r, _), b in anchors.items():
            yc = (b[1] + b[3]) / 2
            j = min(range(len(lines)), key=lambda j: 0 if lines[j]["top"] <= yc <= lines[j]["bottom"] else
                    min(abs(lines[j]["top"] - yc), abs(lines[j]["bottom"] - yc)), default=None)
            if j is not None:
                owner[j].add(r)
        if all(len(s) <= 1 for s in owner):
            break
    else:
        owner = [s if len(s) <= 1 else set() for s in owner]
    spans = [(L["top"], L["bottom"]) for L in lines]
    s_out, s_in, brk, outside = skips(spans, rules)
    h = statistics.median(max(1.0, w["bottom"] - w["top"]) for w in words) if words else 1.0
    head = grid.header_rows(g)
    got = deal(R, len(lines), lambda r, j, k: count_cost(e[r], k - j, 1.0) + 1.5 * sum(outside[j:k]) +
               gap_cost(spans, j, k, h, 3.0 if r < head else 0.6) + (0.4 if r < head else 5.0) * sum(brk[j:k - 1]),
               owner, s_out, s_in, max(e + [1]) * 2 + 3)
    if got is None:
        return [None] * R, [[] for _ in range(R)]
    content, dealt = [], []
    for r in range(R):
        a, b = got[r] if got[r] else (0, 0)
        ls = lines[a:b]
        dealt.append(ls)
        content.append((min(L["top"] for L in ls), max(L["bottom"] for L in ls)) if ls else None)
    return content, dealt


def clusters_of(words: list[dict], gap: float, rules: list[float] = ()) -> list[dict]:
    """Word x ranges merged when the gap is at most `gap` and no rule lies between them."""
    out: list[dict] = []
    for w in sorted(words, key=lambda w: w["x0"]):
        if out and w["x0"] <= out[-1]["x1"] + gap and \
                not any(out[-1]["x1"] - 1 <= x <= w["x0"] + 1 for x in rules):
            out[-1]["x1"] = max(out[-1]["x1"], w["x1"])
            out[-1]["words"].append(w)
        else:
            out.append({"x0": w["x0"], "x1": w["x1"], "words": [w]})
    return out


def word_key(s: str) -> str:
    """A word or cell text with presentation forms as base letters, tatweel and spaces removed."""
    return _presentation_to_base(s or "").replace("ـ", "").replace(" ", "")


def text_owners(g: dict, plain: list[int], split: list[dict], owner: list[set], rtl: bool) -> None:
    """match_text of fill: a cluster with no owner whose words all have letters and each equal (in either order of
    letters, as PDF text layers store Arabic visually) a word of the single cells of exactly one physical column in
    the plain rows belongs to that column."""
    by_col: dict[int, set] = {}
    for c in g["cells"]:
        if c.get("cs", 1) == 1 and c["r"] in plain:
            by_col.setdefault(physical(c, g["n_cols"], rtl), set()).update(
                word_key(x) for x in (c.get("text") or "").split())
    for j, k in enumerate(split):
        if owner[j]:
            continue
        keys = [word_key(w["text"]) for w in k["words"]]
        if not keys or not all(any(ch.isalpha() for ch in x) for x in keys):
            continue
        cols = [a for a, ws in by_col.items() if all(x in ws or x[::-1] in ws for x in keys)]
        if len(cols) == 1:
            owner[j] = {cols[0]}


def col_content(g: dict, dealt: list, anchors: dict, rtl: bool, rules: list[float], match_text: bool = False) -> list:
    """Per physical column: (left, right) of its PDF words or None."""
    N = g["n_cols"]
    spanned, filled = set(), {}
    for c in g["cells"]:
        if c.get("cs", 1) > 1:
            spanned.update(range(c["r"], c["r"] + c.get("rs", 1)))
        if c.get("rs", 1) == 1 and (c.get("text") or "").strip():
            filled[c["r"]] = filled.get(c["r"], 0) + 1
    plain = [r for r in range(g["n_rows"]) if r not in spanned and filled.get(r, 0) >= min(2, N)]
    words = [w for r in plain for L in dealt[r] for w in L["words"]]
    if not words:
        return [None] * N
    h = statistics.median(max(1.0, w["bottom"] - w["top"]) for w in words)
    cl = clusters_of(words, h / 3, rules)
    marks: dict[int, list] = {}
    cells = {(c["r"], c["c"]): c for c in g["cells"]}
    for (r, cc), b in anchors.items():
        c = cells.get((r, cc))
        if c and c.get("cs", 1) == 1:
            marks.setdefault(physical(c, N, rtl), []).append(b)
    split = []
    for k in cl:
        inside = sorted({a for a, bs in marks.items() for b in bs if k["x0"] <= (b[0] + b[2]) / 2 <= k["x1"]})
        if len(inside) < 2:
            split.append(k)
            continue
        cuts = []
        for a, b in zip(inside, inside[1:]):
            right_a = max(x[2] for x in marks[a] if k["x0"] <= (x[0] + x[2]) / 2 <= k["x1"])
            left_b = min(x[0] for x in marks[b] if k["x0"] <= (x[0] + x[2]) / 2 <= k["x1"])
            cuts.append((right_a + left_b) / 2)
        parts = [[] for _ in range(len(cuts) + 1)]
        for w in k["words"]:
            xc = (w["x0"] + w["x1"]) / 2
            parts[sum(1 for x in cuts if xc > x)].append(w)
        split += [{"x0": min(w["x0"] for w in p), "x1": max(w["x1"] for w in p), "words": p} for p in parts if p]
    owner = [set() for _ in split]
    for a, bs in marks.items():
        for b in bs:
            xc = (b[0] + b[2]) / 2
            j = next((j for j, k in enumerate(split) if k["x0"] - 0.5 * h <= xc <= k["x1"] + 0.5 * h), None)
            if j is not None:
                owner[j].add(a)
    owner = [s if len(s) <= 1 else set() for s in owner]
    if match_text:
        text_owners(g, plain, split, owner, rtl)
    e = [0] * N
    for c in g["cells"]:
        if c.get("cs", 1) == 1 and c["r"] in plain and (c.get("text") or "").strip():
            e[physical(c, N, rtl)] = 1
    spans = [(k["x0"], k["x1"]) for k in split]
    s_out, s_in, brk, outside = skips(spans, rules)
    got = deal(N, len(split), lambda a, j, k: count_cost(e[a], k - j, 0.5) + 0.5 * gap_cost(spans, j, k, h, 1.0)
               + 5.0 * sum(brk[j:k - 1]) + sum(outside[j:k]), owner, [0.5 if x < 1 else x for x in s_out], s_in, len(split))
    if got is None:
        out: list = [None] * N
        for a, bs in marks.items():
            out[a] = (min(b[0] for b in bs), max(b[2] for b in bs))
        return out
    return [(min(k["x0"] for k in split[a:b]), max(k["x1"] for k in split[a:b])) if b > a else None
            for a, b in (x or (0, 0) for x in got)]


def tsr_upright(tsr: dict | None, crop_wh) -> dict | None:
    """The table model's grid with its boxes brought into crop pixels: SLANeXt (tsr.py) returns boxes stretched
    on the short side of the crop to the length of the long side (a 753 x 205 crop has boxes down to y = 713), so
    that axis is scaled by short / long when the boxes reach past the crop."""
    if not tsr or not tsr.get("cells"):
        return tsr
    W, H = crop_wh
    L = max(W, H)
    bs = [c["box"] for c in tsr["cells"] if c.get("box")]
    if not bs:
        return tsr
    fx = W / L if W < H and max(b[2] for b in bs) > 1.05 * W else 1.0
    fy = H / L if H < W and max(b[3] for b in bs) > 1.05 * H else 1.0
    out = dict(tsr)
    out["cells"] = [{**c, "box": [c["box"][0] * fx, c["box"][1] * fy, c["box"][2] * fx, c["box"][3] * fy]}
                    if c.get("box") else c for c in tsr["cells"]]
    return out


def tsr_bands(tsr: dict | None, axis: str) -> tuple[list, list[float]]:
    """The table model's bands per row ("y") or physical column ("x") from its single-span cells, and all its
    edges on that axis."""
    if not tsr or not tsr.get("cells"):
        return [], []
    i0, i1, key, span = (1, 3, "r", "rs") if axis == "y" else (0, 2, "c", "cs")
    by: dict[int, list] = {}
    edges = []
    for c in tsr["cells"]:
        b = c.get("box")
        if not b:
            continue
        edges += [b[i0], b[i1]]
        if c.get(span, 1) == 1:
            by.setdefault(c[key], []).append(b)
    n = max([c[key] + c.get(span, 1) for c in tsr["cells"]], default=0)
    bands = [(statistics.median(b[i0] for b in by[i]), statistics.median(b[i1] for b in by[i])) if i in by else None
             for i in range(n)]
    return bands, sorted(edges)


def near_rule(rules: list[float], lo: float, hi: float, aim: float) -> float | None:
    inside = [x for x in rules if lo <= x <= hi]
    return min(inside, key=lambda x: abs(x - aim)) if inside else None


def edges_of(n: int, exact: list, content: list, rules: list[float], tsr: tuple[list, list[float]],
             extent: tuple[float, float] | None, long_rules: list[float] = ()) -> tuple[list, list[str]] | None:
    """n + 1 edges along one axis with their quality, from the band intervals (see the module doc). An outer edge
    of an unplaced band is the outermost long rule beyond the placed ones; a run of unplaced bands takes the long
    rules inside it, then the table model's edges, when there are exactly as many as it needs."""
    tb, te = tsr
    known: list = []
    for i in range(n):
        if exact[i]:
            known.append((exact[i], "exact"))
        elif content[i]:
            known.append((content[i], "content"))
        elif len(tb) == n and tb[i]:
            known.append((tb[i], "tsr"))
        else:
            known.append(None)
    gaps = [known[i + 1][0][0] - known[i][0][1] for i in range(n - 1)
            if known[i] and known[i + 1] and known[i][1] == "content" and known[i + 1][1] == "content"
            and known[i + 1][0][0] > known[i][0][1]]
    sizes = [k[0][1] - k[0][0] for k in known if k and k[1] == "content"]
    if gaps:
        pad = statistics.median(gaps) / 2
    elif sizes:
        pad = 0.3 * statistics.median(sizes)
    else:
        pad = 0.0
    if sizes:
        pad = min(max(pad, 0.1 * statistics.median(sizes)), statistics.median(sizes))
    slack = 0.4 * min(sizes) if sizes else 0.0
    Q = {"exact": "pdf", "content": "pdf", "tsr": "tsr"}
    E: list = [None] * (n + 1)
    S: list = [None] * (n + 1)

    def after(k):
        (a, b), kind = k
        if kind != "content":
            return b
        x = near_rule(rules, b - slack, b + 2 * pad + slack, b + pad)
        return x if x is not None else b + pad

    def before(k):
        (a, b), kind = k
        if kind != "content":
            return a
        x = near_rule(rules, a - 2 * pad - slack, a + slack, a - pad)
        return x if x is not None else a - pad

    for i in range(n + 1):
        lo = known[i - 1] if i > 0 else None
        hi = known[i] if i < n else None
        if lo and hi:
            if lo[1] == "exact" and hi[1] == "exact":
                E[i] = (lo[0][1] + hi[0][0]) / 2
            elif lo[1] == "exact":
                E[i] = lo[0][1]
            elif hi[1] == "exact":
                E[i] = hi[0][0]
            else:
                a, b = lo[0][1], hi[0][0]
                x = near_rule(rules, min(a, b) - slack, max(a, b) + slack, (a + b) / 2)
                E[i] = x if x is not None else (a + b) / 2
            S[i] = worst(Q[lo[1]], Q[hi[1]])
        elif lo:
            E[i], S[i] = after(lo), Q[lo[1]]
        elif hi:
            E[i], S[i] = before(hi), Q[hi[1]]
    placed = [x for x in E if x is not None]
    if E[0] is None:
        above = [x for x in long_rules if not placed or x < min(placed) - 2]
        if above:
            E[0], S[0] = min(above), "pdf"
    if E[n] is None:
        below = [x for x in long_rules if not placed or x > max(placed) + 2]
        if below:
            E[n], S[n] = max(below), "pdf"
    if E[0] is None or E[n] is None:
        if extent is None:
            vals = [x for x in E if x is not None]
            if not vals:
                return None
            extent = (min(vals), max(vals))
        if E[0] is None:
            E[0], S[0] = min(extent[0], min([x for x in E if x is not None], default=extent[0])), "interpolated"
        if E[n] is None:
            E[n], S[n] = max(extent[1], max([x for x in E if x is not None], default=extent[1])), "interpolated"
    i = 0
    while i <= n:
        if E[i] is not None:
            i += 1
            continue
        j = i
        while E[j] is None:
            j += 1
        a, b, need = E[i - 1], E[j], j - i
        for source, quality in ((long_rules, "pdf"), (te, "tsr")):
            merged: list[float] = []
            for x in sorted(x for x in source if a + 2 < x < b - 2):
                if merged and x - merged[-1] < max(4.0, 0.25 * (b - a) / (need + 1)):
                    merged[-1] = (merged[-1] + x) / 2
                else:
                    merged.append(x)
            if len(merged) == need:
                for k, x in enumerate(merged):
                    E[i + k], S[i + k] = x, quality
                break
        else:
            for k in range(need):
                E[i + k], S[i + k] = a + (b - a) * (k + 1) / (need + 1), "interpolated"
        i = j
    for i in range(1, n + 1):
        if E[i] < E[i - 1]:
            E[i] = E[i - 1]
    return E, S


def exact_bands(g: dict, rtl: bool) -> tuple[list, list]:
    rows: dict[int, list] = {}
    cols: dict[int, list] = {}
    for c in g["cells"]:
        b = c.get("box")
        if not b or c.get("box_how"):
            continue
        if c.get("rs", 1) == 1:
            rows.setdefault(c["r"], []).append(b)
        if c.get("cs", 1) == 1:
            cols.setdefault(physical(c, g["n_cols"], rtl), []).append(b)
    R = [(statistics.median(b[1] for b in rows[r]), statistics.median(b[3] for b in rows[r])) if r in rows else None
         for r in range(g["n_rows"])]
    C = [(statistics.median(b[0] for b in cols[a]), statistics.median(b[2] for b in cols[a])) if a in cols else None
         for a in range(g["n_cols"])]
    return R, C


def anchors_of(g: dict, ev: dict | None, table_box, scale: float) -> dict:
    """{(r, c): token box in crop pixels} of the number cells pdfnumbers pairs with a PDF token."""
    if not ev or not ev.get("page_words"):
        return {}
    res = pdfnumbers.check(g, pdfnumbers.tokens_of(ev["page_words"]), table_box, scale)
    return {k: v["box"] for k, v in res["cells"].items() if v.get("box") and v["verdict"] != "unmatched"}


def fill(g: dict, crop_wh, ev: dict | None = None, tsr: dict | None = None, table_box=(0, 0),
         scale: float = 1.0, anchors: dict | None = None, match_text: bool = False) -> dict:
    """Gives every cell of grid g without an exact box an approximate one (box, box_how, box_words); returns
    counts. A grid whose boxes do not agree with it (box_agrees False) or come from the table model (box_source
    "tsr", stretched and loose, see tsr_upright) loses those boxes first."""
    if g.get("box_agrees") is False or g.get("box_source") == "tsr":
        for c in g["cells"]:
            c.pop("box", None)
    if not g["cells"] or not g.get("n_rows") or not g.get("n_cols"):
        return {"cells": len(g["cells"]), "placed": 0}
    rtl = g.get("dir") == "rtl"
    W, H = crop_wh
    tsr = tsr_upright(tsr, crop_wh)
    words = (ev or {}).get("words") or []
    if anchors is None:
        anchors = anchors_of(g, ev, table_box, scale)
    ex_r, ex_c = exact_bands(g, rtl)
    width = (max(w["x1"] for w in words) - min(w["x0"] for w in words)) if words else W
    height = (max(w["bottom"] for w in words) - min(w["top"] for w in words)) if words else H
    h_rules = rule_positions((ev or {}).get("h_rules", []), 0.15 * width)
    v_rules = rule_positions((ev or {}).get("v_rules", []), 0.1 * height)
    long_h = [y for y, x0, x1 in (ev or {}).get("h_rules", []) if x1 - x0 >= 0.4 * width]
    long_v = [x for x, y0, y1 in (ev or {}).get("v_rules", []) if y1 - y0 >= 0.4 * height]
    rc, dealt = (row_content(g, words, anchors, sorted(set(long_h))) if words else
                 ([None] * g["n_rows"], [[] for _ in range(g["n_rows"])]))
    cc = col_content(g, dealt, anchors, rtl, sorted(set(long_v)), match_text) if words else [None] * g["n_cols"]
    used = [w for ls in dealt for L in ls for w in L["words"]]
    xs = [(w["x0"], w["x1"]) for w in used]
    ys = [(w["top"], w["bottom"]) for w in used]
    tb_y, tb_x = tsr_bands(tsr, "y"), tsr_bands(tsr, "x")
    boxes = [c["box"] for c in g["cells"] if c.get("box")] + [c["box"] for c in (tsr or {}).get("cells", [])
                                                              if c.get("box")]
    if xs or boxes:
        ext_x = (min([x[0] for x in xs] + [b[0] for b in boxes]), max([x[1] for x in xs] + [b[2] for b in boxes]))
        ext_y = (min([y[0] for y in ys] + [b[1] for b in boxes]), max([y[1] for y in ys] + [b[3] for b in boxes]))
    else:
        ext_x = ext_y = None
    ey = edges_of(g["n_rows"], ex_r, rc, h_rules, tb_y, ext_y, sorted(set(long_h)))
    ex = edges_of(g["n_cols"], ex_c, cc, v_rules, tb_x, ext_x, sorted(set(long_v)))
    placed = 0
    if ey is None or ex is None:
        return {"cells": len(g["cells"]), "placed": 0}
    E, SE = ey
    C, SC = ex
    if all(q == "interpolated" for q in SE) or all(q == "interpolated" for q in SC):
        return {"cells": len(g["cells"]), "placed": 0, "why": "no position evidence on one axis"}
    if xs:
        C[0], C[-1] = min(C[0], min(x[0] for x in xs) - 2), max(C[-1], max(x[1] for x in xs) + 2)
    for c in g["cells"]:
        if c.get("box"):
            continue
        a = physical(c, g["n_cols"], rtl)
        r0, r1 = c["r"], min(g["n_rows"], c["r"] + c.get("rs", 1))
        a1 = min(g["n_cols"], a + c.get("cs", 1))
        box = [max(0.0, C[a]), max(0.0, E[r0]), min(float(W), C[a1]), min(float(H), E[r1])]
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            continue
        c["box"] = [round(v, 1) for v in box]
        c["box_how"] = worst(SE[r0], SE[r1], SC[a], SC[a1])
        if words:
            c["box_words"] = sum(1 for w in words if box[0] <= (w["x0"] + w["x1"]) / 2 <= box[2]
                                 and box[1] <= (w["top"] + w["bottom"]) / 2 <= box[3])
        placed += 1
    collapsed = sum(1 for c in g["cells"] if not c.get("box"))
    if collapsed:
        for c in g["cells"]:
            if c.get("box_how"):
                c["box_how"] = "interpolated"
    return {"cells": len(g["cells"]), "placed": placed, "collapsed": collapsed, "anchors": len(anchors),
            "rows_with_text": sum(1 for x in rc if x), "cols_with_text": sum(1 for x in cc if x)}
