"""Number cells checked against the PDF text layer row by row, with no grid: for born-digital pages whose ruled
grid is wrong (horizontal rules only), so the PDF digits cannot be looked up by cell slot.

Arabic letters in the text layer are not trusted (visual order, broken glyphs); positions and digits are.

PDF side: words inside the table box (characters printed twice for bold are dropped first). A word is a number
token when every character is a digit (Latin or Arabic-Indic), a separator , . ٫ ٬, a sign, %, ٪ or a bracket;
words with letters or other marks (dates with /, "م2", footnote stars) are left out. Tokens are grouped into
printed rows by their vertical centre and ordered left to right; each keeps its position on the page.
Label side: per grid row, the cells that are a number in the sense of cells.NUMERIC and hold a digit, in physical
left-to-right order (c reversed for dir rtl, colspans taken by their left edge). A number cell spanning rows, or
holding several numbers ("48 31"; "1 250" counts as one), is not checked (unmatched).
Printed form: digits in Latin, spaces removed; the part from the first to the last digit is compared as it is
(separators , . ٫ ٬ are different marks), and the marks outside it as present or not (minus, brackets, %, plus),
because their side changes with the writing direction. Brackets are told apart as a pair, an opening one alone and a
closing one alone, so "5)" or "(5" is not the printed form of "(5)". ٪ counts as %, – and − as a minus. Digit
script is not compared: these PDFs often store Latin digits that the font draws as Arabic-Indic ones. Such a font
also draws the stored "." as the Arabic decimal separator (Umm Al-Qura, checked at 600 DPI), so when the label
writes Arabic-Indic digits and the text layer Latin ones, the PDF's "." is read as ٫.

Rows: label rows and PDF rows that hold numbers are aligned in order (dynamic programming; a pair counts only when
at least half of the shorter row's numbers are equal), so missing, extra and wrapped rows on either side are
skipped. A pair is kept only when every best alignment has it: when another alignment with the same score leaves
it out (a label row repeated among equal rows), the row is not used ("row pairing not certain"). Between two kept
pairs, the PDF rows are cut down to the tokens that sit in a known number column (see Columns); when as many PDF
rows as label rows are left, with the same count of numbers row by row, they are paired in order too (a row whose
numbers all differ; serial numbers and wrapped lines of text cells drop out this way). Rows before the first and
after the last kept pair are never paired that way.
In a row: with the same count on both sides the numbers are paired by position, unless an in-row alignment
(longest common subsequence, where two or three PDF tokens printed with a narrow gap may stand for one number
written with spaces) finds at least two more equal numbers (a shifted row). With different counts the in-row
alignment is used: equal numbers are paired, and a run of unequal numbers between them is paired by position only
when both runs have the same length; the rest is unmatched.
Columns: every paired token must sit in its cell's column. The column's place on the page is learnt from the
equal numbers in single-column cells of the other rows (at least two other rows); a token whose nearest column is
another one, or that lies outside the span of the column's other tokens, or that is about as near another column
(two label columns at one place on the page: the label's columns do not line up), is not used (unmatched). A cell
in a column with fewer than two other rows is unmatched. This keeps a value that Gemini moved into a neighbouring
column from matching.
Order: some text layers store numbers back to front. Both orders are tried and the one with more equal numbers
(counting only numbers that read differently backwards) is used for the whole table; the other is never used.

Verdict per number cell: "match" (digits and printed form equal), "digits_match" (digits equal, form differs:
both forms kept), "differs" (paired with a token with other digits: the token kept), "unmatched" (with the
reason). Paired cells get the token's box in crop pixels. A table is not checked when it is a scan, its crop was
turned, its page is rotated, the text layer has no digits under the box, or it has no number cell; the result
says why. Glyph codes: when no word under the box is a number token and more than 30% of its characters are
unmapped glyphs ("(cid:20)", the inventory's text_broken share), the reason is GLYPHS; such a text layer gives the
PDF grid digits that are glyph numbers, not printed digits (Umm Al-Qura: "(cid:20)" is the digit 1).

Separator rule (T, 9 Dec; separator_default, used by decide.py for a "digits_match" cell): in a label of
Arabic-Indic digits whose printed form differs from the PDF's only in its separators, each separator that differs
is written ٫ (U+066B) when the PDF token itself holds ٫ at that place, and "," otherwise (the PDF has "." or ",").
Separators that already agree stay. Umm Al-Qura prints a comma-shaped mark between thousands.

Rows of the table (result "layout"; nothing is changed, the caller only flags). Numbers are label rows counted from
1, as the review page shows them. Paired rows (strong or weak) are the anchors.
Mirrored rows: a label row with at least 2 numbers whose numbers are not the same read backwards, that is not an
exact match of its paired PDF row, and whose numbers read right to left are exactly the numbers of one PDF row,
all of them, in the same count: its own paired row, or for an unpaired label row an unpaired PDF row between the
PDF rows of its paired neighbours (taken in order, each PDF row once). They are reported only when there are at
least 2 of them or they are at least half of the label rows that are not an exact forward match; they then count
as anchors for the rest.
Between two anchors: PDF rows with at least 2 different numbers inside the known number columns (see Columns)
that no label row took are "missing" (the label lacks them; reported after the label row of the upper anchor);
label rows with at least 2 numbers, none paired, are "extra" (the PDF text has no such row); both in one gap are
"mixed" (they do not line up). A gap whose label rows hold a number cell that is not checked (spans rows, several
numbers) is left out, since its PDF rows may be the second line of such a cell. The "different numbers" rule
leaves out the unit or item numbers of bilingual heading rows ("10 Kg ... ١٠ كجم"; pilot r3p1: 10 false flags on 6
tables without it). Rows before the first and after the last anchor are never reported. Rows whose pairing is not
certain are not "extra".
"""
from __future__ import annotations

import json
import re
import statistics

from .cells import NUMERIC
from .common import local
from .pdftext import AR_DIGITS, open_page

TOKEN = re.compile(r"^[\d٠-٩۰-۹.,٫٬%٪()+\-–−]+$")
DIGIT = re.compile(r"[0-9٠-٩۰-۹]")
LATIN = "0123456789"
TO_ARABIC = str.maketrans(LATIN, "٠١٢٣٤٥٦٧٨٩")
TO_PERSIAN = str.maketrans(LATIN, "۰۱۲۳۴۵۶۷۸۹")
MIRROR = str.maketrans("()", ")(")
VERDICTS = ("match", "digits_match", "differs", "unmatched")
SEPARATORS = ",.٫٬"
GLYPHS = "text layer is glyph codes (cid)"


def key_of(s: str) -> str:
    return re.sub(r"[^0-9]", "", s.translate(AR_DIGITS))


def form_of(s: str) -> tuple | None:
    """(digits part with its separators, minus, brackets, percent, plus) of a printed number, spaces removed."""
    s = re.sub(r"\s+", "", s.translate(AR_DIGITS)).replace("٪", "%")
    s = re.sub("[–−]", "-", s)
    at = [i for i, ch in enumerate(s) if ch in LATIN]
    if not at:
        return None
    out = s[:at[0]] + s[at[-1] + 1:]
    return s[at[0]:at[-1] + 1], "-" in out, "".join(ch for ch in "()" if ch in out), "%" in out, "+" in out


def backwards(s: str) -> str:
    return s[::-1].translate(MIRROR)


def one_number(text: str) -> bool:
    """False for a cell holding several numbers; "1 250" (groups of three after the first) is one number."""
    parts = text.split()
    if len(parts) < 2:
        return True
    return all(re.fullmatch(r"[0-9٠-٩۰-۹]{3}[^0-9٠-٩۰-۹]*", p) for p in parts[1:]) and \
        bool(re.search(r"[0-9٠-٩۰-۹]{1,3}$", parts[0]))


def as_printed(token: str, label: str) -> str:
    """The PDF token with "." read as ٫ when its digits are Latin and the label's are Arabic-Indic (see the doc)."""
    if re.search("[0-9]", token) and not re.search("[٠-٩۰-۹]", token) and \
            re.search("[٠-٩۰-۹]", label) and not re.search("[0-9]", label):
        return token.replace(".", "٫")
    return token


def written_as(form: tuple, label: str) -> str:
    """A PDF form written the way the label writes numbers: its digit script and its minus and percent marks."""
    core, minus, brackets, pct, plus = form
    if re.search("[٠-٩]", label) and not re.search("[0-9]", label):
        core = core.translate(TO_ARABIC)
    elif re.search("[۰-۹]", label) and not re.search("[0-9]", label):
        core = core.translate(TO_PERSIAN)
    lab = label.strip()
    sign = next((ch for ch in "-–−" if ch in lab), "-")
    s = (sign if minus else "+" if plus else "") + core
    if pct:
        mark = "٪" if "٪" in lab else "%"
        s = mark + s if lab[:1] in "%٪" else s + mark
    if brackets == "(":
        return "(" + s
    if brackets == ")":
        return s + ")"
    return f"({s})" if brackets else s


def separator_default(label: str, pdf: str) -> str | None:
    """The label with T's separator rule for Arabic-Indic numbers (see the doc), or None when it does not apply."""
    if not re.search("[٠-٩]", label) or re.search("[0-9]", label):
        return None
    a, b = form_of(label), form_of(as_printed(pdf, label))
    if not a or not b or a[1:] != b[1:] or len(a[0]) != len(b[0]) or a[0] == b[0]:
        return None
    if any(x != y and not (x in SEPARATORS and y in SEPARATORS) for x, y in zip(a[0], b[0])):
        return None
    raw = form_of(pdf)[0]
    at = [i for i, ch in enumerate(label) if not ch.isspace()]
    first = next(k for k, i in enumerate(at) if DIGIT.match(label[i]))
    out = list(label)
    for k, (x, y) in enumerate(zip(a[0], b[0])):
        if x != y:
            out[at[first + k]] = "٫" if raw[k] == "٫" else ","
    new = "".join(out)
    return new if new != label else None


def read_words(pdf_path: str, page_no: int, box, size) -> tuple[list[dict], str]:
    """Upright words inside a page-pixel box, positions in page pixels; second value is a reason when none."""
    W, H = size
    with open_page(pdf_path, page_no) as pg:
        if (pg.rotation or 0) % 360:
            return [], "rotated page"
        if not pg.chars:
            return [], "no text layer"
        sx, sy = float(pg.width) / W, float(pg.height) / H
        bb = (max(0, box[0] * sx), max(0, box[1] * sy), min(pg.width, box[2] * sx), min(pg.height, box[3] * sy))
        try:
            cut = pg.crop(bb)
            chars = cut.chars
            ws = cut.dedupe_chars().extract_words(keep_blank_chars=False, use_text_flow=False)
        except Exception as e:
            return [], f"text layer unreadable: {str(e)[:80]}"
    out = [{"text": w["text"], "x0": w["x0"] / sx, "x1": w["x1"] / sx, "top": w["top"] / sy,
            "bottom": w["bottom"] / sy} for w in ws if w.get("upright", True)]
    return ([], GLYPHS) if glyph_codes(chars, out) else (out, "")


def glyph_codes(chars: list[dict], words: list[dict]) -> bool:
    """No number token among the words and more than 30% of the characters are unmapped glyphs."""
    cid = sum(ch["text"].startswith("(cid:") for ch in chars)
    return bool(chars) and cid > 0.3 * len(chars) and not tokens_of(words)


def tokens_of(words: list[dict]) -> list[dict]:
    return [w for w in words if TOKEN.match(w["text"]) and DIGIT.search(w["text"])]


def token_rows(tokens: list[dict]) -> list[list[dict]]:
    """Tokens grouped into printed rows by vertical centre (within half a token height of the row's mean),
    each row left to right."""
    if not tokens:
        return []
    h = statistics.median(max(1.0, t["bottom"] - t["top"]) for t in tokens)
    rows: list[list[dict]] = []
    for t in sorted(tokens, key=lambda t: (t["top"] + t["bottom"]) / 2):
        y = (t["top"] + t["bottom"]) / 2
        if rows and abs(statistics.fmean((u["top"] + u["bottom"]) / 2 for u in rows[-1]) - y) < 0.5 * h:
            rows[-1].append(t)
        else:
            rows.append([t])
    return [sorted(r, key=lambda t: t["x0"]) for r in rows]


def label_rows(g: dict) -> tuple[list[tuple[int, list[dict]]], dict]:
    """[(r, number cells in physical left-to-right order)] for rows with at least one, and {(r, c): reason} for
    number cells that are not checked."""
    rtl = g.get("dir") == "rtl"
    n_cols = g.get("n_cols") or max([c["c"] + c.get("cs", 1) for c in g["cells"]], default=0)
    rows: dict[int, list[dict]] = {}
    skipped = {}
    for c in g["cells"]:
        t = c.get("text") or ""
        if not (t.strip() and NUMERIC.match(t) and DIGIT.search(t)):
            continue
        if c.get("rs", 1) > 1:
            skipped[(c["r"], c["c"])] = "cell spans rows"
            continue
        if not one_number(t):
            skipped[(c["r"], c["c"])] = "several numbers in the cell"
            continue
        a = n_cols - c["c"] - c.get("cs", 1) if rtl else c["c"]
        rows.setdefault(c["r"], []).append({"cell": c, "a": a, "b": a + c.get("cs", 1) - 1, "key": key_of(t),
                                            "form": form_of(t)})
    return [(r, sorted(rows[r], key=lambda x: x["a"])) for r in sorted(rows)], skipped


def mergeable(toks: list[dict], j: int, n: int, h: float) -> bool:
    """Tokens j-n+1 .. j printed as one number with spaces: digits only, narrow gaps, groups of three."""
    if j - n + 1 < 0:
        return False
    run = toks[j - n + 1:j + 1]
    if not re.fullmatch(r"[0-9٠-٩۰-۹]{1,3}", run[0]["text"]):
        return False
    return all(re.fullmatch(r"[0-9٠-٩۰-۹]{3}", t["text"]) and t["x0"] - p["x1"] < 0.6 * h
               for p, t in zip(run, run[1:]))


def lcs(lab: list[dict], toks: list[dict], keys: list[str], h: float) -> list[tuple[int, int, int]]:
    """Equal numbers in order: [(label index, first token index, token count)]."""
    n, m = len(lab), len(toks)
    f = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = max(f[i - 1][j], f[i][j - 1])
            for k in (1, 2, 3):
                if j - k < 0 or (k > 1 and not mergeable(toks, j - 1, k, h)):
                    continue
                if "".join(keys[j - k:j]) == lab[i - 1]["key"]:
                    best = max(best, f[i - 1][j - k] + 1)
            f[i][j] = best
    out, i, j = [], n, m
    while i and j:
        hit = None
        for k in (1, 2, 3):
            if j - k >= 0 and (k == 1 or mergeable(toks, j - 1, k, h)) and \
                    "".join(keys[j - k:j]) == lab[i - 1]["key"] and f[i][j] == f[i - 1][j - k] + 1:
                hit = k
                break
        if hit:
            out.append((i - 1, j - hit, hit))
            i, j = i - 1, j - hit
        elif f[i - 1][j] >= f[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def in_row(lab: list[dict], toks: list[dict], keys: list[str], h: float) -> list[tuple[int, int, int]]:
    """Pairs (label index, first token index, token count) of one label row and one PDF row."""
    n, m = len(lab), len(toks)
    anchors = lcs(lab, toks, keys, h)
    if n == m:
        same = sum(lab[i]["key"] == keys[i] for i in range(n))
        if len(anchors) <= same + 1:
            return [(i, i, 1) for i in range(n)]
    out = []
    prev_i, prev_j = -1, -1
    for i, j, k in anchors + [(n, m, 0)]:
        gi, gj = list(range(prev_i + 1, i)), list(range(prev_j + 1, j))
        if gi and len(gi) == len(gj):
            out += [(a, b, 1) for a, b in zip(gi, gj)]
        if k:
            out.append((i, j, k))
        prev_i, prev_j = i, j + k - 1
    return out


def equal_count(lab, toks, keys, pairs) -> int:
    return sum(lab[i]["key"] == "".join(keys[j:j + k]) for i, j, k in pairs)


def align_rows(L: list, P: list, keys: list, h: float) -> tuple[list[tuple[int, int, list]], set]:
    """Monotonic pairing of label rows and PDF rows: [(label row index, PDF row index, in-row pairs)] of the best
    pairing, without the pairs that another pairing of the same score leaves out (their label rows: second value)."""
    n, m = len(L), len(P)
    score = [[0] * m for _ in range(n)]
    pairs = [[None] * m for _ in range(n)]
    reach = [{"".join(row[a:a + k]) for k in (1, 2, 3) for a in range(len(row) - k + 1)} for row in keys]
    for i in range(n):
        want = {x["key"] for x in L[i][1]}
        for j in range(m):
            if not want & reach[j]:
                continue
            pr = in_row(L[i][1], P[j], keys[j], h)
            s = equal_count(L[i][1], P[j], keys[j], pr)
            if s and s >= 0.5 * min(len(L[i][1]), len(P[j])):
                score[i][j], pairs[i][j] = s, pr

    def best(sc):
        f = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                s = sc[i - 1][j - 1]
                f[i][j] = max(f[i - 1][j], f[i][j - 1], f[i - 1][j - 1] + s if s else 0)
        return f

    f = best(score)
    chosen, i, j = [], n, m
    while i and j:
        s = score[i - 1][j - 1]
        if s and f[i][j] == f[i - 1][j - 1] + s:
            chosen.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif f[i - 1][j] >= f[i][j - 1]:
            i -= 1
        else:
            j -= 1
    out, unsure = [], set()
    for a, b in chosen[::-1]:
        s, score[a][b] = score[a][b], 0
        if best(score)[n][m] < f[n][m]:
            out.append((a, b, pairs[a][b]))
        else:
            unsure.add(a)
        score[a][b] = s
    return out, unsure


def hulls(pairs: list[dict]) -> dict[int, tuple[float, float]]:
    """x span of each physical column, from equal numbers in single-column cells of at least two rows."""
    obs: dict[int, list] = {}
    for p in pairs:
        if p["equal"] and p["a"] == p["b"]:
            obs.setdefault(p["a"], []).append(p)
    obs = {k: v for k, v in obs.items() if len({q["row"] for q in v}) >= 2}
    centre = {k: statistics.median(q["xc"] for q in v) for k, v in obs.items()}
    out = {}
    for k, v in obs.items():
        lst = [q for q in v if min(centre, key=lambda c: abs(centre[c] - q["xc"])) == k] or v
        out[k] = (min(q["x0"] for q in lst), max(q["x1"] for q in lst))
    return out


def crop_box(tok_list: list[dict], table_box, scale: float) -> list[float]:
    x0, y0 = min(t["x0"] for t in tok_list), min(t["top"] for t in tok_list)
    x1, y1 = max(t["x1"] for t in tok_list), max(t["bottom"] for t in tok_list)
    return [round((x0 - table_box[0]) * scale, 1), round((y0 - table_box[1]) * scale, 1),
            round((x1 - table_box[0]) * scale, 1), round((y1 - table_box[1]) * scale, 1)]


def column_ok(pairs: list[dict], h: float) -> None:
    """Marks pairs whose token is not in the cell's column (learnt from the equal numbers of other rows)."""
    obs: dict[int, list] = {}
    for p in pairs:
        if p["equal"] and p["a"] == p["b"]:
            obs.setdefault(p["a"], []).append(p)
    for p in pairs:
        known = {}
        for col, lst in obs.items():
            other = [q for q in lst if q["row"] != p["row"]]
            if len({q["row"] for q in other}) >= 2:
                known[col] = other
        cols = [k for k in range(p["a"], p["b"] + 1) if k in known]
        if not cols:
            p["why"] = "column not known from two other rows"
            continue
        centre = {k: statistics.median(q["xc"] for q in v) for k, v in known.items()}
        near = sorted(centre, key=lambda k: abs(centre[k] - p["xc"]))
        if near[0] not in cols:
            p["why"] = "token sits in another column"
            continue
        rival = next((k for k in near[1:] if k not in cols), None)
        if rival is not None and abs(centre[rival] - p["xc"]) - abs(centre[near[0]] - p["xc"]) < 0.5 * h:
            p["why"] = "two columns at this place"
            continue
        inside = False
        for k in cols:
            lst = [q for q in known[k] if min(centre, key=lambda c: abs(centre[c] - q["xc"])) == k] or known[k]
            if min(q["x0"] for q in lst) - 0.5 * h <= p["xc"] <= max(q["x1"] for q in lst) + 0.5 * h:
                inside = True
        if not inside:
            p["why"] = "token outside its column"


def run_order(L: list, P: list, rev: bool, h: float) -> dict:
    texts = [[backwards(t["text"]) if rev else t["text"] for t in row] for row in P]
    keys = [[key_of(x) for x in row] for row in texts]
    strong, unsure = align_rows(L, P, keys, h)
    pairs, rows = [], []

    def add(i, j, idx, inner, is_strong):
        rows.append((i, j, is_strong))
        for a, b, k in inner:
            lab = L[i][1][a]
            toks = [P[j][x] for x in idx[b:b + k]]
            text = " ".join(texts[j][x] for x in idx[b:b + k])
            x0, x1 = min(t["x0"] for t in toks), max(t["x1"] for t in toks)
            pairs.append({"cell": lab["cell"], "a": lab["a"], "b": lab["b"], "row": i, "pdf_row": j, "toks": toks,
                          "text": text, "xc": (x0 + x1) / 2, "x0": x0, "x1": x1, "equal": lab["key"] == key_of(text),
                          "lab": lab, "strong": is_strong, "why": ""})

    for i, j, inner in strong:
        add(i, j, list(range(len(P[j]))), inner, True)
    span = hulls(pairs)
    for (a0, b0, _), (a1, b1, _) in zip(strong, strong[1:]):
        gi = list(range(a0 + 1, a1))
        gj = []
        for j in range(b0 + 1, b1):
            idx = [x for x, t in enumerate(P[j]) if any(lo - 0.5 * h <= (t["x0"] + t["x1"]) / 2 <= hi + 0.5 * h
                                                        for lo, hi in span.values())]
            if idx:
                gj.append((j, idx))
        if gi and len(gi) == len(gj) and all(len(L[a][1]) == len(idx) for a, (_, idx) in zip(gi, gj)):
            for a, (j, idx) in zip(gi, gj):
                add(a, j, idx, [(k, k, 1) for k in range(len(idx))], False)
    column_ok(pairs, h)
    tell = sum(1 for p in pairs if p["equal"] and not p["why"] and len(set(p["lab"]["key"])) > 1
               and p["lab"]["key"] != p["lab"]["key"][::-1])
    return {"rows": sorted(rows), "pairs": pairs, "tell": tell, "unsure": unsure}


def check(g: dict, tokens: list[dict], table_box=(0, 0), scale: float = 1.0) -> dict:
    """Verdicts for the number cells of grid g against PDF number tokens (page pixels). See the module doc."""
    L, skipped = label_rows(g)
    n_cells = sum(len(r[1]) for r in L) + len(skipped)
    if not n_cells:
        return {"ran": False, "reason": "no number cells", "cells": {}, "counts": {}}
    if not tokens:
        return {"ran": False, "reason": "no digits in the text layer under the box", "cells": {}, "counts": {}}
    P = token_rows(tokens)
    h = statistics.median(max(1.0, t["bottom"] - t["top"]) for t in tokens)
    fwd, bwd = run_order(L, P, False, h), run_order(L, P, True, h)
    rev = bwd["tell"] > fwd["tell"]
    res = bwd if rev else fwd
    cells: dict[tuple, dict] = {}
    for (r, c), why in skipped.items():
        cells[(r, c)] = {"verdict": "unmatched", "why": why}
    for i, (_, row) in enumerate(L):
        for lab in row:
            cells[(lab["cell"]["r"], lab["cell"]["c"])] = {
                "verdict": "unmatched", "why": "row pairing not certain" if i in res["unsure"] else "row not found"}
    for p in res["pairs"]:
        key = (p["cell"]["r"], p["cell"]["c"])
        if p["why"]:
            cells[key] = {"verdict": "unmatched", "why": p["why"], "pdf": p["text"]}
            continue
        pf = form_of(as_printed(p["text"], p["cell"]["text"]))
        if not p["equal"]:
            v = "differs"
        elif pf == p["lab"]["form"]:
            v = "match"
        else:
            v = "digits_match"
        cells[key] = {"verdict": v, "pdf": p["text"], "pdf_form": written_as(pf, p["cell"]["text"]),
                      "box": crop_box(p["toks"], table_box, scale), "row": p["pdf_row"],
                      "strong": p["strong"]}
    paired_rows = [j for _, j, _ in res["rows"]]
    left = [j for j in range(min(paired_rows, default=0), max(paired_rows, default=-1) + 1) if j not in paired_rows]
    counts = {v: sum(1 for x in cells.values() if x["verdict"] == v) for v in VERDICTS}
    counts.update(number_cells=n_cells, label_rows=len(L), pdf_rows=len(P),
                  rows_paired=sum(1 for x in res["rows"] if x[2]),
                  rows_paired_weak=sum(1 for x in res["rows"] if not x[2]),
                  pdf_rows_left=len(left))
    return {"ran": True, "reason": "", "order": "backwards" if rev else "forwards", "cells": cells,
            "counts": counts, "pdf_rows_left": [" ".join(t["text"] for t in P[j]) for j in left],
            "layout": row_layout(L, P, res, rev, h, skipped)}


def row_layout(L: list, P: list, res: dict, rev: bool, h: float, skipped: dict) -> dict:
    """Mirrored, missing, extra and mixed rows of a checked table (see the module doc)."""
    keys = [[key_of(backwards(t["text"]) if rev else t["text"]) for t in row] for row in P]
    lab = [[x["key"] for x in row] for _, row in L]
    pairs = {i: j for i, j, _ in res["rows"]}
    used = set(pairs.values())
    not_exact, mirrored, last = [], [], -1
    for i, k in enumerate(lab):
        if i in pairs and keys[pairs[i]] == k:
            continue
        not_exact.append(i)
        if len(k) < 2 or k == k[::-1]:
            continue
        if i in pairs:
            js = [pairs[i]]
        else:
            lo = max([pairs[a] for a in pairs if a < i], default=-1)
            hi = min([pairs[a] for a in pairs if a > i], default=len(P))
            js = [j for j in range(lo + 1, hi) if j not in used]
        j = next((j for j in js if j > last and keys[j] == k[::-1]), None)
        if j is not None:
            mirrored.append((i, j))
            used.add(j)
            last = j
    if not (len(mirrored) >= 2 or (mirrored and len(mirrored) >= 0.5 * len(not_exact))):
        mirrored = []
    anchors = sorted({**pairs, **dict(mirrored)}.items())
    span = hulls(res["pairs"])
    skipped_rows = {r for r, _ in skipped}
    missing, extra, mixed = [], [], []
    for (i0, j0), (i1, j1) in zip(anchors, anchors[1:]):
        if any(L[i0][0] < r < L[i1][0] for r in skipped_rows):
            continue
        gi = [i for i in range(i0 + 1, i1) if i not in res["unsure"] and len(lab[i]) >= 2]
        gj = [j for j in range(j0 + 1, j1) if j not in used and
              len({keys[j][x] for x, t in enumerate(P[j]) if any(lo - 0.5 * h <= (t["x0"] + t["x1"]) / 2 <= hi + 0.5 * h
                                                                 for lo, hi in span.values())}) >= 2]
        after = L[i0][0] + 1
        texts = [" ".join(t["text"] for t in P[j]) for j in gj]
        if gj and not gi:
            missing.append({"after": after, "rows": texts})
        elif gi and not gj:
            extra += [L[i][0] + 1 for i in gi]
        elif gi and gj:
            mixed.append({"after": after, "label_rows": [L[i][0] + 1 for i in gi], "rows": texts})
    return {"mirrored": [L[i][0] + 1 for i, _ in mirrored], "missing": missing, "extra": extra, "mixed": mixed}


def text_layer(db, t) -> tuple[list[dict] | None, str]:
    """(words under the table box, "") or (None, why the row check cannot run) for one table of a batch."""
    p = db.page(t["page"])
    rec = json.loads(p["rec"])
    if rec.get("scan"):
        return None, "scan"
    if t["rotation"]:
        return None, "crop turned"
    try:
        words, why = read_words(str(local(rec["pdf"])), rec["page"], json.loads(t["box"]), json.loads(p["size"]))
    except Exception as e:
        return None, f"error: {str(e)[:120]}"
    return (None, why) if why else (words, "")


def check_table(db, t, g: dict, layer: tuple | None = None) -> dict:
    """check() for one table of a batch: reads the page row and the PDF (or takes text_layer's answer), or says
    why the check did not run."""
    words, why = layer or text_layer(db, t)
    if why:
        return {"ran": False, "reason": why, "cells": {}, "counts": {}}
    return check(g, tokens_of(words), json.loads(t["box"]), t["scale"] or 1.0)
