"""Checks an R3 export folder the way the data request says the receiver will (DATA_REQUEST v6.2, 1.7 item 1),
plus our own checks, and counts it against the R3 quantities.

  python -m ocrsaai.tables.r3_check <dir>

Per row: the line parses as JSON; every required field of 1.5 is present and not empty (checked_by may be null only
on train rows); id starts with "R3_" and is unique; the image file exists inside the folder and opens; text is
exactly one table that r3_format.from_html reads with no problem (dir rtl or ltr, only the allowed tags and
attributes, every row the same width after spans, no overlapping cells); tables has one entry, its dir equals the
HTML's, row_header and totals_row are true or false; labeller differs from checked_by; split is train or eval and is
the side the seed rule gives the row's group (r3_export.draw: the registry DATA_ROOT/tables/r3/splits.json only ever
records that draw, so the draw is the registered side and the folder alone is enough to check it); no cell or
caption breaks the R3 label rules (r3_format.rule_breaks: tatweel, a percent sign before its number); styled, when
present, is a list of strings; label_method and capture are values the request lists; languages, when present, is a
list; conditions, when present, is a list of strings, and it is required (may be empty) on a phone_photo row; any
"<img" is a figure tag of the pattern in 1.1. Over all rows: no group on both sides of the split, no two rows with
the same image bytes. The same table must not be on both sides of the split either (the receiver runs near-duplicate
checks): two rows with the same text, or the same content key (r3_pick.content_key on the label's cell words: the
sorted number tokens when there are 8 or more, else with the Arabic and Latin letter counts when there are 40
letters or more, else no key), or near-duplicate images (dHash within 4 bits) are an error when their splits differ
and a warning when they are on the same side. So are near repeats (the same table in another edition, most numbers
the same): the rule of r3_pick (module doc, Near repeats) on the label, its number rows being the HTML rows, each
the number tokens of its cells in column order. Two rows are a near repeat when both labels have at least 20 number
pairs and the shared pairs are at least --near-share (default r3_pick's 0.4) of the larger label's pairs; pairs
already reported as the same text or the same key are not reported again. Rows of one printed table (the same
page_image and table_box_in_page: the digital crop, its phone photos and their augmented copies) are the same table
on purpose and are not compared with each other.

Machine-confirmed rows (label_method model+machine_check, r3_export.MACHINE_METHOD; T's decision of 10 Dec 2026):
the request does not list that value and wants a second person on every eval row, so these rows are not failed for
it but counted apart, with a warning that names both points (T to agree them with the requester). Such a row must
carry machine_checks, a non-empty list of strings, and may have checked_by null on the eval side. The report then
counts person-checked and machine-confirmed rows separately for train and eval; without such rows it is as before.

Augmented rows (augmented: true, from r3_export --augmented) are checked like every row, and also: their source
row (augmented_from) is in the folder with the same text and group, they are train, they have the augment record,
and they are phone_photo only when their source is. They are counted on their own line and left out of every quota
count below.

The quota part counts the rows against R3 (b) and (d): total, left to right, eval with a second checker, spans or
several header rows, row-header column, totals row, styled, capture mix, tables per source, groups per split.
Spans and header rows are read from the HTML, row_header and totals_row from the tables field, styled tables (a
row whose styled list is not empty) from the styled field the export writes from the review page's tick.

Full-page rows (doc_type table_page, r3_pagerow.py): text is the page Markdown with 0 to n tables. Each
<table>...</table> in it is read and checked as above and must stand as a block of its own (a blank line before and
after); tables has one entry per HTML table, in the same order, each dir equal to its table's; table_details, when
present, has the same length. Outside the tables: no [[TABLE n]] or [[FIGURE n]] mark left, no Markdown pipe table, no
HTML tag but figure tags, each figure tag alone on its line, no tatweel next to a letter and no percent sign before
its number (the rules the export applies). When the folder has figure_text.jsonl (the export's PDF text-layer
evidence), a token the text layer has only inside a figure box (a number of two or more digits or a Latin word) must
not appear in the text outside the tables. Counting is per table: every quota line counts tables, a page with 3
tables counting 3; eval with a second checker, styled, person or machine come from table_details on page rows. The
near-duplicate and split checks compare tables one by one across rows (a table of a page row is named
<row id>#<n>); two tables of the same row are not compared with each other. The same-image check stays per row;
the dHash check is per table on page rows, on the table cut from the page image at its table_details box_in_page (a
dHash of a whole page sees mostly the page template: on the real batches it matched different GASTAT pages of one
layout). Two tables of page rows whose crops look alike are the same table only when their numbers repeat too (T, 10
Dec: tables of one template with other numbers are not repeats): repeat_share, the longest run of equal number cells
in reading order (digits compared, not necessarily next to each other) over the larger table's number cells, must be
at least REPEAT_SHARE (0.5); a table with fewer than 4 number cells is compared on its non-empty cell texts the same
way. On the real batches (10 Dec, 188 tables) look-alike pairs of other numbers share at most 43% and true repeats
94% or more. Pairs left out this way are counted in the report. Table-crop rows keep the image rule alone.

Prints the report, writes <dir>/check_report.md, exits 1 when any row fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from . import pdfnumbers, r3_format
from .r3_export import MACHINE_METHOD, REHEARSAL, dhash, draw
from .r3_pick import DEFAULTS, Near, content_key, number_pairs, number_rows

REQUIRED = ["id", "image", "text", "language", "source", "licence", "labeller", "checked_by", "label_method",
            "group", "split", "capture", "doc_type", "tables"]
METHODS = {"person", "pdf_text_layer+person_order", "renderer", "model+person"}
CAPTURES = {"digital", "scan", "phone_photo"}
FIGURE = re.compile(r'<img src="images/bbox_(\d+)_(\d+)_(\d+)_(\d+)\.jpg" />')
PAGE = "table_page"
REPEAT_SHARE = 0.5
MIN_NUMBER_CELLS = 4
QUOTA = {"total": (800, 2000), "ltr": (320, 800), "eval": (200, 500), "spans": (240, 600), "styled": (150, 500)}


def figure_ok(text: str) -> bool:
    for m in re.finditer(r"<img\b[^>]*>?", text):
        f = FIGURE.fullmatch(m.group(0))
        if not f:
            return False
        x0, y0, x1, y1 = map(int, f.groups())
        if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
            return False
    return True


def page_text(text: str, figures: dict | None = None) -> tuple[list[str], list[dict]]:
    """Problems of a page row's text and the grids of its tables in text order (see the doc)."""
    from .r3_pagerow import FIGURE_TAG, TABLE_HTML, outside_tables, tokens
    from .r3_pagetext import HTML_TAG, MARK, PIPE_ROW, PIPE_RULE
    bad, grids = [], []
    for i, m in enumerate(TABLE_HTML.finditer(text), 1):
        g = r3_format.from_html(m.group(0))
        bad += [f"table {i}: html: {p}" for p in g["problems"]]
        if g["dir"] not in ("rtl", "ltr"):
            bad.append(f"table {i}: dir is not rtl or ltr")
        bad += [f"table {i}: {b}" for b in r3_format.rule_breaks(g)]
        before, after = text[:m.start()], text[m.end():]
        if (before and not before.endswith("\n\n")) or (after and not after.startswith("\n\n")):
            bad.append(f"table {i} is not a block of its own")
        grids.append(g)
    rest = TABLE_HTML.sub("", text)
    if "<table" in rest or "</table>" in rest:
        bad.append("a table tag outside a whole table")
    if MARK.search(rest):
        bad.append("a [[TABLE n]] or [[FIGURE n]] mark is left in the text")
    lines = rest.splitlines()
    if any(PIPE_RULE.match(a) and PIPE_ROW.match(b) for a, b in zip(lines, lines[1:])) or \
            any(PIPE_ROW.match(a) and PIPE_RULE.match(b) for a, b in zip(lines, lines[1:])):
        bad.append("Markdown table in the text")
    other = [m.group(0) for m in HTML_TAG.finditer(rest) if not m.group(0).lower().startswith("<img")]
    if other:
        bad.append(f"HTML tag outside the tables: {other[0][:40]}")
    if any("<img" in ln and not FIGURE_TAG.fullmatch(ln.strip()) for ln in lines):
        bad.append("a figure tag is not alone on its line")
    plain = outside_tables(text)
    if r3_format.STRETCH.search(plain):
        bad.append("tatweel in the text outside the tables")
    m = r3_format.PERCENT_FIRST.search(plain)
    if m:
        bad.append(f"percent sign before the number in the text: {m.group(0).strip()}")
    if figures and figures.get("layer") == "ok":
        mine = tokens(plain)
        for f in figures.get("figures") or []:
            hit = sorted(mine & set(f.get("only") or []))
            if hit:
                bad.append(f"text from inside the figure at {f.get('box')}: {', '.join(hit[:5])}")
    return bad, grids


def check_row(r: dict, root: Path, figures: dict | None = None) -> tuple[list[str], dict | list | None]:
    """Problems of one row, and the grid of its table (a list of grids, in text order, for a page row)."""
    bad = []
    page = r.get("doc_type") == PAGE
    machine = r.get("label_method") == MACHINE_METHOD
    for k in REQUIRED:
        if k not in r:
            bad.append(f"field {k} is missing")
        elif k == "checked_by":
            if r[k] is None and r.get("split") != "train" and not machine:
                bad.append("checked_by is null on an eval row")
            elif r[k] is not None and (not isinstance(r[k], str) or not r[k].strip()):
                bad.append("checked_by is empty")
        elif r[k] is None or (isinstance(r[k], (str, list)) and not (r[k].strip() if isinstance(r[k], str) else r[k])):
            bad.append(f"field {k} is empty")
    rid = r.get("id")
    if not (isinstance(rid, str) and rid.startswith("R3_")):
        bad.append('id does not start with "R3_"')
    img = r.get("image")
    if isinstance(img, str) and img:
        p = (root / img).resolve()
        if root.resolve() not in p.parents:
            bad.append("image path leaves the folder")
        elif not p.exists():
            bad.append("image file is missing")
        elif cv2.imread(str(p)) is None:
            bad.append("image file does not open")
    g = None
    text = r.get("text")
    if isinstance(text, str) and text:
        if "<img" in text and not figure_ok(text):
            bad.append("an <img> tag does not match the figure pattern")
        if page:
            more, g = page_text(text, figures)
            bad += more
        else:
            t = text.strip()
            if not (t.startswith("<table") and t.endswith("</table>")):
                bad.append("text is not exactly one table")
            g = r3_format.from_html(text)
            bad += [f"html: {p}" for p in g["problems"]]
            if g["dir"] not in ("rtl", "ltr"):
                bad.append("dir is not rtl or ltr")
            bad += r3_format.rule_breaks(g)
    tabs = r.get("tables")
    if page:
        bad += page_tables(r, g)
    elif tabs is not None:
        if not isinstance(tabs, list) or len(tabs) != 1 or not isinstance(tabs[0], dict):
            bad.append("tables does not have exactly one entry")
        else:
            m = tabs[0]
            if g is not None and m.get("dir") != g["dir"]:
                bad.append(f"tables dir {m.get('dir')} differs from the HTML dir {g['dir']}")
            for k in ("row_header", "totals_row"):
                if not isinstance(m.get(k), bool):
                    bad.append(f"tables {k} is not true or false")
    if r.get("labeller") is not None and r.get("labeller") == r.get("checked_by"):
        bad.append("labeller and checked_by are the same")
    if "split" in r and r["split"] not in ("train", "eval"):
        bad.append(f"split {r['split']!r} is not train or eval")
    elif "split" in r and isinstance(r.get("group"), str) and r["group"] and r["split"] != draw(r["group"]):
        bad.append(f"split {r['split']} is not the side the seed rule gives group {r['group']} ({draw(r['group'])})")
    if "styled" in r and not (isinstance(r["styled"], list) and all(isinstance(x, str) for x in r["styled"])):
        bad.append("styled is not a list of strings")
    if "label_method" in r and r["label_method"] not in METHODS and not machine:
        bad.append(f"label_method {r['label_method']!r} is not one the request lists")
    mc = r.get("machine_checks")
    if machine and not (isinstance(mc, list) and mc and all(isinstance(x, str) and x for x in mc)):
        bad.append("machine_checks is missing or empty on a machine-confirmed row")
    if "capture" in r and r["capture"] not in CAPTURES:
        bad.append(f"capture {r['capture']!r} is not one the request lists")
    if "languages" in r and not (isinstance(r["languages"], list) and all(isinstance(x, str) for x in r["languages"])):
        bad.append("languages is not a list of codes")
    cond = r.get("conditions")
    if "conditions" in r and not (isinstance(cond, list) and all(isinstance(x, str) for x in cond)):
        bad.append("conditions is not a list of strings")
    elif r.get("capture") == "phone_photo" and "conditions" not in r:
        bad.append("conditions is missing on a phone_photo row")
    return bad, g


def page_tables(r: dict, grids: list | None) -> list[str]:
    bad = []
    tabs, det = r.get("tables"), r.get("table_details")
    if not isinstance(tabs, list) or not all(isinstance(m, dict) for m in tabs):
        return ["tables is not a list of entries"]
    if grids is not None and len(tabs) != len(grids):
        bad.append(f"tables has {len(tabs)} entries for {len(grids)} HTML tables")
    for i, m in enumerate(tabs, 1):
        if grids is not None and i <= len(grids) and m.get("dir") != grids[i - 1]["dir"]:
            bad.append(f"tables entry {i}: dir {m.get('dir')} differs from the HTML dir {grids[i - 1]['dir']}")
        for k in ("row_header", "totals_row"):
            if not isinstance(m.get(k), bool):
                bad.append(f"tables entry {i}: {k} is not true or false")
    if det is not None:
        if not isinstance(det, list) or len(det) != len(tabs) or not all(isinstance(x, dict) for x in det):
            bad.append("table_details does not have one entry per table")
        elif not all(isinstance(x.get("styled", []), list) and all(isinstance(s, str) for s in x.get("styled", []))
                     for x in det):
            bad.append("table_details styled is not a list of strings")
    return bad


def label_key(text: str) -> str | None:
    """The content key of a row's label: its cell texts split into words."""
    g = r3_format.from_html(text or "")
    return content_key([{"text": w} for c in g["cells"] for w in (c.get("text") or "").split()])["key"]


def label_pairs(text: str) -> set[str]:
    """The number pairs of a row's label: per HTML row, the number tokens of its cells in column order."""
    g = r3_format.from_html(text or "")
    rows: dict[int, list] = defaultdict(list)
    for c in sorted(g["cells"], key=lambda c: (c["r"], c["c"])):
        rows[c["r"]] += [w["text"] for w in pdfnumbers.tokens_of([{"text": w} for w in (c.get("text") or "").split()])]
    return number_pairs(number_rows(list(rows.values())))


def lcs_len(a: list, b: list) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def cell_items(text: str) -> tuple[list[str], list[str]]:
    """The number cells of a table label (digits of each, Latin) and its non-empty cell texts (normalised), both in
    reading order (row by row, columns in order)."""
    from .pdftext import NUM, digits_key
    cells = sorted(r3_format.from_html(text or "")["cells"], key=lambda c: (c["r"], c["c"]))
    nums = [digits_key(c["text"]) for c in cells if NUM.search(c.get("text") or "") and digits_key(c["text"])]
    words = [" ".join(str(c.get("text") or "").split()) for c in cells if str(c.get("text") or "").strip()]
    return nums, words


def repeat_share(a: str, b: str) -> float:
    """How much of two table labels repeats: the longest run of equal number cells in reading order (not
    necessarily next to each other) over the larger table's number cells; with fewer than MIN_NUMBER_CELLS number
    cells in either table, the same over their non-empty cell texts."""
    (na, wa), (nb, wb) = cell_items(a), cell_items(b)
    x, y = (na, nb) if min(len(na), len(nb)) >= MIN_NUMBER_CELLS else (wa, wb)
    return lcs_len(x, y) / max(len(x), len(y)) if x and y else 0.0


def twins(rows: list[dict], dh: dict, near_share: float | None = DEFAULTS["near_share"],
          owner: dict | None = None, image_sides: dict | None = None, alike: list | None = None
          ) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Pairs of rows that hold the same table: (id, other id, how) for pairs on different sides of the split, and
    warnings for pairs on the same side. rows may be one entry per table (owner: entry id -> row id; two entries of
    one row are not compared); dh is keyed like rows, or by row id with image_sides giving those rows' sides. Copies
    of one printed table are one family and not reported: rows with the same page_image and table_box_in_page (the
    digital crop, its phone photos and their augmented copies), else an augmented row and its source row."""
    by_text, by_key = defaultdict(list), defaultdict(list)
    side = {**(image_sides or {}), **{str(r.get("id")): r.get("split") for r in rows}}
    owner = owner or {}
    for r in rows:
        rid = str(r.get("id"))
        if isinstance(r.get("text"), str) and r["text"]:
            by_text[r["text"]].append(rid)
            k = label_key(r["text"])
            if k:
                by_key[k].append(rid)
    pairs = set()
    for how, groups in (("the same text", by_text.values()), ("the same numbers (content key)", by_key.values())):
        for ids in groups:
            for i, x in enumerate(ids):
                for y in ids[i + 1:]:
                    pairs.add((x, y, how))
    if near_share:
        near, done = Near(near_share), {frozenset(p[:2]) for p in pairs}
        for r in rows:
            rid = str(r.get("id"))
            if isinstance(r.get("text"), str) and r["text"]:
                mine = label_pairs(r["text"])
                for share, other, _ in near.match(mine):
                    if frozenset((other, rid)) not in done:
                        pairs.add((other, rid, f"most of the numbers ({share:.0%} of the number pairs)"))
                near.add(mine, rid, None)
    keys = sorted(dh)
    texts = {str(r.get("id")): r.get("text") for r in rows}
    for i, x in enumerate(keys):
        for y in keys[i + 1:]:
            if bin(dh[x] ^ dh[y]).count("1") <= 4:
                if x in owner and y in owner and owner[x] != owner[y]:
                    share = repeat_share(texts.get(x), texts.get(y))
                    if share < REPEAT_SHARE:
                        if alike is not None:
                            alike.append((x, y, share))
                        continue
                    pairs.add((x, y, f"images that look alike (dHash) and {share:.0%} of the number cells repeat"))
                else:
                    pairs.add((x, y, "images that look alike (dHash)"))
    fam = {str(r.get("id")): f"{r['page_image']}|{json.dumps(r['table_box_in_page'])}"
           if r.get("page_image") and r.get("table_box_in_page") is not None
           else str(r.get("augmented_from") or r.get("id")) for r in rows}
    pairs = {p for p in pairs if fam.get(p[0], p[0]) != fam.get(p[1], p[1])}
    bad, warn = [], []
    for x, y, how in sorted(pairs):
        if owner.get(x, x) == owner.get(y, y):
            continue
        if side.get(x) != side.get(y):
            bad.append((x, y, how))
        else:
            warn.append(f"{x} and {y} have {how}, both {side.get(x)}")
    return bad, warn


def line(name: str, n: int, total: int | None, minimum, target) -> str:
    share = f"{100 * n / total:.1f}%" if total else ""
    return f"| {name} | {n} | {share} | {minimum} | {target} |"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--near-share", type=float, default=DEFAULTS["near_share"],
                    help="near repeats: share of number pairs (0 turns the rule off)")
    a = ap.parse_args()
    root = Path(a.dir)
    fails: dict[str, list[str]] = defaultdict(list)
    rows, grids, ids = [], {}, Counter()
    figures = {}
    if (root / "figure_text.jsonl").is_file():
        for x in open(root / "figure_text.jsonl", encoding="utf-8"):
            if x.strip():
                f = json.loads(x)
                figures[str(f.get("id"))] = f
    for i, raw in enumerate(open(root / "r3_tables.jsonl", encoding="utf-8"), 1):
        if not raw.strip():
            continue
        try:
            r = json.loads(raw)
        except json.JSONDecodeError as e:
            fails[f"line {i}"].append(f"not JSON: {e}")
            continue
        key = str(r.get("id") or f"line {i}")
        ids[key] += 1
        bad, g = check_row(r, root, figures.get(key))
        fails[key] += bad
        rows.append(r)
        grids[key] = g
    for k, n in ids.items():
        if n > 1:
            fails[k].append(f"id used {n} times")
    sides = defaultdict(set)
    for r in rows:
        sides[r.get("group")].add(r.get("split"))
    for r in rows:
        if len(sides[r.get("group")]) > 1:
            fails[str(r.get("id"))].append(f"group {r.get('group')} is on both sides of the split")
    by_id = {str(r.get("id")): r for r in rows}
    for r in rows:
        if r.get("augmented") is True:
            k, src = str(r.get("id")), by_id.get(str(r.get("augmented_from")))
            if src is None:
                fails[k].append(f"augmented row whose source row {r.get('augmented_from')} is not in the folder")
            elif src.get("text") != r.get("text") or src.get("group") != r.get("group"):
                fails[k].append("augmented row whose label or group differs from its source row")
            if r.get("split") != "train":
                fails[k].append("augmented row not on the train side")
            if not isinstance(r.get("augment"), dict):
                fails[k].append("augmented row without its augment record")
            if r.get("capture") == "phone_photo" and (src or {}).get("capture") != "phone_photo":
                fails[k].append("augmented copy of a digital or scanned table marked phone_photo")
    sha, dh = defaultdict(list), {}
    for r in rows:
        p = root / str(r.get("image"))
        if p.is_file():
            sha[hashlib.sha256(p.read_bytes()).hexdigest()].append(str(r["id"]))
            im = cv2.imread(str(p))
            if im is not None and r.get("doc_type") == PAGE:
                for i, d in enumerate(r.get("table_details") or [], 1):
                    b = d.get("box_in_page") if isinstance(d, dict) else None
                    if isinstance(b, list) and len(b) == 4:
                        x0, y0, x1, y1 = (max(0, int(v)) for v in b)
                        if im[y0:y1, x0:x1].size:
                            dh[f"{r['id']}#{i}"] = int(dhash(im[y0:y1, x0:x1]), 16)
            elif im is not None:
                dh[str(r["id"])] = int(dhash(im), 16)
    for same in sha.values():
        if len(same) > 1:
            for k in same:
                fails[k].append(f"same image as {', '.join(x for x in same if x != k)}")
    from .r3_pagerow import TABLE_HTML
    per_table, owner = [], {}
    for r in rows:
        if r.get("doc_type") == PAGE and isinstance(r.get("text"), str):
            for i, m in enumerate(TABLE_HTML.finditer(r["text"]), 1):
                tid = f"{r.get('id')}#{i}"
                owner[tid] = str(r.get("id"))
                per_table.append({"id": tid, "text": m.group(0), "split": r.get("split")})
        else:
            per_table.append(r)
    alike: list = []
    bad, warn = twins(per_table, dh, a.near_share, owner, {str(r.get("id")): r.get("split") for r in rows}, alike)
    for x, y, how in bad:
        fails[owner.get(x, x)].append(f"{how} as {y}, which is on the other side of the split")
        fails[owner.get(y, y)].append(f"{how} as {x}, which is on the other side of the split")
    failed = {k: v for k, v in fails.items() if v}

    aug = [r for r in rows if r.get("augmented") is True]
    rows = [r for r in rows if r.get("augmented") is not True]
    units = []
    for r in rows:
        g = grids.get(str(r.get("id")))
        tabs = r.get("tables") if isinstance(r.get("tables"), list) else []
        if r.get("doc_type") == PAGE:
            det = r.get("table_details") if isinstance(r.get("table_details"), list) else []
            for i, gi in enumerate(g or []):
                e = tabs[i] if i < len(tabs) and isinstance(tabs[i], dict) else {}
                d = det[i] if i < len(det) and isinstance(det[i], dict) else {}
                units.append({"row": r, "grid": gi, "entry": e, "styled": d.get("styled"),
                              "checked_by": d.get("checked_by"), "method": d.get("label_method")})
        else:
            units.append({"row": r, "grid": g, "entry": tabs[0] if tabs and isinstance(tabs[0], dict) else {},
                          "styled": r.get("styled"), "checked_by": r.get("checked_by"),
                          "method": r.get("label_method")})
    n = len(units)
    meta = [r3_format.table_meta(u["grid"]) for u in units if u["grid"]]
    ltr = sum(1 for u in units if u["grid"] and u["grid"]["dir"] == "ltr")
    ev = [u for u in units if u["row"].get("split") == "eval"]
    ev_checked = sum(1 for u in ev if u["checked_by"])
    spans = sum(1 for m in meta if m["has_spans"] or m["header_rows"] >= 2)
    rowh = sum(1 for u in units if u["entry"].get("row_header") is True)
    tot = sum(1 for u in units if u["entry"].get("totals_row") is True)
    styled = sum(1 for u in units if isinstance(u["styled"], list) and u["styled"])
    cap = Counter(u["row"].get("capture") for u in units)
    src = Counter(str(u["row"].get("group", "")).split(":")[0] for u in units)
    pages = [r for r in rows if r.get("doc_type") == PAGE]
    groups = defaultdict(set)
    for r in rows:
        groups[r.get("split")].add(r.get("group"))
    n_groups = len({r.get("group") for r in rows})
    first = (root / "export_report.md").read_text().splitlines()[:1] if (root / "export_report.md").exists() else []
    rep = [REHEARSAL, ""] if first == [REHEARSAL] else []
    rep += [f"# R3 check: {root}", "", f"Rows: {len(rows) + len(aug)}. Rows that fail: {len(failed)}.", ""]
    if pages:
        rep += [f"Full-page rows: {len(pages)}, holding {sum(len(grids.get(str(r.get('id'))) or []) for r in pages)} "
                f"tables; table-crop rows: {len(rows) - len(pages)}. Every count below is per table: {n} tables.", ""]
    if failed:
        rep += ["## Failing rows", ""] + [f"- {k}: {'; '.join(v)}" for k, v in sorted(failed.items())] + [""]
    machine = [r for r in rows if r.get("label_method") == MACHINE_METHOD]
    if machine:
        m_ev = sum(1 for r in machine if r.get("split") == "eval")
        warn = [f"{len(machine)} rows have label_method {MACHINE_METHOD}, which the request does not list (1.5: a "
                f"model label without a person check is not accepted); {m_ev} of them are eval rows with no person "
                "(1.6 wants two)"] + warn
    if warn:
        rep += ["## Warnings", ""] + [f"- {w}" for w in warn] + [""]
    if machine:
        person = [r for r in rows if r.get("label_method") != MACHINE_METHOD]
        rep += ["## Who checked the rows", "", "| Rows | Train | Eval | All |", "|---|---|---|---|"]
        for name, rs in (("Person-checked", person), ("Machine-confirmed, no person", machine)):
            sp = Counter(r.get("split") for r in rs)
            rep.append(f"| {name} | {sp['train']} | {sp['eval']} | {len(rs)} |")
        rep.append("")
    if pages:
        rep += ["## Who checked the tables", "", "| Tables | Train | Eval | All |", "|---|---|---|---|"]
        for name, us in (("Saved by a person", [u for u in units if u["method"] != MACHINE_METHOD]),
                         ("Machine-confirmed, no person", [u for u in units if u["method"] == MACHINE_METHOD])):
            sp = Counter(u["row"].get("split") for u in us)
            rep.append(f"| {name} | {sp['train']} | {sp['eval']} | {len(us)} |")
        txt = Counter((r.get("label_parts") or {}).get("page_text") for r in pages)
        rep += ["", f"Page text: saved by a person on {txt['model+person']} pages, Gemini only on {txt['model']}.", ""]
    if alike:
        cross = sum(1 for x, y, _ in alike if by_id.get(owner.get(x), {}).get("split") !=
                    by_id.get(owner.get(y), {}).get("split"))
        rep += [f"Tables of page rows whose images look alike (dHash) but whose number cells do not repeat (under "
                f"{REPEAT_SHARE:.0%} in order), so not counted as the same table: {len(alike)} pairs, {cross} of "
                f"them across the split; highest share {max(s for _, _, s in alike):.0%}.", ""]
    if aug:
        rep += [f"Augmented rows: {len(aug)} (copies of {len({r.get('augmented_from') for r in aug})} source rows; "
                f"capture {', '.join(f'{k} {v}' for k, v in Counter(r.get('capture') for r in aug).items())}). "
                "Checked like every row, and not counted below.", ""]
    rep += ["## Against R3 (b) and (d)", "", "| Item | Count | Share | Minimum | Target |", "|---|---|---|---|---|",
            line("Tables", n, None, *QUOTA["total"]),
            line("Laid out left to right", ltr, n, f"{QUOTA['ltr'][0]} and 40%", QUOTA["ltr"][1]),
            line("Eval with a second checker", ev_checked, n, QUOTA["eval"][0], QUOTA["eval"][1]),
            line("Eval rows, all", len(ev), n, "about 25% of groups", ""),
            line("Spans or several header rows", spans, n, f"{QUOTA['spans'][0]} and 30%", QUOTA["spans"][1]),
            line("Row-header column", rowh, n, "20%", ""),
            line("Totals row", tot, n, "some", ""),
            line("Capture: digital", cap["digital"], n, "digital + scan about 2/3", ""),
            line("Capture: scan", cap["scan"], n, "", ""),
            line("Capture: phone photo", cap["phone_photo"], n, "about 1/3", ""),
            line("Styled", styled, n, QUOTA["styled"][0], QUOTA["styled"][1])]
    rep += [line(f"Source: {s}", c, n, "", "") for s, c in src.most_common()]
    rep += [line(f"Groups: {s}", len(groups[s]), n_groups, "eval about 25%" if s == "eval" else "", "")
            for s in ("train", "eval")]
    (root / "check_report.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
