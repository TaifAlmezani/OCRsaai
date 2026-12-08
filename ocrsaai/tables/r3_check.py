"""Checks an R3 export folder the way the data request says the receiver will (DATA_REQUEST v6.2, 1.7 item 1),
plus our own checks, and counts it against the R3 quantities.

  python -m ocrsaai.tables.r3_check <dir>

Per row: the line parses as JSON; every required field of 1.5 is present and not empty (checked_by may be null
only on train rows); id starts with "R3_" and is unique; the image file exists inside the folder and opens; text
is exactly one table that r3_format.from_html reads with no problem (dir rtl or ltr, only the allowed tags and
attributes, every row the same width after spans, no overlapping cells); tables has one entry, its dir equals
the HTML's, row_header and totals_row are true or false; labeller differs from checked_by; split is train or
eval; label_method and capture are values the request lists; languages, when present, is a list; conditions, when
present, is a list of strings, and it is required (may be empty) on a phone_photo row; any "<img" is a figure tag
of the pattern in 1.1. Over all rows: no group on both sides of the split, no two rows with the same
image bytes. Near-duplicate images (dHash within 4 bits) are listed as warnings only.

The quota part counts the rows against R3 (b) and (d): total, left to right, eval with a second checker, spans or
several header rows, row-header column, totals row, capture mix, tables per source, groups per split. Spans and
header rows are read from the HTML, row_header and totals_row from the tables field. Styled tables cannot be
counted from the label and are not counted.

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

from . import r3_format
from .r3_export import REHEARSAL, dhash

REQUIRED = ["id", "image", "text", "language", "source", "licence", "labeller", "checked_by", "label_method",
            "group", "split", "capture", "doc_type", "tables"]
METHODS = {"person", "pdf_text_layer+person_order", "renderer", "model+person"}
CAPTURES = {"digital", "scan", "phone_photo"}
FIGURE = re.compile(r'<img src="images/bbox_(\d+)_(\d+)_(\d+)_(\d+)\.jpg" />')
QUOTA = {"total": (800, 2000), "ltr": (320, 800), "eval": (200, 500), "spans": (240, 600)}


def figure_ok(text: str) -> bool:
    for m in re.finditer(r"<img\b[^>]*>?", text):
        f = FIGURE.fullmatch(m.group(0))
        if not f:
            return False
        x0, y0, x1, y1 = map(int, f.groups())
        if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
            return False
    return True


def check_row(r: dict, root: Path) -> tuple[list[str], dict | None]:
    bad = []
    for k in REQUIRED:
        if k not in r:
            bad.append(f"field {k} is missing")
        elif k == "checked_by":
            if r[k] is None and r.get("split") != "train":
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
        t = text.strip()
        if not (t.startswith("<table") and t.endswith("</table>")):
            bad.append("text is not exactly one table")
        g = r3_format.from_html(text)
        bad += [f"html: {p}" for p in g["problems"]]
        if g["dir"] not in ("rtl", "ltr"):
            bad.append("dir is not rtl or ltr")
    tabs = r.get("tables")
    if tabs is not None:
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
    if "label_method" in r and r["label_method"] not in METHODS:
        bad.append(f"label_method {r['label_method']!r} is not one the request lists")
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


def line(name: str, n: int, total: int | None, minimum, target) -> str:
    share = f"{100 * n / total:.1f}%" if total else ""
    return f"| {name} | {n} | {share} | {minimum} | {target} |"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    a = ap.parse_args()
    root = Path(a.dir)
    fails: dict[str, list[str]] = defaultdict(list)
    rows, grids, ids = [], {}, Counter()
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
        bad, g = check_row(r, root)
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
    sha, dh, warn = defaultdict(list), {}, []
    for r in rows:
        p = root / str(r.get("image"))
        if p.is_file():
            sha[hashlib.sha256(p.read_bytes()).hexdigest()].append(str(r["id"]))
            im = cv2.imread(str(p))
            if im is not None:
                dh[str(r["id"])] = int(dhash(im), 16)
    for same in sha.values():
        if len(same) > 1:
            for k in same:
                fails[k].append(f"same image as {', '.join(x for x in same if x != k)}")
    keys = sorted(dh)
    for i, x in enumerate(keys):
        for y in keys[i + 1:]:
            if bin(dh[x] ^ dh[y]).count("1") <= 4:
                warn.append(f"{x} and {y} look alike (dHash)")
    failed = {k: v for k, v in fails.items() if v}

    n = len(rows)
    meta = {k: r3_format.table_meta(g) for k, g in grids.items() if g}
    tabs = [r["tables"][0] if isinstance(r.get("tables"), list) and r["tables"] and isinstance(r["tables"][0], dict)
            else {} for r in rows]
    ltr = sum(1 for g in grids.values() if g and g["dir"] == "ltr")
    ev = [r for r in rows if r.get("split") == "eval"]
    ev_checked = sum(1 for r in ev if r.get("checked_by"))
    spans = sum(1 for m in meta.values() if m["has_spans"] or m["header_rows"] >= 2)
    rowh = sum(1 for t in tabs if t.get("row_header") is True)
    tot = sum(1 for t in tabs if t.get("totals_row") is True)
    cap = Counter(r.get("capture") for r in rows)
    src = Counter(str(r.get("group", "")).split(":")[0] for r in rows)
    groups = defaultdict(set)
    for r in rows:
        groups[r.get("split")].add(r.get("group"))
    n_groups = len({r.get("group") for r in rows})
    first = (root / "export_report.md").read_text().splitlines()[:1] if (root / "export_report.md").exists() else []
    rep = [REHEARSAL, ""] if first == [REHEARSAL] else []
    rep += [f"# R3 check: {root}", "", f"Rows: {n}. Rows that fail: {len(failed)}.", ""]
    if failed:
        rep += ["## Failing rows", ""] + [f"- {k}: {'; '.join(v)}" for k, v in sorted(failed.items())] + [""]
    if warn:
        rep += ["## Warnings", ""] + [f"- {w}" for w in warn] + [""]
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
            line("Styled (kinds we lack)", 0, None, "150 (not counted from labels)", 500)]
    rep += [line(f"Source: {s}", c, n, "", "") for s, c in src.most_common()]
    rep += [line(f"Groups: {s}", len(groups[s]), n_groups, "eval about 25%" if s == "eval" else "", "")
            for s in ("train", "eval")]
    (root / "check_report.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
