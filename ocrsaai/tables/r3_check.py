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
already reported as the same text or the same key are not reported again.

Machine-confirmed rows (label_method model+machine_check, r3_export.MACHINE_METHOD; T's decision of 10 Dec 2026):
the request does not list that value and wants a second person on every eval row, so these rows are not failed for
it but counted apart, with a warning that names both points (T to agree them with the requester). Such a row must
carry machine_checks, a non-empty list of strings, and may have checked_by null on the eval side. The report then
counts person-checked and machine-confirmed rows separately for train and eval; without such rows it is as before.

The quota part counts the rows against R3 (b) and (d): total, left to right, eval with a second checker, spans or
several header rows, row-header column, totals row, styled, capture mix, tables per source, groups per split.
Spans and header rows are read from the HTML, row_header and totals_row from the tables field, styled tables (a
row whose styled list is not empty) from the styled field the export writes from the review page's tick.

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


def check_row(r: dict, root: Path) -> tuple[list[str], dict | None]:
    bad = []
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
        t = text.strip()
        if not (t.startswith("<table") and t.endswith("</table>")):
            bad.append("text is not exactly one table")
        g = r3_format.from_html(text)
        bad += [f"html: {p}" for p in g["problems"]]
        if g["dir"] not in ("rtl", "ltr"):
            bad.append("dir is not rtl or ltr")
        bad += r3_format.rule_breaks(g)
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


def twins(rows: list[dict], dh: dict, near_share: float | None = DEFAULTS["near_share"]
          ) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Pairs of rows that hold the same table: (id, other id, how) for pairs on different sides of the split, and
    warnings for pairs on the same side."""
    by_text, by_key = defaultdict(list), defaultdict(list)
    side = {str(r.get("id")): r.get("split") for r in rows}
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
    for i, x in enumerate(keys):
        for y in keys[i + 1:]:
            if bin(dh[x] ^ dh[y]).count("1") <= 4:
                pairs.add((x, y, "images that look alike (dHash)"))
    bad, warn = [], []
    for x, y, how in sorted(pairs):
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
    sha, dh = defaultdict(list), {}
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
    bad, warn = twins(rows, dh, a.near_share)
    for x, y, how in bad:
        fails[x].append(f"{how} as {y}, which is on the other side of the split")
        fails[y].append(f"{how} as {x}, which is on the other side of the split")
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
    styled = sum(1 for r in rows if isinstance(r.get("styled"), list) and r["styled"])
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
