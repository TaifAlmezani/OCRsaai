"""Cell vote and checks: turns the structure, Gemini's text and the local readings into one grid per table with
flags that tell the reviewer where to look, and accepts the tables that need no person.

  python -m ocrsaai.tables.decide batch2 [--only <table id> ...] [--set decide.disagreement=review]

--only decides those tables alone and sends no random sample back (used after a re-read of some tables).

Per cell: settled by Gemini + PDF digits (no GPU), or at least two of Gemini / Nuqta / AIN agree after the
vote rules in config.yaml (tashkeel and punctuation strict). A cell nobody agrees on gets the
decide.disagreement rule (T, batch 1: the reading that matches the PDF digits, else Gemini) or stays yellow.
Checks: digits against the PDF text layer, totals rows, risky characters (brackets, %, dashes, separators),
structure flags from the vote.
Tables the decide.accept rules allow are saved as status auto_ok with final.by = "auto: <rule>"; everything
else is needs_review. Red flags (digits, totals) and structure flags always go to a person. Then
review.sample_pages fully accepted pages, picked at random, go back to review as a check of the rules.
Person-reviewed tables are never touched.
Cell lines (R3 prompt): a cell whose final text is not Gemini's text loses Gemini's lines (the reviewer adds the
breaks again); the table's caption is kept. A table with no flag at all is accepted only by accept.all_agree.
decide.pdf_number_rows (default false; batch 1 and 2 ran without it): number cells are also checked against the
PDF text layer row by row with no grid (pdfnumbers.py), and every number cell it looked at keeps its verdict in
cell["pdf_row"]. A cell the steps above left with one source ("gemini only", "unsure", or the rule falling back to
Gemini) is then settled by it: "match" -> how "gemini+pdf row" (and the PDF token's box when the cell has none);
"digits_match" -> how "gemini+pdf row (digits)" and a soft flag "form" whose choice is the printed form of the PDF;
"differs" -> a red "digits" flag whose choice is the PDF number (unless the grid check flagged the cell already),
the text stays Gemini's (no reading matches the PDF); "unmatched" -> no change. Cells settled with two sources keep
their result. The table result keeps the check's counts as "pdf_rows", and the gemini_only note counts only the
cells still read by Gemini alone, split into numbers, text and empty cells.
Also only with decide.pdf_number_rows (R3 batches):
- A "digits_match" cell of Arabic-Indic digits whose form differs from the PDF's only in its separators starts with
  T's separator rule (pdfnumbers.separator_default: ٫ where the PDF token holds ٫, else ","),
  not with Gemini's text; it stays blue with the "form" flag, whose note names the rule and Gemini's text.
- A cell settled by "vote" or by a rule ("rule: ...") whose row verdict is "differs": when one of its readings
  (Gemini, Nuqta, AIN, in that order) equals the PDF token in digits and printed form (the row check's own test,
  digit script not compared), that reading becomes the text, how "rule: <reader> matches the PDF row", with a
  "rule" flag; its pdf_row verdict becomes "match" and keeps the replaced text as "replaced". Otherwise the text
  stays and the cell gets the red "digits" flag with the PDF form as choice (unless the grid check flagged it).
  This is T's rule for disputed cells (the reading that matches the PDF wins, else Gemini) applied to the row
  check. The review page does not count such a cell as confirmed (only "... matches the PDF digits" rules are).
- Table flags (kind "structure", shown in the review page banner) from the row check's row layout
  (pdfnumbers.py): label rows written in mirrored column order, PDF number rows the label does not have, label
  number rows with no PDF row, and gaps where both do not line up. Only flags; nothing is changed.
- A table whose text layer is glyph codes (pdfnumbers.GLYPHS; the row check then does not run, with that reason)
  gets no PDF digits from the grid either: those digits are glyph numbers, so no red "digits" flag, no
  "gemini+pdf" cell and no "matches the PDF digits" rule comes from them (pilot r3p1: 11 false red flags on one
  table).
decide.accept.machine_confirmed (default false; R3 batches with structure.rule r3v2, T's decision of 10 Dec 2026):
a table becomes status machine_confirmed (no person needed, final stays empty; the export takes the decided grid) when
r3_confirm.py confirmed its structure (result "confirm") and nothing in machine_blockers holds: a cell whose digits
differ from the PDF number ("digits" flag, by slot or in its row), a totals row that does not add up ("total";
it does not block when every number cell of the table equals the PDF number of its place, since the label then is
what the page prints and the printed total is the source's own, T's decision of 10 Dec 2026), the
PDF row check finding missing, extra, mixed or mirrored rows (its "rows:" and "columns:" flags), a character-loop
retry of Gemini (result field retry "char_loop" or a "gemini_charloop" result), a Gemini answer cut at the token cap
(finish "length"), a "not a table" answer, an unreadable-cell mark in a cell ([غير مقروء], [unreadable] or
[illegible]), rows of the decided grid that do not add up, or an edit a person saved in the review page (final with
edited_by). Cells read by Gemini alone do not block: T trusts Gemini's text. "form" flags (same digits printed in
another form) and cells settled by the PDF-then-Gemini rule do not block either: their text is Gemini's or a reading
equal to the PDF. The answer is kept in the decided result as "machine": {confirmed, checks, why (the structure
rule's reason), blockers}, and a table flag of kind "machine" says it in the review page ("machine-confirmed: ..."
or "to a person: ..."). Tables with status machine_confirmed are decided again on a rerun; person-reviewed tables
never are. A table with a confirmed free repair (result "repair", r3_repair.py) is decided on the repaired grid
(repaired_structure: support Gemini alone, no Nuqta/AIN readings, the structure step's direction and disagreement
notes dropped since the repair settled them), with the repair's rule answer and "repaired: ..." among the checks.
Likewise a table whose confirmed grid (result "confirm", field grid) differs in shape from the structure step's grid
is decided on the confirmed grid (confirmed_grid), so the delivered grid is the one the rule confirmed.
Approximate cell boxes (structure.approx_boxes, cellboxes.py; cell field box_how): a local reading from such a box
may only confirm Gemini, as with local_only_confirm: the cell becomes "vote" when a reading equals Gemini's text after
normalization, the text stays Gemini's, and a disagreement gives no flag (the box may be off). Only boxes placed from
PDF evidence (box_how "pdf") confirm, an empty Gemini cell only when the PDF has no word in the box, a filled one only
when it has one (box_can_confirm); boxes placed by the table model or spaced evenly never confirm. A cell the PDF row check settles takes the PDF token's box in place of
an approximate one. Grids without box_how (batch 1 and 2) are decided as before.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter

import yaml

from ocrsaai.textnorm import normalize

from . import grid, pdfnumbers
from .cells import NUMERIC, pdf_digits, settled_without_gpu
from .common import REPO, add_cfg_args, batch_dir, load_cfg
from .db import DB
from .pdftext import AR_DIGITS, digits_key

RISKY = re.compile(r"[()%\-–—−٫٬]|\.\.")
ONE_SOURCE = ("gemini only", "unsure", "rule: Gemini (no reading matches the PDF)")
TOTAL = re.compile(r"إجمالي|الإجمالي|المجموع|الجملة|Total|TOTAL", re.I)


def as_number(t: str) -> float | None:
    s = t.translate(AR_DIGITS).replace("٬", "").replace(",", "").replace("٫", ".").strip()
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()").replace("%", "").strip()
    if not re.fullmatch(r"-?\d+(\.\d+)?", s):
        return None
    v = float(s)
    return -v if neg else v


def totals_flags(g: dict) -> list[dict]:
    """Rows whose label says total: every numeric column must equal the sum of the body rows above it,
    up to the previous total row. Only checked when every value parses."""
    rows: dict[int, dict[int, dict]] = {}
    for c in g["cells"]:
        rows.setdefault(c["r"], {})[c["c"]] = c
    flags, start = [], None
    for r in sorted(rows):
        cells = rows[r]
        if all(c["th"] for c in cells.values()):
            start = r + 1
            continue
        if start is None:
            start = r
        label = " ".join(c["text"] for c in cells.values() if as_number(c["text"]) is None)
        if TOTAL.search(label):
            for col, c in cells.items():
                v = as_number(c["text"])
                if v is None:
                    continue
                parts = [as_number(rows[k][col]["text"]) for k in range(start, r) if k in rows and col in rows[k]]
                if not parts or any(p is None for p in parts):
                    continue
                s = sum(parts)
                if abs(s - v) > max(1.0, 0.005 * abs(v)):
                    flags.append({"r": c["r"], "c": c["c"], "kind": "total",
                                  "note": f"sum of the rows above is {s:g}, the total cell says {c['text']}"})
            start = r + 1
    return flags


def box_can_confirm(c: dict, gm: str) -> bool:
    """An approximate box (structure.approx_boxes) confirms only when it was placed from PDF evidence (box_how
    "pdf"; boxes placed by the table model or spaced evenly are often on another cell), and then an empty Gemini
    cell only when the PDF has no word in the box, a filled one only when it has one."""
    if c.get("box_how") != "pdf" or "box_words" not in c:
        return False
    return c["box_words"] == 0 if not gm.strip() else c["box_words"] > 0


def pdf_rule(c: dict, opts: dict, d: str | None, reversed_pdf: bool = False) -> tuple[str, str]:
    """T's rule for batch 1: the reading whose digits match the PDF digits under the cell, else Gemini's.
    The PDF digits are compared in one order only, the order this table's text layer uses (reversed_pdf):
    allowing both let a reading with its digits backwards win (batch 1: 1437/81/17 for 1437/18/17)."""
    if d:
        want = d[::-1] if reversed_pdf else d
        for name in ("gemini", "nuqta", "ain"):
            v = opts.get(name)
            if v is not None and v.strip() and digits_key(v) == want:
                return v, f"rule: {name} matches the PDF digits"
    return opts.get("gemini") or "", "rule: Gemini (no reading matches the PDF)"


def pdf_digit_order(g: dict, pdf: dict) -> bool:
    """True when this table's PDF text layer stores numbers back to front (judged by Gemini's readings)."""
    same = rev = 0
    for c in g["cells"]:
        d, k = pdf.get((c["r"], c["c"])), digits_key(c.get("gemini") or "")
        if d and k and len(set(k)) > 1 and d != d[::-1]:
            same += k == d
            rev += k == d[::-1]
    return rev > same


def decide_table(db: DB, t, vcfg: dict, dcfg: dict, s: dict | None = None) -> dict:
    """s: the structure result to decide on (default the table's "structure" result); a repaired one (r3_repair.py)
    has local_readings False, so Nuqta and AIN readings, read in the old cell places, are not used."""
    s = s or db.get(t["id"], "structure")["data"]
    g = json.loads(json.dumps(s["grid"]))
    pdf = pdf_digits(db, t["id"])
    layer = pdfnumbers.text_layer(db, t) if dcfg.get("pdf_number_rows") else None
    if layer and layer[1] == pdfnumbers.GLYPHS:
        pdf = {}
    gem_lines = {}
    sup = "pdfgrid" in (s.get("support") or [])
    local_ok = s.get("local_readings", True)
    ra = ((db.get(t["id"], "cellsA") or {}).get("data") or {}) if local_ok else {}
    rb = ((db.get(t["id"], "cellsB") or {}).get("data") or {}) if local_ok else {}
    support = s.get("support") or []
    # Nuqta and AIN read the cell box. When the boxes come from a grid that does not agree with Gemini's
    # grid, a box may cover another cell, and two local readers reading the same wrong area agree with each
    # other: they may then confirm Gemini but never replace it (batch 1: an 18-row table lost 11 rows that way).
    confirm_only = dcfg["local_only_confirm"] and (support == ["gemini"] or g.get("box_agrees") is False)
    flags = [{"kind": "structure", "note": f} for f in s.get("flags", [])]
    reversed_pdf = pdf_digit_order(g, pdf) if sup else False
    for c in g["cells"]:
        key = f"{c['r']},{c['c']}"
        gm = c.get("gemini", c.get("text", ""))
        c["readings"] = {"gemini": gm, "nuqta": ra.get(key), "ain": rb.get(key)}
        d = pdf.get((c["r"], c["c"])) if sup else None
        if settled_without_gpu(c, pdf, sup):
            c["text"], c["how"] = gm, "gemini+pdf"
        else:
            loc = [v for v in (ra.get(key), rb.get(key)) if v is not None]
            # a reading far longer than Gemini's comes from a box that covers more than this cell
            loc = [v for v in loc if not (gm.strip() and len(v.strip()) > 2.5 * len(gm.strip()) + 4)]
            opts = [v for v in [gm] + loc if v is not None]
            if len(opts) == 1:
                c["text"], c["how"] = gm, "gemini only"
            elif confirm_only or c.get("box_how"):
                same = any(normalize(v, vcfg) == normalize(gm, vcfg) for v in loc)
                if c.get("box_how") and not box_can_confirm(c, gm):
                    same = False
                c["text"], c["how"] = gm, ("vote" if same else "gemini only")
            else:
                norm = [normalize(v, vcfg) for v in opts]
                agreed = next((opts[i] for i in range(len(opts)) if norm.count(norm[i]) >= 2), None)
                if agreed is not None:
                    c["text"], c["how"] = agreed if gm is None or normalize(gm, vcfg) != normalize(agreed, vcfg) else gm, "vote"
                elif dcfg["disagreement"] == "pdf_then_gemini":
                    c["text"], c["how"] = pdf_rule(c, c["readings"], d, reversed_pdf)
                    flags.append({"r": c["r"], "c": c["c"], "kind": "rule", "note": c["how"]})
                else:
                    c["text"], c["how"] = gm, "unsure"
                    flags.append({"r": c["r"], "c": c["c"], "kind": "cell", "note": "readers disagree"})
        if d is not None and (c["text"].strip() or d) and NUMERIC.match(c["text"] or "0"):
            if digits_key(c["text"]) not in (d, d[::-1]):
                flags.append({"r": c["r"], "c": c["c"], "kind": "digits",
                              "note": f"PDF digits under this cell: {d or 'none'}"})
        if "lines" in c and c["text"] != gm:
            gem_lines[(c["r"], c["c"])] = c.pop("lines")
        if RISKY.search(c["text"] or ""):
            c["risky"] = True
    rows = pdf_number_rows(db, t, g, flags, layer, gem_lines) if dcfg.get("pdf_number_rows") else None
    only = [c for c in g["cells"] if c.get("how") == "gemini only"]
    if only and rows is None:
        flags.append({"kind": "gemini_only",
                      "note": f"{len(only)} cells were read by Gemini only: compare them with the scan"})
    elif only:
        num = sum(1 for c in only if c["text"].strip() and NUMERIC.match(c["text"]))
        empty = sum(1 for c in only if not c["text"].strip())
        flags.append({"kind": "gemini_only", "note": f"{len(only)} cells were read by Gemini only ({num} numbers, "
                                                     f"{len(only) - num - empty} text, {empty} empty): compare them "
                                                     "with the scan"})
    flags += totals_flags(g)
    kinds = {f["kind"] for f in flags}
    strong = kinds & {"cell", "digits", "total", "structure"}
    acc = dcfg["accept"]
    accept = None
    if not strong:
        if not kinds and acc["all_agree"]:
            accept = "all sources agree"
        elif kinds and kinds <= {"gemini_only", "rule"} \
                and (acc["gemini_only_clean"] or "gemini_only" not in kinds) \
                and (acc["rule_settled"] or "rule" not in kinds):
            accept = " + ".join(x for x, k in (("Gemini-only cells, nothing else flagged", "gemini_only"),
                                                 ("disputed cells settled by the PDF-then-Gemini rule", "rule"))
                                if k in kinds) or "all sources agree"
    out = {"grid": g, "flags": flags, "clean": not strong, "accept": accept, "dir": s.get("dir"),
           "support": s.get("support"), "agree": s.get("agree")}
    if rows is not None:
        out["pdf_rows"] = rows
    return out


UNREADABLE = re.compile(r"\[(?:غير مقروء|unreadable|illegible)\]", re.I)


def numbers_as_printed(g: dict) -> bool:
    """True when the table has number cells and every one of them equals the PDF number of its place."""
    nums = [c for c in g["cells"] if (c.get("text") or "").strip() and any(ch.isdigit() for ch in c["text"])
            and NUMERIC.match(c["text"])]
    return bool(nums) and all(
        (c.get("pdf_row") or {}).get("verdict") in ("match", "digits_match") or
        (c.get("how") or "").startswith("gemini+pdf") for c in nums)


def machine_blockers(db: DB, t, g: dict, flags: list) -> list[str]:
    """The red flags that keep a structure-confirmed table from machine_confirmed (see the module doc)."""
    out = []
    kinds = Counter(f.get("kind") for f in flags)
    if kinds["digits"]:
        out.append(f"{kinds['digits']} cells whose digits differ from the PDF number")
    if kinds["total"] and not numbers_as_printed(g):
        out.append(f"{kinds['total']} totals that do not add up")
    rows = [f["note"] for f in flags if f.get("kind") == "structure" and f.get("note", "").startswith(("rows:",
                                                                                                        "columns:"))]
    if rows:
        out.append("PDF row check: " + rows[0][:120])
    r = db.get(t["id"], "gemini")
    d = (r or {}).get("data") or {}
    if d.get("retry") == "char_loop" or db.get(t["id"], "gemini_charloop"):
        out.append("Gemini was read again after a character loop")
    if d.get("finish") == "length":
        out.append("Gemini's answer was cut at the token cap")
    if t["status"] == "not_table" or (r and r["error"] == "not_table"):
        out.append("Gemini answered not a table")
    if any(UNREADABLE.search(c.get("text") or "") for c in g["cells"]):
        out.append("a cell is marked unreadable")
    if grid.from_cells(json.loads(json.dumps(g)))["problems"]:
        out.append("rows of the decided grid do not add up")
    final = json.loads(t["final"]) if t["final"] else None
    if final and final.get("edited_by"):
        out.append(f"edited in the review page by {final['edited_by']}")
    return out


def repaired(db: DB, t) -> dict | None:
    """A confirmed repair of the table (r3_repair.py), or None."""
    r = db.get(t["id"], "repair")
    return r["data"] if r and r["ok"] and (r["data"] or {}).get("grid") else None


def confirmed_grid(db: DB, t) -> tuple[dict, bool] | None:
    """The grid the structure rule confirmed when it is not the structure step's grid: a confirmed repair's grid
    (True), else the confirmed grid of "confirm" when its shape differs from the structure step's (False); None
    otherwise."""
    rep = repaired(db, t)
    if rep:
        return rep["grid"], True
    c = (db.get(t["id"], "confirm") or {}).get("data") or {}
    s = (db.get(t["id"], "structure") or {}).get("data") or {}
    if c.get("confirmed") and c.get("grid") and s.get("grid") and grid.structure_agree(c["grid"], s["grid"]) < 1.0:
        return c["grid"], False
    return None


def repaired_structure(db: DB, t, g: dict, is_repair: bool = True) -> dict:
    s = (db.get(t["id"], "structure") or {}).get("data") or {}
    drop = ("direction:", "structure:") if is_repair else ("structure:",)
    return {**s, "grid": g, "support": ["gemini"], "local_readings": False,
            "flags": [f for f in s.get("flags", []) if not f.startswith(drop)]}


def machine_of(db: DB, t, g: dict, flags: list) -> dict:
    """The decided result's "machine" entry: is the table machine-confirmed, and why (not)."""
    c = (db.get(t["id"], "confirm") or {}).get("data")
    rep = repaired(db, t)
    blockers = machine_blockers(db, t, g, flags)
    if rep:
        c = {**rep["confirm"], "checks": rep["confirm"].get("checks", []) + ["repaired: " + ", ".join(rep["kinds"])]}
    if not c:
        return {"confirmed": False, "why": "the structure rule did not run", "checks": [], "blockers": blockers}
    return {"confirmed": bool(c["confirmed"]) and not blockers, "why": c["why"], "checks": c.get("checks") or [],
            "blockers": blockers, "structure_confirmed": bool(c["confirmed"]), "repaired": bool(rep)}


def matching_reading(c: dict, v: dict) -> str | None:
    """The first reader whose reading equals the PDF token of a "differs" cell in digits and printed form."""
    for name in ("gemini", "nuqta", "ain"):
        x = (c.get("readings") or {}).get(name)
        if x is not None and x.strip() and pdfnumbers.key_of(x) == pdfnumbers.key_of(v["pdf"]) and \
                pdfnumbers.form_of(x) == pdfnumbers.form_of(pdfnumbers.as_printed(v["pdf"], x)):
            return name
    return None


def has_flag(flags: list, kind: str, c: dict) -> bool:
    return any(f.get("kind") == kind and (f.get("r"), f.get("c")) == (c["r"], c["c"]) for f in flags)


def row_runs(rows: list[int]) -> str:
    out: list[list[int]] = []
    for r in sorted(rows):
        if out and r == out[-1][1] + 1:
            out[-1][1] = r
        else:
            out.append([r, r])
    return ", ".join(f"{a}-{b}" if b > a else f"{a}" for a, b in out)


def layout_flags(lay: dict) -> list[dict]:
    """Table flags from the row check's row layout (pdfnumbers.row_layout); row numbers from 1."""
    out = []
    if lay.get("mirrored"):
        one = len(lay["mirrored"]) == 1
        out.append(f"columns: label row{'' if one else 's'} {row_runs(lay['mirrored'])} {'is' if one else 'are'} "
                   "written in mirrored column order (the PDF row has the same numbers right to left)")
    for m in lay.get("missing", []):
        n = len(m["rows"])
        out.append(f"rows: the PDF text has {n} number row{'' if n == 1 else 's'} that the label does not have, "
                   f"after label row {m['after']} ({' / '.join(m['rows'])[:120]})")
    if lay.get("extra"):
        one = len(lay["extra"]) == 1
        out.append(f"rows: label row{'' if one else 's'} {row_runs(lay['extra'])} "
                   f"{'has' if one else 'have'} numbers but no PDF row")
    for m in lay.get("mixed", []):
        n = len(m["rows"])
        out.append(f"rows: label row{'' if len(m['label_rows']) == 1 else 's'} {row_runs(m['label_rows'])} and the "
                   f"{n} PDF number row{'' if n == 1 else 's'} after label row {m['after']} do not line up")
    return [{"kind": "structure", "note": f} for f in out]


def pdf_number_rows(db: DB, t, g: dict, flags: list, layer: tuple | None = None,
                    gem_lines: dict | None = None) -> dict:
    """The row check of pdfnumbers.py applied to the decided grid (see the module doc of this file)."""
    r = pdfnumbers.check_table(db, t, g, layer)
    settled, disputed = Counter(), Counter()
    for c in g["cells"]:
        v = r["cells"].get((c["r"], c["c"]))
        if v is None:
            continue
        c["pdf_row"] = {k: v[k] for k in ("verdict", "why", "pdf", "pdf_form", "box") if k in v}
        how = c.get("how") or ""
        if v["verdict"] == "differs" and (how == "vote" or how.startswith("rule: ")):
            name = matching_reading(c, v)
            if name:
                old = c["text"]
                c["text"], c["how"] = c["readings"][name], f"rule: {name} matches the PDF row"
                c["pdf_row"].update(verdict="match", replaced=old)
                if name == "gemini" and (gem_lines or {}).get((c["r"], c["c"])):
                    c["lines"] = gem_lines[(c["r"], c["c"])]
                if RISKY.search(c["text"] or ""):
                    c["risky"] = True
                else:
                    c.pop("risky", None)
                flags.append({"r": c["r"], "c": c["c"], "kind": "rule", "note": c["how"]})
                disputed["reading matches the PDF row"] += 1
                continue
            if how not in ONE_SOURCE:
                if not has_flag(flags, "digits", c):
                    flags.append({"r": c["r"], "c": c["c"], "kind": "digits",
                                  "note": f"PDF digits in this row: {v['pdf_form']}", "choice": v["pdf_form"]})
                disputed["no reading matches the PDF row"] += 1
                continue
        if c.get("how") not in ONE_SOURCE:
            continue
        if v["verdict"] in ("match", "digits_match", "differs") and (not c.get("box") or c.get("box_how")):
            c["box"] = v["box"]
            c.pop("box_how", None)
            c.pop("box_words", None)
        if v["verdict"] == "match":
            c["how"] = "gemini+pdf row"
        elif v["verdict"] == "digits_match":
            c["how"] = "gemini+pdf row (digits)"
            note = f"PDF prints {v['pdf_form']}"
            sep = None if c.get("lines") else pdfnumbers.separator_default(c["text"] or "", v["pdf"])
            if sep:
                note += f"; separator set by T's rule (Gemini wrote {c['text']})"
                c["text"] = sep
            flags.append({"r": c["r"], "c": c["c"], "kind": "form", "note": note, "choice": v["pdf_form"]})
        elif v["verdict"] == "differs" and not any(f.get("kind") == "digits" and (f.get("r"), f.get("c")) ==
                                                   (c["r"], c["c"]) for f in flags):
            flags.append({"r": c["r"], "c": c["c"], "kind": "digits",
                          "note": f"PDF digits in this row: {v['pdf_form']}", "choice": v["pdf_form"]})
        settled[v["verdict"]] += 1
    flags += layout_flags(r.get("layout") or {})
    return {"ran": r["ran"], "reason": r["reason"], "order": r.get("order"), "counts": r["counts"],
            "one_source": dict(settled), "disputed": dict(disputed), "pdf_rows_left": r.get("pdf_rows_left", []),
            "layout": r.get("layout")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--only", nargs="*", default=[], help="only these table ids; no random sample")
    add_cfg_args(ap)
    a = ap.parse_args()
    cfg = load_cfg(a.batch, a.sets)
    vcfg = yaml.safe_load(open(REPO / "config.yaml"))["vote"]
    db = DB(batch_dir(a.batch) / "tables.db")
    n, by = 0, Counter()
    auto_pages: dict[str, list] = {}
    for t in db.tables():
        if t["status"] not in ("structured", "needs_review", "auto_ok", "machine_confirmed") or \
                (a.only and t["id"] not in a.only):
            continue
        cg = confirmed_grid(db, t) if cfg["decide"]["accept"].get("machine_confirmed") else None
        d = decide_table(db, t, vcfg, cfg["decide"], repaired_structure(db, t, *cg) if cg else None)
        if cfg["decide"]["accept"].get("machine_confirmed"):
            m = machine_of(db, t, d["grid"], d["flags"])
            d["machine"] = m
            d["flags"].append({"kind": "machine", "note": "machine-confirmed: " + "; ".join(m["checks"]) if
                               m["confirmed"] else "to a person: " + "; ".join(
                                   ([] if m.get("structure_confirmed") else [m["why"]]) + m["blockers"])})
        db.put(t["id"], "decided", True, d)
        if d.get("machine", {}).get("confirmed"):
            db.set_table(t["id"], status="machine_confirmed", flags=d["flags"])
            by["machine confirmed"] += 1
            n += 1
            continue
        if d["accept"]:
            final = {**d["grid"], "by": f"auto: {d['accept']}", "ts": time.time()}
            db.set_table(t["id"], status="auto_ok", flags=d["flags"], final=final)
            auto_pages.setdefault(t["page"], []).append(t["id"])
        else:
            db.set_table(t["id"], status="needs_review", flags=d["flags"])
        n += 1
        by[d["accept"] or "needs review"] += 1
    # a random sample of fully accepted main pages still goes to a person
    rc = cfg["review"]
    full = sorted(p["id"] for p in db.pages() if not json.loads(p["rec"]).get("reserve") and p["id"] in auto_pages
                  and all(r["status"] in ("auto_ok", "skipped", "not_table")
                          for r in db.c.execute("SELECT status FROM tables WHERE page=?", (p["id"],))))
    sample = [] if a.only else random.Random(rc["sample_seed"]).sample(full, min(rc["sample_pages"], len(full)))
    for pid in sample:
        for tid in auto_pages[pid]:
            t = db.table(tid)
            fl = json.loads(t["flags"] or "[]") + [{"kind": "sample", "note": "random check of an accepted page"}]
            db.set_table(tid, status="needs_review", flags=fl, final=None)
    print(f"decided {n} tables:")
    for k, v in by.most_common():
        print(f"  {v:4d}  {k}")
    print(f"  {len(sample)} accepted pages sent back to review as the random sample "
          f"({sum(len(auto_pages[p]) for p in sample)} tables)")


if __name__ == "__main__":
    main()
