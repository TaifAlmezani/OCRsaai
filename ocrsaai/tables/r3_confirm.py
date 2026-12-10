"""R3 structure rule r3v2 (T, 10 December 2026): decides per table whether the machines confirm its structure, so
that only the tables they do not confirm go to a person. Switched on per batch by structure.rule: r3v2; with any
other value (default "vote", batch 1, batch 2 and the R3 batches before it) this step does nothing.

  python -m ocrsaai.tables.r3_confirm <batch>       (./tables_r3.sh <batch> confirm; CPU, seconds)

T's decision: Gemini's cell text is trusted; what needs checking is the layout (rows, columns, merged cells,
direction). The rule (T20, docs/reviews/T20-structure-check.md, sections 6 and 9), on Gemini's grid in the table's
direction as the structure vote sees it (structure.directed), first reason that applies:

  1. no Gemini grid (no answer, a cut or looping answer, "not a table")            -> person
  2. a row of Gemini's grid does not add up to the column count                     -> person
  3. the page check (pagecheck.py) contradicts the grid at a header or merged cell  -> person
  4. the column order check finds a body row in mirrored column order               -> person
  5. Gemini's direction differs from the page's direction evidence (a "direction:" flag of the structure step: the
     page's evidence wins, as today) and the page check did not verify the grid in the page's direction -> person
  6. the page check verifies the grid                                               -> confirmed
  7. no body row could be tested for column order (no text layer, or too few numbers that occur once in a row):
     the PDF grid and PaddleOCR-VL may not confirm alone                            -> person
  8. the PDF grid agrees with Gemini's grid (structure.agree, 0.95)                 -> confirmed
  9. PaddleOCR-VL agrees with Gemini's grid (0.95; its grid mirrored for a right-to-left table; a cut answer is no
     answer)                                                                        -> confirmed
 10. otherwise                                                                      -> person
With structure.text_check (T33) the page check may verify a word table by its text (pagecheck.py, field "text"), with
the direction proved by the mirror test, which clears step 5 as a number check does; and a passing, direction-proved
text check counts as tested column order in step 7 (its rows with 2 different texts that match); the checks then
list "text check: ...". When the text check is the only column order proof, steps 8 and 9 need full agreement (1.0):
it cannot see where a row span ends (r3c1 ummalqura 4874 p19, eye check: the PDF grid agreed 0.991 with a group span
one row short, and the text of every cell matched).
SLANeXt and Qwen no longer vote; SLANeXt boxes are still used to place cells.
Choices beyond T20's text: step 4 sends a reversed row to a person whichever source would confirm (T20 asked it only
before PaddleOCR-VL and the PDF grid; the page check verified none of the 22 such grids of r3s1, so this costs
nothing there and keeps the gate in one place). Scans have no text layer, so step 7 sends every scan to a person
(T20 section 6 let PaddleOCR-VL confirm a scan; section 9 makes the column order step a condition). A table whose
structure step chose a grid that is not Gemini's (a group of other sources outvoted Gemini) goes to a person
("the vote chose another grid than Gemini's"), since the rule confirms Gemini's grid and that is not the grid the
table carries.
r3_repair.py runs this rule again on a repaired grid (rule's repaired and page_direction) and writes its own result;
"confirm" stays as the first answer.
Result source "confirm": {rule: "r3v2", confirmed: bool, grid (when confirmed: the grid that was confirmed, in the
table's direction; decide.py delivers this grid, not the structure step's, when their shapes differ, since the
structure step may carry the PDF grid's shape within structure.agree, e.g. two body rows merged where the PDF lacks a
rule: r3p1 ummalqura 4613 p17), why: the reason (confirmed or not), step, checks: what
confirmed it, as short strings for the export field machine_checks ("page check: verified", "column order: 12 rows in
order", "PDF grid agrees (1.0)", "PaddleOCR-VL agrees (0.97)"), pagecheck, order, pdfgrid, pocrvl}. Acceptance of the
whole table (red flags of the text checks) is decided after this, in decide.py (decide.accept.machine_confirmed).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from . import grid, structure
from .common import add_cfg_args, batch_dir, load_cfg
from .db import DB

RULE = "r3v2"
AGREE = 0.95


def pocrvl_grid(r: dict | None, want: str) -> tuple[dict | None, str]:
    """PaddleOCR-VL's grid (result "pocrvl") in the table's direction, or None with why."""
    if not r:
        return None, "not run"
    if not r["ok"] or not (r["data"] or {}).get("grid"):
        return None, r["error"] or "no answer"
    g = r["data"]["grid"]
    return (grid.mirror(g) if want == "rtl" else g), ""


def rule(t, rec: dict, src: dict, s: dict | None, page: dict | None, pocrvl: dict | None,
         agree: float = AGREE, repaired: dict | None = None, page_direction: bool = False) -> dict:
    """The r3v2 decision for one table (see the module doc). src: structure.sources (changed in place, as
    structure.directed does); s, page, pocrvl: the "structure", "pagecheck" and "pocrvl" results (data of the first
    two, the whole result of the last). repaired: a grid in the table's direction that takes the place of Gemini's
    (r3_repair.py; page is then its page check), so step 2's vote does not apply and the PDF grid is compared with it
    here. page_direction: the direction of the page evidence is taken (r3_repair.py), so step 5 does not apply."""
    want, _, have, _ = structure.directed(t, rec, src)
    gem = repaired if repaired is not None else have.get("gemini")
    page = page or {}
    order = page.get("order") or {}
    verdict = page.get("verdict")
    text = page.get("text") or {}
    text_rows = text.get("distinct_rows", 0) if text.get("ok") and text.get("direction") == "proved" else 0
    out = {"rule": RULE, "confirmed": False, "checks": [], "pagecheck": verdict, "order": order or None}

    def person(step: int, why: str) -> dict:
        return {**out, "step": step, "why": why}

    def confirmed(step: int, why: str, check: str) -> dict:
        checks = [check]
        if order.get("rows_ok"):
            checks.append(f"column order: {order['rows_ok']} rows in order")
        if page.get("rows_by") == "text" or text_rows:
            checks.append(f"text check: {text.get('match')} of {text.get('cells')} cells match the PDF words, "
                          f"direction {text.get('direction')}")
        return {**out, "confirmed": True, "step": step, "why": why, "checks": checks,
                "grid": json.loads(json.dumps(gem))}

    if not gem:
        return person(1, "no Gemini grid")
    if grid.from_cells(json.loads(json.dumps(gem)))["problems"]:
        return person(2, "a row of Gemini's grid does not add up")
    if repaired is None and (not s or "gemini" not in (s.get("support") or [])):
        return person(2, "the vote chose another grid than Gemini's")
    if verdict == "contradicted":
        return person(3, "page check contradicts: " + "; ".join(page.get("contra", [])[:2]))
    if order.get("rows_reversed"):
        return person(4, f"column order: {order['rows_reversed']} rows in mirrored column order")
    dir_notes = [f for f in (s.get("flags") or []) if f.startswith("direction:")]
    if dir_notes and verdict != "verified" and not page_direction:
        return person(5, dir_notes[0] + " (the page check did not verify the grid in the page's direction)")
    if verdict == "verified":
        return confirmed(6, "page check verified", "page check: verified")
    if not order.get("rows_ok") and not text_rows:
        return person(7, "no row for the column order check, and the page check did not verify the grid")
    if not order.get("rows_ok"):
        agree = 1.0
    pdf_agree = (s.get("agree") or {}).get("pdfgrid~gemini")
    if repaired is not None:
        pdf_agree = round(grid.structure_agree(have["pdfgrid"], gem), 3) if have.get("pdfgrid") else None
    out["pdfgrid"] = pdf_agree
    if pdf_agree is not None and pdf_agree >= agree:
        return confirmed(8, "PDF grid agrees", f"PDF grid agrees ({pdf_agree})")
    pg, why = pocrvl_grid(pocrvl, want)
    a = round(grid.structure_agree(pg, gem), 3) if pg else None
    out["pocrvl"] = a if pg else why
    if a is not None and a >= agree:
        return confirmed(9, "PaddleOCR-VL agrees", f"PaddleOCR-VL agrees ({a})")
    return person(10, "no second source agrees" + (f" (PaddleOCR-VL {a})" if a is not None else
                                                    f" (PaddleOCR-VL: {why})"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    add_cfg_args(ap)
    a = ap.parse_args()
    cfg = load_cfg(a.batch, a.sets)
    if (cfg.get("structure") or {}).get("rule", "vote") != RULE:
        print(f"{a.batch}: structure.rule is not {RULE}; nothing to do")
        return
    db = DB(batch_dir(a.batch) / "tables.db")
    agree = cfg["structure"]["agree"]
    n = Counter()
    for t in db.tables():
        if t["status"] in ("skipped", "not_table"):
            continue
        rec = json.loads(db.page(t["page"])["rec"])
        s = (db.get(t["id"], "structure") or {}).get("data")
        page = (db.get(t["id"], "pagecheck") or {}).get("data")
        d = rule(t, rec, structure.sources(db, t, rec), s, page, db.get(t["id"], "pocrvl"), agree)
        db.put(t["id"], "confirm", True, d)
        n[("confirmed: " if d["confirmed"] else "person: ") + d["why"].split(":")[0].split(" (")[0]] += 1
    for k, v in sorted(n.items(), key=lambda kv: -kv[1]):
        print(f"{v:4d}  {k}")


if __name__ == "__main__":
    main()
