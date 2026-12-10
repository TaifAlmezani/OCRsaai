"""Free repairs of the R3 tables the structure rule r3v2 did not confirm (T, 10 December 2026: nothing outside T's
30 pages waits for a person; a table the rule does not confirm is corrected automatically, first by free repairs,
then by a Gemini re-read with a hint (r3_reread.py), and is otherwise left out of the delivery with its reason).

  python -m ocrsaai.tables.r3_repair <batch>       (./tables_r3.sh <batch> repair; CPU; after confirm, before decide)

Runs only with structure.rule r3v2. For each table whose "confirm" result is not confirmed (skipped, not_table and
person-saved tables are left alone) the repairs below are tried on Gemini's grid in the table's direction
(structure.directed), and on Gemini's re-read (result "gemini_reread") when there is one:

  column order: rows that the column order check (pagecheck.column_order) finds in mirrored order. A row with no
     merged cell whose numbers, found in its printed line, are all in the reverse order (at least 3 of them, and at
     least half of the row's numbers that occur once in it) is mirrored whole, label included (r3s1: Gemini wrote
     body rows right to left under left-to-right headers, the year label at the wrong end too). Otherwise its number
     cells are put in the order of the line when each of them is found exactly once there; else the row stays.
  rows: a grid whose rows do not add up because a cell is missing (r3p1, r3b1, r3s1: an empty corner cell left out,
     a header cell short of its span, the header of a row-number column left out so the row slid over). When the
     empty slots form one rectangle, the candidates are: an empty cell there; a neighbouring cell (above, below,
     left or right) stretched over it when the two make a rectangle; and, for a single-row hole at the row's end,
     the row's cells moved along by the hole's width with the empty cell at the start. A candidate must add up; the
     one candidate the rule then confirms is taken, else the one the page check verifies, else the one it does not
     contradict; with two or more equal candidates none is taken (r3b1: the page check cannot see an empty corner).
  direction: when Gemini's direction differs from the page's direction evidence (a "direction:" flag of the
     structure step, whatever the rule's first reason was), the page's direction is taken (the grid is already turned that way) and the PDF grid and
     PaddleOCR-VL may confirm it when the column order check tested rows in that direction (r3_confirm.rule,
     page_direction).

After a repair the page check (pagecheck.check_table on the repaired grid, the column order check on it too) and the
rule (r3_confirm.rule with the repaired grid) run again. Result "repair": ok = confirmed; data {kinds (what was
repaired), notes (rows not repaired and why), grid (the repaired grid), pagecheck {verdict, why, contra, order},
confirm (the rule's answer), from ("gemini" or "gemini_reread")}. A table with nothing to try gets no result, and an
earlier one is removed. decide.py takes a confirmed repair's grid in place of the structure step's grid, without
Nuqta/AIN readings (they were read in the old cell places), and lists "repaired: ..." in the checks. Nothing else is
overwritten: the "structure", "pagecheck" and "confirm" results stay as they were.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from . import cellboxes, grid, pagecheck, r3_confirm, structure
from .common import add_cfg_args, batch_dir, load_cfg
from .db import DB

def copy(g: dict) -> dict:
    return json.loads(json.dumps(g))


def line_numbers(lines: list[list[dict]]) -> list[dict]:
    out = []
    for ws in lines:
        pos: dict = {}
        for w in ws:
            k = pagecheck.order_key(w["text"])
            if k:
                pos.setdefault(k, []).append((w["x0"] + w["x1"]) / 2)
        out.append(pos)
    return out


def row_order(g: dict, r: int, nums: list[dict]) -> tuple[int, int, int, int, dict]:
    """Pairs of row r's once-only numbers in the same and in the opposite order as in its best printed line, the
    numbers found, the numbers tested, and that line."""
    cells = [(c["c"], pagecheck.order_key(c.get("text") or "")) for c in g["cells"] if c["r"] == r]
    cells = [(c, k) for c, k in cells if k]
    once = Counter(k for _, k in cells)
    cells = [(c, k) for c, k in cells if once[k] == 1]
    best = max(nums, key=lambda pos: sum(1 for _, k in cells if len(pos.get(k, [])) == 1), default={})
    pts = [(c, best[k][0]) for c, k in cells if len(best.get(k, [])) == 1]
    sign = -1 if g.get("dir") == "rtl" else 1
    con = dis = 0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            a = (pts[i][0] - pts[j][0]) * (pts[i][1] - pts[j][1]) * sign
            con += a > 0
            dis += a < 0
    return con, dis, len(pts), len(cells), best


def fix_row(g: dict, r: int, nums: list[dict]) -> str | None:
    """Repairs row r of g in place (see the module doc); None when done, else why not."""
    n = g["n_cols"]
    row = [c for c in g["cells"] if c["r"] == r]
    plain = sum(c["cs"] for c in row) == n and not any(c["rs"] > 1 or c["cs"] > 1 for c in row) and \
        not any(c["r"] < r < c["r"] + c["rs"] for c in g["cells"])
    con, dis, found, tested, best = row_order(g, r, nums)
    if plain and con == 0 and dis >= 3 and found >= 0.5 * tested:
        for c in row:
            c["c"] = n - 1 - c["c"]
        return None
    numbered = [c for c in row if pagecheck.order_key(c.get("text") or "") and not any(
        ch.isalpha() for ch in c["text"])]
    if any(c["rs"] > 1 or c["cs"] > 1 for c in numbered):
        return "a merged number cell"
    keys = [pagecheck.order_key(c["text"]) for c in numbered]
    if len(set(keys)) != len(keys):
        return "a number occurs twice in the row"
    xs = [best.get(k, []) for k in keys]
    if any(len(x) != 1 for x in xs):
        return f"{sum(len(x) != 1 for x in xs)} of {len(keys)} numbers not found once in the printed line"
    slots = sorted(c["c"] for c in numbered)
    order = sorted(range(len(numbered)), key=lambda i: -xs[i][0] if g.get("dir") == "rtl" else xs[i][0])
    texts = [numbered[i]["text"] for i in order]
    for c, txt in zip(sorted(numbered, key=lambda c: c["c"]), texts):
        c["text"] = txt
    return None


def column_order(g: dict, rows: list[int], words: list[dict]) -> tuple[dict, list[int], list[str]]:
    nums = line_numbers(pagecheck.page_lines(words))
    g = grid.from_cells(copy(g))
    fixed, notes = [], []
    for r in rows:
        why = fix_row(g, r, nums)
        if why:
            notes.append(f"row {r}: {why}")
        else:
            fixed.append(r)
    return grid.from_cells(g), fixed, notes


def holes(g: dict) -> tuple[int, int, int, int] | None:
    """The empty slots of g as one rectangle (r0, c0, r1, c1), or None when there are none or they are not one."""
    occ = {(c["r"] + i, c["c"] + j) for c in g["cells"] for i in range(c["rs"]) for j in range(c["cs"])}
    empty = [(r, c) for r in range(g["n_rows"]) for c in range(g["n_cols"]) if (r, c) not in occ]
    if not empty:
        return None
    r0, r1 = min(r for r, _ in empty), max(r for r, _ in empty)
    c0, c1 = min(c for _, c in empty), max(c for _, c in empty)
    return (r0, c0, r1, c1) if len(empty) == (r1 - r0 + 1) * (c1 - c0 + 1) else None


def span_candidates(g: dict) -> list[dict]:
    """Grids in which the missing cell is put back (see rows in the module doc), each adding up."""
    g = grid.from_cells(copy(g))
    h = holes(g) if g["problems"] else None
    if not h:
        return []
    r0, c0, r1, c1 = h
    head = any(c.get("th") for c in g["cells"] if c["r"] == r0)
    out = [copy(g)]
    out[0]["cells"].append({"r": r0, "c": c0, "rs": r1 - r0 + 1, "cs": c1 - c0 + 1, "th": head, "text": ""})
    for i, c in enumerate(g["cells"]):
        a = (min(c["r"], r0), min(c["c"], c0), max(c["r"] + c["rs"] - 1, r1), max(c["c"] + c["cs"] - 1, c1))
        area = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
        if area == c["rs"] * c["cs"] + (r1 - r0 + 1) * (c1 - c0 + 1):
            x = copy(g)
            x["cells"][i].update(r=a[0], c=a[1], rs=a[2] - a[0] + 1, cs=a[3] - a[1] + 1)
            out.append(x)
    if r0 == r1 and c1 == g["n_cols"] - 1 and not any(c["r"] < r0 < c["r"] + c["rs"] or
                                                       (c["r"] == r0 and c["rs"] > 1) for c in g["cells"]):
        x = copy(g)
        w = c1 - c0 + 1
        for c in x["cells"]:
            if c["r"] == r0:
                c["c"] += w
        x["cells"].append({"r": r0, "c": 0, "rs": 1, "cs": w, "th": head, "text": ""})
        out.append(x)
    return [x for x in (grid.from_cells(x) for x in out) if not x["problems"]]


def recheck(db: DB, t, rec: dict, s: dict | None, pocrvl: dict | None, g: dict, agree: float,
            page_direction: bool) -> tuple[dict, dict]:
    pc = pagecheck.check_table(db, t, rec, g=copy(g), order_grid=g)
    d = r3_confirm.rule(t, rec, structure.sources(db, t, rec), s, pc, pocrvl, agree, repaired=copy(g),
                        page_direction=page_direction)
    return pc, d


def repair_grid(db: DB, t, rec: dict, g: dict, words: list[dict] | None, s: dict | None, pocrvl: dict | None,
                agree: float, direction: bool) -> dict | None:
    """Every repair that applies to g, then the page check and the rule again; None when none applies."""
    kinds, notes = [], []
    if words:
        order = pagecheck.column_order(g, words)
        if order["rows_reversed"]:
            g, fixed, notes = column_order(g, order["reversed"], words)
            if fixed:
                kinds.append(f"column order ({len(fixed)} rows)")
    if grid.from_cells(copy(g))["problems"]:
        cands = [(h, *recheck(db, t, rec, s, pocrvl, h, agree, direction)) for h in span_candidates(g)]
        good = [h for h, _, d in cands if d["confirmed"]] or \
            [h for h, pc, _ in cands if pc["verdict"] == "verified"] or \
            [h for h, pc, _ in cands if pc["verdict"] != "contradicted"]
        if len(good) == 1:
            g = good[0]
            kinds.append("rows (a missing cell put back)")
        elif good:
            notes.append(f"rows: {len(good)} ways to put the missing cell back fit equally")
    if direction:
        kinds.append("direction from the page")
    if not kinds:
        return None
    pc, d = recheck(db, t, rec, s, pocrvl, g, agree, direction)
    return {"kinds": kinds, "notes": notes, "grid": g, "confirm": d,
            "pagecheck": {k: pc.get(k) for k in ("verdict", "why", "contra", "order")}}


def repair_table(db: DB, t, rec: dict, agree: float) -> dict | None:
    conf = (db.get(t["id"], "confirm") or {}).get("data")
    if not conf or conf["confirmed"]:
        return None
    s = (db.get(t["id"], "structure") or {}).get("data")
    pocrvl = db.get(t["id"], "pocrvl")
    direction = any(f.startswith("direction:") for f in (s or {}).get("flags") or [])
    size = json.loads(db.page(t["page"])["size"])
    ev = cellboxes.table_evidence(db, t, rec, size)
    words = ev["words"] if ev and ev["words"] else None
    tries = []
    g = pagecheck.gemini_grid(db, t, rec)
    if g:
        tries.append(("gemini", g))
    rr = db.get(t["id"], "gemini_reread")
    if rr and rr["ok"] and (rr["data"] or {}).get("grid"):
        src = structure.sources(db, t, rec)
        src["gemini"] = copy(rr["data"]["grid"])
        _, _, have, _ = structure.directed(t, rec, src)
        if have.get("gemini"):
            tries.append(("gemini_reread", copy(have["gemini"])))
    out = None
    for name, g in tries:
        x = repair_grid(db, t, rec, g, words, s, pocrvl, agree, direction)
        if name == "gemini_reread" and x is None:
            pc, d = recheck(db, t, rec, s, pocrvl, g, agree, direction)
            x = {"kinds": ["re-read"], "notes": [], "grid": g, "confirm": d,
                 "pagecheck": {k: pc.get(k) for k in ("verdict", "why", "contra", "order")}}
        elif name == "gemini_reread" and x is not None:
            x["kinds"].insert(0, "re-read")
        if x is None:
            continue
        x["from"] = name
        if out is None or (x["confirm"]["confirmed"] and not out["confirm"]["confirmed"]):
            out = x
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    add_cfg_args(ap)
    a = ap.parse_args()
    cfg = load_cfg(a.batch, a.sets)
    if (cfg.get("structure") or {}).get("rule", "vote") != r3_confirm.RULE:
        print(f"{a.batch}: structure.rule is not {r3_confirm.RULE}; nothing to do")
        return
    db = DB(batch_dir(a.batch) / "tables.db")
    agree = cfg["structure"]["agree"]
    pagecheck.TEXT = bool(cfg["structure"].get("text_check", False))
    n = Counter()
    for t in db.tables():
        if t["status"] in ("skipped", "not_table", "reviewed", "exported"):
            continue
        rec = json.loads(db.page(t["page"])["rec"])
        x = repair_table(db, t, rec, agree)
        if x is None:
            db.c.execute("DELETE FROM results WHERE tbl=? AND source='repair'", (t["id"],))
            db.c.commit()
            continue
        db.put(t["id"], "repair", x["confirm"]["confirmed"], x)
        n[("confirmed: " if x["confirm"]["confirmed"] else "not confirmed: ") + " + ".join(
            k.split(" (")[0] for k in x["kinds"])] += 1
    for k, v in sorted(n.items(), key=lambda kv: -kv[1]):
        print(f"{v:4d}  {k}")


if __name__ == "__main__":
    main()
