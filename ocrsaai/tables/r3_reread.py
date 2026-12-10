"""Gemini re-reads with a hint, the second step of the automatic correction of R3 tables (T, 10 December 2026): a
table that is not machine-confirmed after the free repairs (r3_repair.py, then decide.py) and is not on T's pages
(r3_queue.py) is read once more by Gemini with what the checks found wrong; one that is still not confirmed after
that is left out of the delivery with its reason, never delivered unconfirmed.

  python -m ocrsaai.tables.r3_reread <batch>          (./tables_r3.sh <batch> reread)  the plan and its cost only
  python -m ocrsaai.tables.r3_reread <batch> --run    paid calls, under the hard caps below

Without --run nothing is called: the plan lists each table that would be read, its hint and the cost estimate (the
table's first Gemini cost, the batch's mean for a table without one), and each table left out with why. --run calls
only while reread.max_usd (tables.yaml, default 0: no call at all) is not spent, counting every earlier re-read of
the batch, and reads at most reread.max_tables tables. A paid call needs T's go-ahead (AGENTS.md).

Which tables: status not machine_confirmed, not saved by a person, not skipped or not_table, not queued for T, not
re-read before, and blocked by something a second read can change: the structure rule's reason (no Gemini grid, rows
that do not add up, a page check contradiction, the direction, the column order, no second source agreeing, the vote
choosing another grid) or the red flags of Gemini's own answer (a character loop, a cut answer, a cell marked
unreadable, digits that differ from the PDF). Tables blocked only by totals that do not add up are left out (a total
printed that way is not a reading error), and so are tables with no decided result.

The hint (HINT_HEAD, then one line per finding): the page's direction ("the first column is at the right"), the
printed size (rows and columns of the PDF grid, else of PaddleOCR-VL's grid), that every row has the header's
column order (column order), that every row adds up to the column count with merged header cells spanning what they
span in print (rows, contradiction), the stretched-word line of gemini.RETRY_LINE (character loop), and for digits the
rows where they differ. The prompt is the batch's (gemini.prompt_version) with the hint after it; with prompt r3d
(T27, gemini.HINT_PROMPTS) its own direction line takes the place of the hint's (prompt). The call is a
whole-table read with the table's token cap (gemini.token_cap). The answer goes to result "gemini_reread" (the first
"gemini" answer is kept): {html, grid, hint, finish, model, prompt, usage, max_tokens}; an answer cut at the cap,
looping or with no table is stored not ok. Then ./tables_r3.sh <batch> repair and decide take a confirmed re-read
(r3_repair.py tries it like Gemini's first grid).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections import Counter

import httpx

from . import gemini, grid
from .common import add_cfg_args, batch_dir, load_cfg
from .db import DB

HINT_HEAD = "\n\nChecks of this table against the page found the following; write the table so that it fits them:"
FIXABLE_STRUCTURE = ("no Gemini grid", "a row of Gemini's grid does not add up", "page check contradicts",
                     "direction", "column order", "no second source agrees", "the vote chose another grid",
                     "no row for the column order check")
FIXABLE_FLAGS = ("character loop", "cut at the token cap", "marked unreadable", "digits differ")


def wanted(t, d: dict, queued: bool) -> str | None:
    """None when the table is to be re-read, else why not."""
    if t["status"] in ("machine_confirmed", "skipped", "not_table", "reviewed", "exported"):
        return "not waiting"
    if queued:
        return "on T's pages"
    m = d.get("machine")
    if not m:
        return "no decided result with the structure rule"
    if not m.get("structure_confirmed"):
        why = m.get("why") or ""
        return None if why.startswith(FIXABLE_STRUCTURE) else f"structure: {why[:80]}"
    if any(any(k in b for k in FIXABLE_FLAGS) for b in m.get("blockers") or []):
        return None
    return "red flags a second read does not change: " + "; ".join(m.get("blockers") or [])[:120]


def hint(db: DB, t, d: dict) -> list[str]:
    m = d.get("machine") or {}
    why = " ".join([m.get("why") or ""] + (m.get("blockers") or []))
    out = []
    g = d.get("grid") or {}
    if g.get("dir") in ("rtl", "ltr"):
        out.append("The table reads " + ("right to left: its first column is at the right." if g["dir"] == "rtl"
                                         else "left to right: its first column is at the left."))
    size = None
    for src in ("pdfgrid", "pocrvl"):
        r = db.get(t["id"], src)
        x = (r or {}).get("data") or {}
        x = x.get("grid", x) if r and r["ok"] else {}
        if x.get("cells"):
            size = (x.get("n_rows") or grid.from_cells(x)["n_rows"], x.get("n_cols") or grid.from_cells(x)["n_cols"])
            break
    if size:
        out.append(f"The printed table has {size[0]} rows and {size[1]} columns.")
    if "column order" in why:
        out.append("Every row is written in the same column order as the header row.")
    if "does not add up" in why or "contradicts" in why or "another grid" in why:
        out.append("Every row adds up to the same number of columns; a merged header cell spans exactly the rows and "
                   "columns it spans in print (rowspan, colspan).")
    if "character loop" in why or "cut at the token cap" in why:
        out.append(gemini.RETRY_LINE.strip())
    rows = sorted({f["r"] + 1 for f in d.get("flags", []) if f.get("kind") == "digits" and f.get("r") is not None})
    if rows:
        out.append("Read the digits again in rows " + ", ".join(map(str, rows[:12])) + " (counted from the top).")
    return out


def plan(db: DB) -> tuple[list[dict], Counter]:
    queued = {r["tbl"] for r in db.c.execute("SELECT tbl FROM results WHERE source='queue'")}
    first_usd = [r["usd"] for r in db.c.execute("SELECT usd FROM results WHERE source='gemini' AND usd > 0")]
    mean = sum(first_usd) / len(first_usd) if first_usd else 0.0
    todo, left = [], Counter()
    for t in db.tables():
        d = (db.get(t["id"], "decided") or {}).get("data") or {}
        why = wanted(t, d, t["id"] in queued)
        if why == "not waiting":
            continue
        if db.get(t["id"], "gemini_reread"):
            left["re-read before, still not confirmed"] += 1
            continue
        if why:
            left[why.split(":")[0]] += 1
            continue
        usd = (db.get(t["id"], "gemini") or {}).get("usd") or mean
        todo.append({"id": t["id"], "hint": hint(db, t, d), "usd": round(usd, 4), "dir": (d.get("grid") or {}).get("dir"),
                     "why": (d.get("machine") or {}).get("why")})
    return todo, left


class Budget:
    """The re-read cap: every re-read cost already stored for the batch counts."""

    def __init__(self, db: DB, limit: float):
        self.limit, self.spent = limit, db.cost("gemini_reread")

    def ok(self) -> bool:
        return self.spent < self.limit


def prompt(prompt_version: str, direction: str | None, lines: list[str]) -> str:
    """The batch's prompt with the hint. A prompt version that carries the direction itself (gemini.HINT_PROMPTS,
    r3d) gets its own direction line, and the hint's direction line is left out."""
    if prompt_version in gemini.HINT_PROMPTS:
        lines = [x for x in lines if not x.startswith("The table reads ")]
        base = gemini.prompt_text(prompt_version, direction)
    else:
        base = gemini.PROMPTS[prompt_version]
    return base + HINT_HEAD + "".join("\n- " + x for x in lines) if lines else base


async def read_one(caller, db: DB, t, prompt_version: str, lines: list[str], direction: str | None = None) -> None:
    t0 = time.time()
    cap = gemini.token_cap(db, t, caller.cfg)
    text = prompt(prompt_version, direction, lines)
    a = await caller.ask(text, gemini.data_url(t["crop"]), max_tokens=cap)
    meta = {"hint": lines, "model": caller.cfg["model"], "prompt": prompt_version, "max_tokens": cap}
    if "error" in a:
        db.put(t["id"], "gemini_reread", False, meta, error=a["error"], usd=a["usd"], seconds=time.time() - t0)
        return
    meta.update({"finish": a["finish"], "usage": a["usage"]})
    h = grid.extract_table(a["text"])
    if not h:
        db.put(t["id"], "gemini_reread", False, {**meta, "raw": a["text"][:4000]}, error="no_table", usd=a["usd"],
               seconds=time.time() - t0)
        return
    g = gemini.parse(h, prompt_version)
    bad = "length" if a["finish"] == "length" else "loop" if grid.repeated_rows(g) else ""
    db.put(t["id"], "gemini_reread", not bad, {**meta, "html": h, "grid": g}, error=bad, usd=a["usd"],
           seconds=time.time() - t0)


async def run(db: DB, cfg: dict, todo: list[dict]) -> None:
    gcfg, rcfg = cfg["gemini"], cfg.get("reread") or {}
    budget = Budget(db, float(rcfg.get("max_usd", 0)))
    todo = todo[:int(rcfg.get("max_tables", 0))]
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "X-Title": "ocrsaai-tables"}
    async with httpx.AsyncClient(timeout=600, headers=headers) as client:
        caller = gemini.Caller(client, asyncio.Semaphore(gcfg["concurrency"]), budget, gcfg)
        await asyncio.gather(*(read_one(caller, db, db.table(x["id"]), gcfg["prompt_version"], x["hint"], x["dir"])
                               for x in todo))
    print(f"re-read {len(todo)} tables, {budget.spent:.2f} USD spent on re-reads in this batch")


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--run", action="store_true", help="make the paid calls, under reread.max_usd and max_tables")
    add_cfg_args(ap)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.batch, a.sets, save=False)
    db = DB(batch_dir(a.batch) / "tables.db")
    todo, left = plan(db)
    rcfg = cfg.get("reread") or {}
    usd = sum(x["usd"] for x in todo)
    print(f"{a.batch}: {len(todo)} tables to re-read, about {usd:.2f} USD (caps: reread.max_usd "
          f"{rcfg.get('max_usd', 0)}, reread.max_tables {rcfg.get('max_tables', 0)})")
    for x in todo:
        print(f"  {x['id']}  ${x['usd']:.3f}  {x['why']}\n      " + "\n      ".join(x["hint"]))
    print("left out, not re-read:")
    for k, v in left.most_common():
        print(f"  {v:4d}  {k}")
    if a.run:
        if float(rcfg.get("max_usd", 0)) <= 0 or int(rcfg.get("max_tables", 0)) <= 0:
            raise SystemExit("reread.max_usd and reread.max_tables must be set above 0 for --run")
        asyncio.run(run(db, cfg, todo))
    return {"todo": todo, "left": dict(left), "usd": round(usd, 2)}


if __name__ == "__main__":
    main()
