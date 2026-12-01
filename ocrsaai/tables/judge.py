"""Second check after review (the training team asked for 50 pages checked by two people; with one reviewer, a
model is the second check): on judge.pages random finished pages, a model compares each table image with
its saved label and lists the cells it thinks are wrong.

  python -m ocrsaai.tables.judge batch2 [--pages 50] [--set judge.model=...]

A table the judge agrees with keeps its status. A table with judge findings goes back to review
(status needs_review) with one "judge" flag per cell, showing the judge's reading as a choice; the person
decides, so the judge never changes a label by itself. Results are stored as source "judge" (cost counts
toward the batch budget); a table is never judged twice. The batch report gives the agreement rate.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import re
import time

import httpx

from . import grid
from .common import add_cfg_args, batch_dir, load_cfg
from .db import DB
from .gemini import Budget, Caller, data_url

log = logging.getLogger("judge")
DONE = ("reviewed", "auto_ok")
PROMPT = """You check an OCR training label against the table image. The label lists every cell of the table as
"row,column: text" (rows and columns counted from 1 in the table's reading order; a right-to-left table starts
each row at its rightmost cell). Merged cells appear once, at their first row and column.

Compare every cell with the image. A cell is wrong when its text differs from what is printed in any way:
a digit, a separator (, . ٫ ٬), a bracket, %, a dash, a dot, a letter, a hamza, a space between words, or text
from a neighbouring cell. Also say whether rows or columns are missing, extra, merged or split.

Answer only with JSON:
{"structure_ok": true or false, "structure_note": "", "wrong": [{"cell": "row,column", "printed": "the exact printed text"}]}
An empty "wrong" list means every cell is right.

Label (direction: {DIR}):
{LABEL}"""


def label_lines(g: dict) -> str:
    return "\n".join(f"{c['r'] + 1},{c['c'] + 1}: {c['text']}" for c in sorted(g["cells"], key=lambda c: (c["r"], c["c"])))


def parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except ValueError:
        return None


async def judge_one(caller: Caller, db: DB, t) -> None:
    try:
        await _judge_one(caller, db, t)
    except Exception as e:  # one broken table must never stop the others
        db.put(t["id"], "judge", False, None, error=f"error: {str(e)[:300]}")


async def _judge_one(caller: Caller, db: DB, t) -> None:
    t0 = time.time()
    final = json.loads(t["final"])
    g = grid.from_cells(final)
    text = PROMPT.replace("{DIR}", "right to left" if final.get("dir") == "rtl" else "left to right")
    a = await caller.ask(text.replace("{LABEL}", label_lines(g)), data_url(t["crop"]), max_tokens=8000)
    if "error" in a:
        db.put(t["id"], "judge", False, None, error=a["error"], usd=a["usd"], seconds=time.time() - t0)
        return
    j = parse(a["text"])
    if j is None:
        db.put(t["id"], "judge", False, {"raw": a["text"][:2000]}, error="bad_json", usd=a["usd"],
               seconds=time.time() - t0)
        return
    by = {(c["r"], c["c"]): c for c in g["cells"]}
    flags = []
    for w in j.get("wrong") or []:
        try:
            r, c = (int(x) - 1 for x in str(w.get("cell", "")).split(","))
        except ValueError:
            continue
        cell = by.get((r, c))
        if cell is None or (w.get("printed") or "").strip() == cell["text"].strip():
            continue
        flags.append({"r": r, "c": c, "kind": "judge", "note": f"second check reads: {w.get('printed', '')}",
                      "choice": w.get("printed", "")})
    if j.get("structure_ok") is False:
        flags.append({"kind": "judge", "note": "second check: " + (j.get("structure_note") or "rows or columns look wrong")})
    db.put(t["id"], "judge", True, {"result": j, "flags": flags, "model": caller.cfg["model"]}, usd=a["usd"],
           seconds=time.time() - t0)
    if flags:
        old = [f for f in json.loads(t["flags"] or "[]") if isinstance(f, dict) and f.get("kind") != "judge"]
        db.set_table(t["id"], status="needs_review", flags=old + flags)


async def run(batch: str, cfg: dict, pages: int) -> None:
    jc = cfg["judge"]
    db = DB(batch_dir(batch) / "tables.db")
    done_pages = []
    for p in db.pages():
        if json.loads(p["rec"]).get("reserve") or p["status"] == "skipped":
            continue
        st = [r["status"] for r in db.c.execute("SELECT status FROM tables WHERE page=?", (p["id"],))]
        if st and all(s in DONE + ("skipped", "not_table") for s in st) and any(s in DONE for s in st):
            done_pages.append(p["id"])
    already = {r["page"] for r in db.c.execute(
        "SELECT DISTINCT t.page FROM tables t JOIN results r ON r.tbl = t.id WHERE r.source = 'judge'")}
    want = max(0, pages - len(already))
    pool = sorted(set(done_pages) - already)
    pick = random.Random(jc["seed"]).sample(pool, min(want, len(pool)))
    todo = [t for pid in pick for t in db.c.execute("SELECT * FROM tables WHERE page=? AND status IN (?, ?) "
                                                     "AND final IS NOT NULL", (pid, *DONE))]
    budget = Budget(db, cfg["gemini"]["budget_usd"])
    log.info("judge: %d pages already checked, %d new pages, %d tables; %.2f USD spent so far", len(already),
             len(pick), len(todo), budget.spent)
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "X-Title": "ocrsaai-tables-judge"}
    async with httpx.AsyncClient(timeout=600, headers=headers) as client:
        caller = Caller(client, asyncio.Semaphore(jc["concurrency"]), budget, jc)
        await asyncio.gather(*(judge_one(caller, db, t) for t in todo))
    res = [db.get(t["id"], "judge") for t in todo]
    agree = sum(1 for r in res if r and r["ok"] and not r["data"]["flags"])
    log.info("judge: %d tables agree with the label, %d sent back to review, %d failed; %.2f USD spent in total",
             agree, sum(1 for r in res if r and r["ok"] and r["data"]["flags"]),
             sum(1 for r in res if not (r and r["ok"])), budget.spent)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--pages", type=int, default=0, help="default judge.pages")
    add_cfg_args(ap)
    a = ap.parse_args()
    cfg = load_cfg(a.batch, a.sets)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    asyncio.run(run(a.batch, cfg, a.pages or cfg["judge"]["pages"]))


if __name__ == "__main__":
    main()
