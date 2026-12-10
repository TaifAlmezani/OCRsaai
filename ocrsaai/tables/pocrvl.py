"""Structure source for the R3 structure rule (structure.rule r3v2): PaddleOCR-VL-1.6 (Apache-2.0, 0.9B; vLLM service
pocrvl on port 8005, weights in DATA_ROOT/hf, no download) reads each table crop with its own prompt
"Table Recognition:".

  ./tables_r3.sh <batch> pocrvl [--redo] [--limit N]     (starts and stops the pocrvl server; one model on the GPU)

The model answers in OTSL: per row, <fcel>text or <ecel> opens a cell, <lcel> joins the cell to its left, <ucel> to
the one above, <xcel> to both; <nl> ends a row. Cells come in page order, left to right, so the grid is stored left to
right ("order": "ltr") and r3_confirm.py mirrors it for a right-to-left table before comparing, as the vote does with
SLANeXt. All cells are stored as th false (OTSL has no header mark); only the shape is used.
An answer cut at the length limit (finish "length", T20: 11 of 304, for example a 353-row loop) counts as no answer:
stored as not ok with error "length". A call that fails is stored as not ok with error "call_failed: ...".
Result source "pocrvl": {grid, finish, raw (cut to 20,000 characters), order}. No other source is changed. Tables
skipped or answered "not a table" are left out.
T20 measured it on 304 tables: about 1.5 s a table with 8 at once; on tables where it agrees with Gemini (0.95 or
more) Gemini was right 9 of 10 times; it is a poor contradicter (it often adds an edge row or column), so it only
confirms (r3_confirm.py).
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import re
import time

import httpx

from . import grid
from .common import batch_dir
from .db import DB
from .gemini import data_url

log = logging.getLogger("pocrvl")
URL = "http://127.0.0.1:8005/v1"
MODEL = "pocrvl"
PROMPT = "Table Recognition:"
MAX_TOKENS = 12000
TOK = re.compile(r"<(fcel|ecel|lcel|ucel|xcel|nl)>")


def otsl_grid(s: str) -> dict:
    """The grid of an OTSL answer, cells in page order (left to right)."""
    rows, cur = [], []
    parts = TOK.split(s or "")
    for i in range(1, len(parts), 2):
        tok, text = parts[i], parts[i + 1] if i + 1 < len(parts) else ""
        if tok == "nl":
            rows.append(cur)
            cur = []
        else:
            cur.append((tok, text.strip()))
    if cur:
        rows.append(cur)
    owner: dict = {}
    cells: list[dict] = []
    for r, row in enumerate(rows):
        for c, (tok, text) in enumerate(row):
            left, up = owner.get((r, c - 1)), owner.get((r - 1, c))
            if tok in ("fcel", "ecel") or (tok == "lcel" and left is None) or (tok in ("ucel", "xcel") and up is None):
                cells.append({"r": r, "c": c, "rs": 1, "cs": 1, "th": False, "text": text})
                owner[(r, c)] = len(cells) - 1
            elif tok == "lcel":
                owner[(r, c)] = left
                cells[left]["cs"] = max(cells[left]["cs"], c - cells[left]["c"] + 1)
            else:
                owner[(r, c)] = up
                cells[up]["rs"] = max(cells[up]["rs"], r - cells[up]["r"] + 1)
                if tok == "xcel":
                    cells[up]["cs"] = max(cells[up]["cs"], c - cells[up]["c"] + 1)
    return grid.from_cells({"dir": None, "cells": cells})


async def wait_ready(client: httpx.AsyncClient, max_wait: int = 1800) -> None:
    t0 = time.time()
    while time.time() - t0 < max_wait:
        try:
            r = await client.get(f"{URL}/models")
            if r.status_code == 200 and any(m["id"] == MODEL for m in r.json()["data"]):
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(5)
    raise TimeoutError("pocrvl server not ready")


async def read_one(client, sem, db: DB, t) -> None:
    body = {"model": MODEL, "temperature": 0, "max_tokens": MAX_TOKENS,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url(t["crop"])}},
                {"type": "text", "text": PROMPT}]}]}
    t0 = time.time()
    async with sem:
        try:
            r = await client.post(f"{URL}/chat/completions", json=body)
            r.raise_for_status()
            ch = r.json()["choices"][0]
        except (httpx.HTTPError, KeyError, ValueError) as e:
            db.put(t["id"], "pocrvl", False, None, error=f"call_failed: {str(e)[:200]}", seconds=time.time() - t0)
            return
    text, finish = ch["message"].get("content") or "", ch.get("finish_reason")
    data = {"raw": text[:20000], "finish": finish, "order": "ltr"}
    if finish == "length":
        db.put(t["id"], "pocrvl", False, data, error="length", seconds=time.time() - t0)
        return
    g = otsl_grid(text)
    db.put(t["id"], "pocrvl", bool(g["cells"]), {**data, "grid": g}, error="" if g["cells"] else "no_table",
           seconds=time.time() - t0)


async def run(batch: str, redo: bool, limit: int) -> None:
    db = DB(batch_dir(batch) / "tables.db")
    todo = [t for t in db.tables() if t["status"] not in ("skipped", "not_table")
            and (redo or not db.get(t["id"], "pocrvl"))]
    if limit:
        todo = todo[:limit]
    log.info("pocrvl: %d tables", len(todo))
    if not todo:
        return
    t0 = time.time()
    async with httpx.AsyncClient(timeout=900) as client:
        await wait_ready(client)
        sem = asyncio.Semaphore(8)
        await asyncio.gather(*(read_one(client, sem, db, t) for t in todo))
    ok = sum(1 for t in todo if db.done(t["id"], "pocrvl"))
    log.info("pocrvl: %d of %d tables read in %.0f s", ok, len(todo), time.time() - t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    asyncio.run(run(a.batch, a.redo, a.limit))


if __name__ == "__main__":
    main()
