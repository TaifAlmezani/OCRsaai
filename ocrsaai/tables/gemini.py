"""Gemini (through OpenRouter) reads each table crop and writes it as HTML: structure and cell text in one call.

  uv run --with httpx --with opencv-python-headless --with numpy python -m ocrsaai.tables.gemini batch1 \
      [--only <table id> ...] [--limit N] [--budget 30] [--effort low] [--concurrency 8]

Spending rules (docs: OpenRouter: spend little): one call per table; the answer is stored in tables.db under
source "gemini" with the model and prompt version, so a re-run only calls for tables whose answer is missing,
failed, or was made with another prompt; retries only for network errors, 429 and 5xx; a hard budget stop.
A loop (4+ identical rows, or the answer cut at max_tokens) marks the result `loop`; vote.py then asks again in
row bands. Broken HTML (rows of different width) is kept with its problems listed; vote.py decides.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import logging
import os
import time
from pathlib import Path

import httpx

from . import grid
from .common import batch_dir, local
from .db import DB

log = logging.getLogger("gemini")
MODEL = "google/gemini-3.1-pro-preview"
PROMPT_VERSION = "t1"
PROMPT = """Write the table in this image as one HTML table, for OCR training labels. Output only the HTML.

Rules:
1. Header rows go in <thead> as <th> cells. All other rows go in <tbody> as <td> cells. Row labels in the body stay <td>.
2. Write the cells of each row in the table's own reading order. If the table is laid out right to left (Arabic layout, first column on the right), start every row with its rightmost cell and write <table dir="rtl">. If it is laid out left to right, start with the leftmost cell and write <table> with no dir.
3. Merged cells: use rowspan and colspan exactly as printed. Write a merged cell once, in the first row and column it covers.
4. Copy every cell exactly as printed: the same digits (Arabic-Indic ٠١٢٣ or Latin 0123), thousands and decimal separators, brackets, %, dashes, dots, Latin words and units. Write text in logical (typed) order, not visual order. Do not translate, correct, normalise or add diacritics.
5. An empty cell is <td></td>. Never drop a cell.
6. The table title, unit lines above the table, and notes or sources below it are not part of the table. Leave them out.
7. If the image is turned sideways, read the table as if it were upright.
8. Use no CSS and no attributes other than dir, rowspan and colspan. No spaces or new lines between tags. No explanation."""


def data_url(path: str) -> str:
    return "data:image/png;base64," + base64.b64encode(local(path).read_bytes()).decode()


def max_tokens_for(n_cells_hint: int | None) -> int:
    # about 12 output tokens per cell plus room for thinking; capped so a loop stops early
    base = 4000
    if n_cells_hint:
        base = 2500 + 14 * n_cells_hint
    return int(min(24000, max(4000, base)))


class Budget:
    def __init__(self, db: DB, limit: float):
        self.db, self.limit = db, limit
        self.spent = db.cost("gemini") + db.cost("judge")

    def ok(self) -> bool:
        return self.spent < self.limit


async def read_one(client, sem, db, budget, t, effort, crop_path=None, source="gemini", extra="") -> None:
    try:
        await _read_one(client, sem, db, budget, t, effort, crop_path, source, extra)
    except Exception as e:  # one broken table must never stop the others
        db.put(t["id"], source, False, None, error=f"error: {str(e)[:300]}")


async def _read_one(client: httpx.AsyncClient, sem: asyncio.Semaphore, db: DB, budget: Budget, t, effort: str,
                    crop_path: str | None = None, source: str = "gemini", extra: str = "") -> None:
    async with sem:
        if not budget.ok():
            db.put(t["id"], source, False, None, error="budget_stop")
            return
        body = {
            "model": MODEL, "temperature": 0, "max_tokens": 16000,
            "reasoning": {"effort": effort}, "usage": {"include": True},
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": PROMPT + extra},
                {"type": "image_url", "image_url": {"url": data_url(crop_path or t["crop"])}},
            ]}],
        }
        t0, err, usd = time.time(), "", 0.0
        for attempt in range(4):
            try:
                r = await client.post("https://openrouter.ai/api/v1/chat/completions", json=body)
                if r.status_code == 429 or r.status_code >= 500:
                    raise httpx.HTTPStatusError(f"status {r.status_code}", request=r.request, response=r)
                r.raise_for_status()
                j = r.json()
                usd = float((j.get("usage") or {}).get("cost") or 0)
                budget.spent += usd
                ch = j["choices"][0]
                text = ch["message"].get("content") or ""
                finish = ch.get("finish_reason") or ch.get("native_finish_reason")
                h = grid.extract_table(text)
                if not h:
                    db.put(t["id"], source, False, {"raw": text[:4000], "finish": finish}, error="no_table",
                           usd=usd, seconds=time.time() - t0)
                    return
                g = grid.from_html(h)
                loop = finish == "length" or grid.repeated_rows(g)
                data = {"html": h, "grid": g, "finish": finish, "model": MODEL, "prompt": PROMPT_VERSION,
                        "effort": effort, "usage": j.get("usage")}
                db.put(t["id"], source, not loop, data, error="loop" if loop else "", usd=usd,
                       seconds=time.time() - t0)
                return
            except (httpx.HTTPError, KeyError, ValueError) as e:
                err = str(e)[:300]
                wait = (20 if "429" in err else 3) * 2 ** attempt
                log.warning("%s attempt %d failed: %s, waiting %ss", t["id"], attempt + 1, err, wait)
                await asyncio.sleep(wait)
        db.put(t["id"], source, False, None, error=f"call_failed: {err}", usd=usd, seconds=time.time() - t0)


async def run(batch: str, only: list[str], limit: int, budget_usd: float, effort: str, conc: int) -> None:
    db = DB(batch_dir(batch) / "tables.db")
    rows = [t for t in db.tables() if (not only or t["id"] in only)]
    todo = []
    for t in rows:
        r = db.get(t["id"], "gemini")
        if r and r["ok"] and (r["data"] or {}).get("prompt") == PROMPT_VERSION:
            continue
        if r and r["error"] == "loop" and (r["data"] or {}).get("prompt") == PROMPT_VERSION:
            continue  # handled by banded re-reads in vote.py, not by asking the same thing again
        todo.append(t)
    if limit:
        todo = todo[:limit]
    budget = Budget(db, budget_usd)
    log.info("gemini: %d tables to read, %.2f USD spent so far, budget %.2f", len(todo), budget.spent, budget_usd)
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "X-Title": "ocrsaai-tables"}
    sem = asyncio.Semaphore(conc)
    async with httpx.AsyncClient(timeout=600, headers=headers) as client:
        await asyncio.gather(*(read_one(client, sem, db, budget, t, effort) for t in todo))
    n_ok = sum(1 for t in rows if db.done(t["id"], "gemini"))
    log.info("gemini: %d of %d tables read, %.2f USD spent in total", n_ok, len(rows), budget.spent)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget", type=float, default=30.0)
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    asyncio.run(run(a.batch, a.only, a.limit, a.budget, a.effort, a.concurrency))


if __name__ == "__main__":
    main()
