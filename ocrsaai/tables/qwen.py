"""Structure source 4: Qwen3.5-9B (local, vLLM service qwen35t on port 8003) writes the table as HTML, with the
same prompt as Gemini. Only tables the structure vote left as "needs_qwen" are read.

  python -m ocrsaai.tables.qwen batch2          # with the qwen35t server running (./tables.sh does this)

Result: source "qwen" = {html, grid}; a loop or cut answer is stored as not ok (error "loop"), so the vote
goes on without it. Afterwards the structure step runs again for those tables.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import time

import httpx

from . import grid
from .common import add_cfg_args, batch_dir, load_cfg
from .db import DB
from .gemini import PROMPTS, data_url

log = logging.getLogger("qwen")
URL = "http://127.0.0.1:8003/v1"


async def wait_ready(client: httpx.AsyncClient, max_wait: int = 2400) -> None:
    t0 = time.time()
    while time.time() - t0 < max_wait:
        try:
            r = await client.get(f"{URL}/models")
            if r.status_code == 200 and any(m["id"] == "qwen35" for m in r.json()["data"]):
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(5)
    raise TimeoutError("qwen35t server not ready")


async def read_one(client, sem, db: DB, t, max_tokens: int) -> None:
    body = {"model": "qwen35", "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url(t["crop"])}},
                {"type": "text", "text": PROMPTS["t1"]}]}]}
    t0 = time.time()
    async with sem:
        try:
            r = await client.post(f"{URL}/chat/completions", json=body)
            r.raise_for_status()
            ch = r.json()["choices"][0]
        except (httpx.HTTPError, KeyError, ValueError) as e:
            db.put(t["id"], "qwen", False, None, error=f"call_failed: {str(e)[:200]}", seconds=time.time() - t0)
            return
    text, finish = ch["message"].get("content") or "", ch.get("finish_reason")
    h = grid.extract_table(text)
    if not h:
        db.put(t["id"], "qwen", False, {"raw": text[:2000], "finish": finish}, error="no_table",
               seconds=time.time() - t0)
        return
    g = grid.from_html(h)
    loop = finish == "length" or grid.repeated_rows(g)
    db.put(t["id"], "qwen", not loop, {"html": h, "grid": g, "finish": finish}, error="loop" if loop else "",
           seconds=time.time() - t0)


async def run(batch: str, cfg: dict) -> None:
    db = DB(batch_dir(batch) / "tables.db")
    todo = [t for t in db.tables("needs_qwen") if not db.get(t["id"], "qwen")]
    log.info("qwen: %d tables", len(todo))
    if not todo:
        return
    async with httpx.AsyncClient(timeout=900) as client:
        await wait_ready(client)
        sem = asyncio.Semaphore(8)
        await asyncio.gather(*(read_one(client, sem, db, t, cfg["qwen"]["max_tokens"]) for t in todo))
    ok = sum(1 for t in todo if db.done(t["id"], "qwen"))
    log.info("qwen: %d of %d tables read", ok, len(todo))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    add_cfg_args(ap)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    asyncio.run(run(a.batch, load_cfg(a.batch, a.sets)))


if __name__ == "__main__":
    main()
