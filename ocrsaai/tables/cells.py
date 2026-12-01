"""Cell reading with the local voters (Nuqta = A, AIN = B), only for cells the cheap sources did not settle.

  uv run --with httpx --with opencv-python-headless --with numpy --with pyyaml \
      python -m ocrsaai.tables.cells batch1 --voter A      # with the nuqta server running (port 8001)

A cell is skipped when it is a number whose digits from Gemini match the digits in the PDF text layer under
the cell (two independent sources), or when it is empty in both Gemini and the PDF. Every other cell is cut
from the upright table crop (3 px margin, scaled up to 64 px high when smaller) and read once.
Result: source "cells<V>" = {"r,c": text or null}.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re

import cv2
import yaml

from .common import REPO, batch_dir, local
from .db import DB
from .pdftext import digits_key

NUMERIC = re.compile(r"^[\s\d٠-٩۰-۹.,٫٬%()+\-–−]+$")


def pdf_digits(db: DB, tid: str) -> dict:
    r = db.get(tid, "pdfgrid")
    if not (r and r["ok"]):
        return {}
    return {(c["r"], c["c"]): "".join(c.get("digits") or []) for c in r["data"]["cells"]}


def settled_without_gpu(cell: dict, pdf: dict, pdf_supported: bool) -> bool:
    if not pdf_supported:
        return False
    d = pdf.get((cell["r"], cell["c"]))
    if d is None:
        return False
    t = cell.get("gemini", cell.get("text", ""))
    if not t.strip() and not d:
        return True
    return bool(t.strip()) and bool(NUMERIC.match(t)) and digits_key(t) in (d, d[::-1]) and bool(d)


def todo_cells(db: DB, t) -> list[dict]:
    s = db.get(t["id"], "structure")
    if not (s and s["ok"]):
        return []
    g = s["data"]["grid"]
    pdf = pdf_digits(db, t["id"])
    sup = "pdfgrid" in (s["data"].get("support") or [])
    return [c for c in g["cells"] if c.get("box") and not settled_without_gpu(c, pdf, sup)]


async def run(batch: str, voter: str, limit: int) -> None:
    from ocrsaai.voters.vllm_rec import VLLMRec
    cfg = yaml.safe_load(open(REPO / "config.yaml"))
    vcfg, vlm = cfg["voters"][voter], cfg["vlm"]
    rec = VLLMRec(vcfg, vlm)
    await rec.wait_ready(vlm["server_wait_s"])
    db = DB(batch_dir(batch) / "tables.db")
    src = f"cells{voter}"
    tables = [t for t in db.tables() if t["status"] in ("structured", "needs_review") and not db.done(t["id"], src)]
    if limit:
        tables = tables[:limit]
    log = logging.getLogger("cells")
    total = 0
    for i, t in enumerate(tables, 1):
        cells = todo_cells(db, t)
        img = cv2.imread(str(local(t["crop"])))
        if img is None:
            db.put(t["id"], src, False, None, error="crop missing")
            continue
        H, W = img.shape[:2]

        async def one(c):
            x0, y0, x1, y1 = c["box"]
            x0, y0 = int(max(0, x0 - 3)), int(max(0, y0 - 3))
            x1, y1 = int(min(W, x1 + 3)), int(min(H, y1 + 3))
            if x1 - x0 < 4 or y1 - y0 < 4:
                return None
            crop = img[y0:y1, x0:x1]
            if crop.shape[0] < 64:
                f = 64 / crop.shape[0]
                crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
            return await rec.recognize_one(crop, max_tokens=256)

        texts = await asyncio.gather(*(one(c) for c in cells))
        out = {f"{c['r']},{c['c']}": tx for c, tx in zip(cells, texts)}
        failed = sum(1 for v in texts if v is None)
        db.put(t["id"], src, failed == 0, out, error=f"{failed} cells failed" if failed else "")
        total += len(cells)
        if i % 10 == 0:
            log.info("%s: %d/%d tables, %d cells read", src, i, len(tables), total)
    await rec.close()
    log.info("%s: done, %d tables, %d cells read", src, len(tables), total)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--voter", required=True, choices=["A", "B"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    asyncio.run(run(a.batch, a.voter, a.limit))


if __name__ == "__main__":
    main()
