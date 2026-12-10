"""Cell reading with the local voters (Nuqta = A, AIN = B), only for cells the cheap sources did not settle.

  uv run --with httpx --with opencv-python-headless --with numpy --with pyyaml \
      python -m ocrsaai.tables.cells batch2 --voter A      # with the nuqta server running (port 8001)

A cell is skipped when it is a number whose digits from Gemini match the digits in the PDF text layer under
the cell (two independent sources), or when it is empty in both Gemini and the PDF. Every other cell is cut
from the upright table crop (3 px margin, scaled up to 64 px high when smaller) and read once.
Result: source "cells<V>" = {"r,c": text or null}.
--only <table id> ... reads those tables again even when they were read before (their grid changed after a
Gemini re-read); without it a table already read is skipped.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re

import cv2
import yaml

from .common import REPO, add_cfg_args, batch_dir, load_cfg, local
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
    if "gemini" not in cell:
        return False  # Gemini's grid did not match: an empty slot here means "not read", not "empty"
    t = cell["gemini"]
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


def text_lines(crop) -> list[tuple[int, int]]:
    """Row ranges of the text lines in a cell crop, from the ink profile (Otsu threshold). Gaps of 2 px or
    more between inked rows split lines; slivers under 4 px (rules, dots) join the line above."""
    import numpy as np
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # ignore ruling lines: rows inked across (almost) the whole width
    prof = bw.sum(axis=1)
    w = bw.shape[1]
    ink = (prof > max(1, 0.01 * w)) & (prof < 0.95 * w)
    lines, start, gap = [], None, 0
    for y, on in enumerate(ink):
        if on:
            if start is None:
                start = y
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= 2:
                lines.append((start, y - gap + 1))
                start, gap = None, 0
    if start is not None:
        lines.append((start, len(ink) - gap))
    merged: list[list[int]] = []
    for a, b in lines:
        if merged and (b - a < 4 or merged[-1][1] - merged[-1][0] < 4):
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= 4]


def cell_pieces(img, box, ccfg: dict) -> list:
    """The cell crop, or one crop per text line when the cell holds several lines (AIN reads only the first
    line of a tall crop, and Nuqta stops at max_tokens on long paragraphs). Each piece is scaled up to
    cells.min_height when smaller."""
    H, W = img.shape[:2]
    m = ccfg["margin_px"]
    x0, y0, x1, y1 = box
    x0, y0 = int(max(0, x0 - m)), int(max(0, y0 - m))
    x1, y1 = int(min(W, x1 + m)), int(min(H, y1 + m))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return []
    crop = img[y0:y1, x0:x1]
    pieces = [crop]
    if ccfg.get("split_lines"):
        lines = text_lines(crop)
        if len(lines) >= 2:
            pieces = [crop[max(0, a - 3):min(crop.shape[0], b + 3)] for a, b in lines]
    out = []
    for p in pieces:
        if p.shape[0] < ccfg["min_height"]:
            f = ccfg["min_height"] / p.shape[0]
            p = cv2.resize(p, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        out.append(p)
    return out


async def run(batch: str, voter: str, limit: int, ccfg: dict, only: list[str] | None = None) -> None:
    from ocrsaai.voters.vllm_rec import VLLMRec
    cfg = yaml.safe_load(open(REPO / "config.yaml"))
    vcfg, vlm = cfg["voters"][voter], cfg["vlm"]
    rec = VLLMRec(vcfg, vlm)
    await rec.wait_ready(vlm["server_wait_s"])
    db = DB(batch_dir(batch) / "tables.db")
    src = f"cells{voter}"
    tables = [t for t in db.tables() if t["status"] in ("structured", "needs_review")
              and (t["id"] in only if only else not db.done(t["id"], src))]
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

        async def one(c):
            pieces = cell_pieces(img, c["box"], ccfg)
            if not pieces:
                return None
            texts = await asyncio.gather(*(rec.recognize_one(p, max_tokens=ccfg["max_tokens"]) for p in pieces))
            if any(x is None for x in texts):
                return None
            return " ".join(x.strip() for x in texts if x.strip())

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
    ap.add_argument("--only", nargs="*", default=[], help="read these tables again, even when already read")
    add_cfg_args(ap)
    a = ap.parse_args()
    cfg = load_cfg(a.batch, a.sets)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    asyncio.run(run(a.batch, a.voter, a.limit, cfg["cells"], a.only))


if __name__ == "__main__":
    main()
