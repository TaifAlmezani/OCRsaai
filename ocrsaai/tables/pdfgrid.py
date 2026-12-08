"""Structure source 1: the table grid from the PDF itself (ruling lines, else text positions), for born-digital
pages. Cell boxes are exact; cell text is kept only for digits (the Arabic text layer is not trusted).

  uv run --with pdfplumber --with opencv-python-headless --with numpy python -m ocrsaai.tables.pdfgrid batch1

Result in tables.db under source "pdfgrid": grid (cells in logical order for the table's direction, each with
its box in page-image pixels and the printed digits under it), strategy used ("lines" or "text").
The direction is the table's own hint when the page row has table_dirs (R3 pages: {"<k>": "rtl" | "ltr" |
"unsure"}, unsure is built right to left), else the page's direction_hint. grid.dir records it ("rtl" or None),
so structure.py can mirror the grid when it chooses the other direction.
"""
from __future__ import annotations

import argparse
import json
import time

from .common import batch_dir, local
from .db import DB
from .pdftext import NUM, digits_key, open_page


def _edges(vals: list[float], tol: float) -> list[float]:
    vals = sorted(vals)
    out: list[float] = []
    for v in vals:
        if not out or v - out[-1] > tol:
            out.append(v)
    return out


def _index(edges: list[float], v: float) -> int:
    return min(range(len(edges)), key=lambda i: abs(edges[i] - v))


def grid_from_cells(cells_bb: list[tuple], rtl: bool, tol: float = 3.0) -> dict:
    xs = _edges([b[0] for b in cells_bb] + [b[2] for b in cells_bb], tol)
    ys = _edges([b[1] for b in cells_bb] + [b[3] for b in cells_bb], tol)
    n_cols, n_rows = len(xs) - 1, len(ys) - 1
    cells = []
    for b in cells_bb:
        c0, c1 = _index(xs, b[0]), _index(xs, b[2])
        r0, r1 = _index(ys, b[1]), _index(ys, b[3])
        if c1 <= c0 or r1 <= r0:
            continue
        c = (n_cols - c1) if rtl else c0
        cells.append({"r": r0, "c": c, "rs": r1 - r0, "cs": c1 - c0, "th": False, "text": "", "box": list(b)})
    return {"dir": "rtl" if rtl else None, "cells": cells, "n_rows": n_rows, "n_cols": n_cols, "problems": []}


def table_hint(rec: dict, k: int) -> str | None:
    """The direction hint of table k: its own entry in table_dirs when the page row has one, else direction_hint."""
    dirs = rec.get("table_dirs")
    if dirs and str(k) in dirs:
        return dirs[str(k)]
    return rec.get("direction_hint")


def read_table(pdf_path: str, page_no: int, box_img, img_size, rtl: bool) -> dict | None:
    W, H = img_size
    with open_page(pdf_path, page_no) as pg:
        if (pg.rotation or 0) % 360 or not pg.chars:
            return None
        sx, sy = float(pg.width) / W, float(pg.height) / H
        bb = (max(0, box_img[0] * sx), max(0, box_img[1] * sy), min(pg.width, box_img[2] * sx),
              min(pg.height, box_img[3] * sy))
        region = pg.crop(bb)
        best = None
        for strat in ("lines", "text"):
            ts = {"vertical_strategy": strat, "horizontal_strategy": strat}
            if strat == "text":
                ts.update({"min_words_vertical": 2, "min_words_horizontal": 1})
            try:
                found = region.find_tables(table_settings=ts)
            except Exception:
                found = []
            if not found:
                continue
            t = max(found, key=lambda t: (t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1]))
            if len(t.cells) >= 4:
                best = (strat, t)
                break
        if not best:
            return None
        strat, t = best
        g = grid_from_cells([tuple(c) for c in t.cells], rtl)
        # digits under each cell, from the text layer
        for c in g["cells"]:
            x0, y0, x1, y1 = c["box"]
            try:
                txt = region.crop((x0, y0, x1, y1)).extract_text() or ""
            except Exception:
                txt = ""
            c["digits"] = [digits_key(m) for m in NUM.findall(txt) if digits_key(m)]
            c["box"] = [round(x0 / sx), round(y0 / sy), round(x1 / sx), round(y1 / sy)]
        g["strategy"] = strat
        return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    db = DB(batch_dir(a.batch) / "tables.db")
    n_ok = n = 0
    for t in db.tables():
        if not a.redo and db.get(t["id"], "pdfgrid"):
            continue
        p = db.page(t["page"])
        rec = json.loads(p["rec"])
        n += 1
        t0 = time.time()
        if rec.get("scan"):
            db.put(t["id"], "pdfgrid", False, None, error="scan")
            continue
        rtl = table_hint(rec, t["k"]) != "ltr"
        try:
            g = read_table(str(local(rec["pdf"])), rec["page"], json.loads(t["box"]), json.loads(p["size"]), rtl)
        except Exception as e:
            db.put(t["id"], "pdfgrid", False, None, error=f"error: {str(e)[:200]}")
            continue
        if g is None:
            db.put(t["id"], "pdfgrid", False, None, error="no_grid", seconds=time.time() - t0)
        else:
            n_ok += 1
            db.put(t["id"], "pdfgrid", True, g, seconds=time.time() - t0)
    print(f"pdfgrid: {n_ok} of {n} tables got a grid")


if __name__ == "__main__":
    main()
