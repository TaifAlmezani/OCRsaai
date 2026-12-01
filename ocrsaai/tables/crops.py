"""Cuts every table of a batch out of its page image and registers it in tables.db.

  uv run --with opencv-python-headless --with numpy python -m ocrsaai.tables.crops batch1

A table id is <page id>_t<k>, k in reading order (top to bottom, then right to left). Boxes come from the
layout scan (its own render size) and are scaled to the page image. Each crop keeps a margin of 2% of the
table size (at least 12 px) so edge cells are not cut. Crops for models are at most 2560 px on the long side;
the full-resolution box is stored so labels map back to the original page.
"""
from __future__ import annotations

import argparse

import cv2

from .common import SOURCES, batch_dir, read_jsonl
from .db import DB

MAX_SIDE = 2560


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    a = ap.parse_args()
    bd = batch_dir(a.batch)
    db = DB(bd / "tables.db")
    (bd / "crops").mkdir(exist_ok=True)
    n = 0
    for pg in read_jsonl(bd / "pages.jsonl"):
        img_p = SOURCES[pg["source"]] / "images" / f"{pg['id']}.png"
        img = cv2.imread(str(img_p))
        if img is None:
            db.add_page(pg, status="failed", error=f"page image missing: {img_p.name}")
            continue
        H, W = img.shape[:2]
        lw, lh = pg["layout_wh"]
        sx, sy = W / lw, H / lh
        db.add_page(pg, status="new", image=str(img_p), size=[W, H])
        boxes = sorted(pg["tables_layout"], key=lambda b: (round(b[1] / 40), -b[2]))
        for k, b in enumerate(boxes):
            x0, y0, x1, y1 = b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy
            mx, my = max(12, 0.02 * (x1 - x0)), max(12, 0.02 * (y1 - y0))
            x0, y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
            x1, y1 = int(min(W, x1 + mx)), int(min(H, y1 + my))
            crop = img[y0:y1, x0:x1]
            s = min(1.0, MAX_SIDE / max(crop.shape[:2]))
            if s < 1:
                crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            tid = f"{pg['id']}_t{k}"
            out = bd / "crops" / f"{tid}.png"
            cv2.imwrite(str(out), crop)
            db.add_table(tid, pg["id"], k, [x0, y0, x1, y1], str(out), s)
            n += 1
    print(f"{n} tables cut from {len(read_jsonl(bd / 'pages.jsonl'))} pages")


if __name__ == "__main__":
    main()
