"""Cuts every table of a batch out of its page image and registers it in tables.db.

  uv run --with opencv-python-headless --with numpy python -m ocrsaai.tables.crops batch2

A table id is <page id>_t<k>, k in reading order (top to bottom, then right to left). Boxes come from the
layout scan (its own render size) and are scaled to the page image. Each crop keeps a margin (crops.margin_share
of the table size, at least crops.margin_min_px) so edge cells are not cut. Crops for models are at most
crops.max_side px on the long side;
the full-resolution box is stored so labels map back to the original page.
On born-digital pages the direction of the PDF glyphs inside each box is stored as source "pdf_orient"; tsr.py
trusts it over the orientation model (which turned 29 tables of batch 1 by 180 degrees; the 24 born-digital ones are upright by their glyphs).
R3 page rows (r3_pick.py) may carry image (absolute path of the page image, used instead of the mining image)
and table_inventory {"<k>": {...}}, stored per table as source "inventory" (the review page pre-fills its styling
boxes and the mirror box from it).
"""
from __future__ import annotations

import argparse

import cv2

from .common import SOURCES, add_cfg_args, batch_dir, load_cfg, local, read_jsonl
from .db import DB


def pdf_orientation(pdf_path: str, page_no: int, boxes_img: list, img_size) -> list:
    """Per table box: the orientation label the PDF text implies ("0", "90", "180", "270", same meaning as the
    orientation model: "90" = the content is turned 90 degrees clockwise), or None without a text layer.
    Taken from the direction of the glyphs (their text matrix), by majority."""
    import math
    from collections import Counter
    from .pdftext import open_page
    W, H = img_size
    out = []
    try:
        with open_page(pdf_path, page_no) as pg:
            if (pg.rotation or 0) % 360:
                return [None] * len(boxes_img)
            sx, sy = float(pg.width) / W, float(pg.height) / H
            for b in boxes_img:
                r = pg.crop((max(0, b[0] * sx), max(0, b[1] * sy), min(pg.width, b[2] * sx), min(pg.height, b[3] * sy)))
                ang = Counter(round(math.degrees(math.atan2(c["matrix"][1], c["matrix"][0])) / 90) * 90 % 360
                              for c in r.chars if c["text"].strip())
                if sum(ang.values()) < 10:
                    out.append(None)
                    continue
                a = ang.most_common(1)[0][0]
                out.append({0: "0", 270: "90", 90: "270", 180: "180"}[a])
    except Exception:
        return [None] * len(boxes_img)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    add_cfg_args(ap)
    a = ap.parse_args()
    cc = load_cfg(a.batch, a.sets)["crops"]
    bd = batch_dir(a.batch)
    db = DB(bd / "tables.db")
    (bd / "crops").mkdir(exist_ok=True)
    n = 0
    for pg in read_jsonl(bd / "pages.jsonl"):
        img_p = local(pg["image"]) if pg.get("image") else SOURCES[pg["source"]] / "images" / f"{pg['id']}.png"
        img = cv2.imread(str(img_p))
        if img is None:
            db.add_page(pg, status="failed", error=f"page image missing: {img_p.name}")
            continue
        H, W = img.shape[:2]
        lw, lh = pg["layout_wh"]
        sx, sy = W / lw, H / lh
        db.add_page(pg, status="new", image=str(img_p), size=[W, H])
        boxes = sorted(pg["tables_layout"], key=lambda b: (round(b[1] / 40), -b[2]))
        boxes_img = []
        for k, b in enumerate(boxes):
            x0, y0, x1, y1 = b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy
            mx = max(cc["margin_min_px"], cc["margin_share"] * (x1 - x0))
            my = max(cc["margin_min_px"], cc["margin_share"] * (y1 - y0))
            x0, y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
            x1, y1 = int(min(W, x1 + mx)), int(min(H, y1 + my))
            crop = img[y0:y1, x0:x1]
            s = min(1.0, cc["max_side"] / max(crop.shape[:2]))
            if s < 1:
                crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            tid = f"{pg['id']}_t{k}"
            out = bd / "crops" / f"{tid}.png"
            cv2.imwrite(str(out), crop)
            db.add_table(tid, pg["id"], k, [x0, y0, x1, y1], str(out), s)
            boxes_img.append((tid, [x0, y0, x1, y1]))
            inv = (pg.get("table_inventory") or {}).get(str(k))
            if inv:
                db.put(tid, "inventory", True, inv)
            n += 1
        if not pg.get("scan"):
            for (tid, _), lab in zip(boxes_img, pdf_orientation(str(local(pg["pdf"])), pg["page"],
                                                                [b for _, b in boxes_img], (W, H))):
                if lab is not None:
                    db.put(tid, "pdf_orient", True, {"label": lab})
    print(f"{n} tables cut from {len(read_jsonl(bd / 'pages.jsonl'))} pages")


if __name__ == "__main__":
    main()
