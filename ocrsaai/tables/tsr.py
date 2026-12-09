"""GPU step in the paddle container: turns sideways table crops upright, then reads each table's structure with
a table-structure model (SLANeXt, wired or wireless as a table classifier decides).

  docker compose run --rm -T paddle python -m ocrsaai.tables.tsr batch1 [--redo] [--set tsr.crop_boxes=true]

Cell boxes: the model gives each box as a share of the crop's own width and height (its TableBoxEncode step runs
before the resize and pad), but PaddleX 3.7.2 decodes SLANeXt boxes by multiplying both axes by the crop's long
side. So the boxes are stretched on the short side to the length of the long side: in r3p1 a 753 x 205 crop has
boxes down to y = 713, and the furthest box edge lies at 1.0 to 3.8 times the crop on the short side and at 0.83 to
0.99 on the long side (10th to 90th percentile; r3b1 and batch 1 the same). With tsr.crop_boxes (R3 batches; default
off, so batch 1 and 2 keep their boxes) x is scaled by width / long side and y by height / long side, and the result
carries "boxes": "crop". On the 121 tables of r3p1 and r3b1 with exact PDF cell boxes the table's outer edges then
miss the PDF table edges by as much on the short side as on the long side (median 4% short at the far edge, 2% at
the near edge). The boxes stay loose: in r3p1 1.6% of them overlap a PDF cell with IoU 0.5 or more (0.8% stretched),
so they place a table, not a cell. cellboxes.tsr_upright undoes the stretch on boxes stored without the setting.

Orientation: on born-digital pages the direction of the PDF glyphs (crops.py, source "pdf_orient") decides.
Otherwise PP-LCNet_x1_0_doc_ori on the crop; when it says 90 or 270 with score >= 0.8, the crop is turned
upright and saved as crops/<id>_up.png, and tables.rotation / tables.crop are updated (the original crop stays).
Its 180 answer is ignored unless --allow-180: in batch 1 it turned 34 upright Arabic tables upside down
(29 born-digital, checked against the PDF glyphs, and 5 scans, checked by eye), and Nuqta/AIN then read
upside-down cells. Sources stored: "orient" and "tsr". SLANeXt writes cells left to right; vote.py mirrors it for
right-to-left tables.
"""
from __future__ import annotations

import argparse
import time

import cv2

from . import grid
from .common import add_cfg_args, batch_dir, load_cfg, local
from .db import DB

ROT = {"90": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180, "270": cv2.ROTATE_90_CLOCKWISE}


def res_dict(r) -> dict:
    j = r.json if isinstance(getattr(r, "json", None), dict) else r
    return j.get("res", j)


def cell_box(b, w: int, h: int, per_axis: bool) -> list[float]:
    """One box of the model (x y pairs of its corners) as [x0, y0, x1, y1]; with per_axis in pixels of the
    w x h crop, else as PaddleX returns it (both axes scaled by the long side)."""
    xs, ys = [float(v) for v in b[0::2]], [float(v) for v in b[1::2]]
    if not per_axis:
        return [min(xs), min(ys), max(xs), max(ys)]
    fx, fy = w / max(w, h), h / max(w, h)
    return [round(min(xs) * fx, 1), round(min(ys) * fy, 1), round(max(xs) * fx, 1), round(max(ys) * fy, 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="gpu:0")
    ap.add_argument("--allow-180", action="store_true", help="apply the model's 180 degree answer on scans")
    add_cfg_args(ap)
    a = ap.parse_args()
    per_axis = bool((load_cfg(a.batch, a.sets).get("tsr") or {}).get("crop_boxes", False))
    from paddleocr import DocImgOrientationClassification, TableClassification, TableStructureRecognition
    bd = batch_dir(a.batch)
    db = DB(bd / "tables.db")
    ori = DocImgOrientationClassification(model_name="PP-LCNet_x1_0_doc_ori", device=a.device)
    cls = TableClassification(model_name="PP-LCNet_x1_0_table_cls", device=a.device)
    tsr = {"wired_table": TableStructureRecognition(model_name="SLANeXt_wired", device=a.device),
           "wireless_table": TableStructureRecognition(model_name="SLANeXt_wireless", device=a.device)}
    todo = [t for t in db.tables() if a.redo or not db.get(t["id"], "tsr")]
    if a.limit:
        todo = todo[:a.limit]
    t_start = time.time()
    for i, t in enumerate(todo, 1):
        t0 = time.time()
        try:
            src = str(local(t["crop"])).replace("_up.png", ".png")
            img = cv2.imread(src)
            o = res_dict(list(ori.predict(img))[0])
            lab, sc = str(o["label_names"][0]), float(o["scores"][0])
            model_lab = lab
            po = db.get(t["id"], "pdf_orient")
            if po and po["ok"]:
                lab, sc, why = po["data"]["label"], 1.0, "pdf"
            elif lab == "180" and not a.allow_180:
                lab, why = "0", "model said 180 (never trusted alone: 34 of 34 were wrong in batch 1)"
            else:
                why = "model"
            rot = 0
            if lab in ROT and sc >= 0.8:
                img = cv2.rotate(img, ROT[lab])
                up = src.replace(".png", "_up.png")
                cv2.imwrite(up, img)
                rot = int(lab)
                db.set_table(t["id"], rotation=rot, crop=up)
            elif t["rotation"]:
                db.set_table(t["id"], rotation=0, crop=src)
            db.put(t["id"], "orient", True, {"label": lab, "score": sc, "applied": rot, "model": model_lab, "why": why})
            c = res_dict(list(cls.predict(img))[0])
            kind = str(c["label_names"][0])
            s = res_dict(list(tsr.get(kind, tsr["wired_table"]).predict(img))[0])
            tokens = s.get("structure") or []
            h = "".join(x for x in tokens if x not in ("<html>", "</html>", "<body>", "</body>"))
            g = grid.from_html(h)
            boxes = s.get("bbox") or []
            ih, iw = img.shape[:2]
            for cell, b in zip(sorted(g["cells"], key=lambda c: (c["r"], c["c"])), boxes):
                cell["box"] = cell_box(b, iw, ih, per_axis)
            db.put(t["id"], "tsr", bool(g["cells"]), {"grid": g, "kind": kind, "score": float(s.get("structure_score", 0)),
                                                   "html": h, "order": "ltr", **({"boxes": "crop"} if per_axis else {})},
                   seconds=time.time() - t0)
        except Exception as e:
            db.put(t["id"], "tsr", False, None, error=f"error: {str(e)[:200]}", seconds=time.time() - t0)
        if i % 20 == 0:
            print(f"tsr {i}/{len(todo)}, {(time.time() - t_start) / i:.2f} s per table", flush=True)
    print(f"tsr done: {len(todo)} tables")


if __name__ == "__main__":
    main()
