"""GPU step in the paddle container: turns sideways table crops upright, then reads each table's structure with
a table-structure model (SLANeXt, wired or wireless as a table classifier decides).

  docker compose run --rm -T paddle python -m ocrsaai.tables.tsr batch1 [--redo]

Orientation: PP-LCNet_x1_0_doc_ori on the crop; when it says 90, 180 or 270 with score >= 0.8, the crop is
turned upright and saved as crops/<id>_up.png, and tables.rotation / tables.crop are updated (the original
crop stays). Sources stored: "orient" and "tsr". SLANeXt writes cells left to right; vote.py mirrors it for
right-to-left tables.
"""
from __future__ import annotations

import argparse
import time

import cv2

from . import grid
from .common import batch_dir, local
from .db import DB

ROT = {"90": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180, "270": cv2.ROTATE_90_CLOCKWISE}


def res_dict(r) -> dict:
    j = r.json if isinstance(getattr(r, "json", None), dict) else r
    return j.get("res", j)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="gpu:0")
    a = ap.parse_args()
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
            rot = 0
            if lab in ROT and sc >= 0.8:
                img = cv2.rotate(img, ROT[lab])
                up = src.replace(".png", "_up.png")
                cv2.imwrite(up, img)
                rot = int(lab)
                db.set_table(t["id"], rotation=rot, crop=up)
            elif t["rotation"]:
                db.set_table(t["id"], rotation=0, crop=src)
            db.put(t["id"], "orient", True, {"label": lab, "score": sc, "applied": rot})
            c = res_dict(list(cls.predict(img))[0])
            kind = str(c["label_names"][0])
            s = res_dict(list(tsr.get(kind, tsr["wired_table"]).predict(img))[0])
            tokens = s.get("structure") or []
            h = "".join(x for x in tokens if x not in ("<html>", "</html>", "<body>", "</body>"))
            g = grid.from_html(h)
            # cell boxes (upright crop pixels) in the same order as the td tokens
            boxes = s.get("bbox") or []
            for cell, b in zip(sorted(g["cells"], key=lambda c: (c["r"], c["c"])), boxes):
                xs, ys = [float(v) for v in b[0::2]], [float(v) for v in b[1::2]]
                cell["box"] = [min(xs), min(ys), max(xs), max(ys)]
            db.put(t["id"], "tsr", bool(g["cells"]), {"grid": g, "kind": kind, "score": float(s.get("structure_score", 0)),
                                                   "html": h, "order": "ltr"}, seconds=time.time() - t0)
        except Exception as e:
            db.put(t["id"], "tsr", False, None, error=f"error: {str(e)[:200]}", seconds=time.time() - t0)
        if i % 20 == 0:
            print(f"tsr {i}/{len(todo)}, {(time.time() - t_start) / i:.2f} s per table", flush=True)
    print(f"tsr done: {len(todo)} tables")


if __name__ == "__main__":
    main()
