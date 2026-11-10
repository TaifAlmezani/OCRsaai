"""Pass 1 (paddle container): text detection and layout, no reading.

  det1 (anchor)     line quads that every voter reads (kind = det1).
  det2 (coverage)   boxes that det1 does not cover are also sent to every voter (kind = det2).
                    If the voters agree there is text it becomes a line, if they agree there is
                    none it is ignored, otherwise the page is dropped.
  layout            blocks used for paragraphs and reading order after the vote.

A page that fails here is dropped with reason error_pass1 and the run continues.
"""
from __future__ import annotations

import json
import logging
import time

import cv2

from ocrsaai.geometry import order_quad, uncovered
from ocrsaai.state import ACCEPTED, DETECTED, INGESTED, State

log = logging.getLogger("pass1")


class Pass1:
    def __init__(self, cfg: dict):
        from paddleocr import LayoutDetection, TextDetection
        d = cfg["detect"]
        kw = d.get("paddle_kwargs") or {}
        self.cfg = cfg
        self.det1 = TextDetection(model_name=d["anchor_model"], device=d["device"], **kw)
        self.det2 = TextDetection(model_name=d["coverage_model"], device=d["device"], **kw)
        self.layout = LayoutDetection(model_name=d["layout_model"], device=d["device"], **kw)

    def process(self, st: State, row, img, r1, r2, rl) -> str:
        cfg = self.cfg
        iid = row["image_id"]
        q1 = [order_quad(p) for p in r1["dt_polys"]]
        q2 = [order_quad(p) for p in r2["dt_polys"]]
        extra = [q2[i] for i in uncovered(q1, q2, img.shape, cfg["detect"]["min_coverage"])]
        boxes = [(q, "det1") for q in q1] + [(q, "det2") for q in extra]
        blocks = []
        for b in rl.get("boxes", []):
            x0, y0, x1, y1 = (float(v) for v in b["coordinate"])
            blocks.append(([int(x0), int(y0), int(x1 - x0), int(y1 - y0)], str(b["label"]), float(b["score"])))
        with st.tx() as db:
            for t in ("lines", "paras", "blocks"):
                db.execute(f"DELETE FROM {t} WHERE image_id=?", (iid,))
            if not boxes:
                if cfg.get("blank_pages") == "keep":
                    st.set_state(iid, ACCEPTED, n_lines=0, direction=None)
                    return "blank_kept"
                st.drop(iid, "blank")
                return "blank"
            db.executemany("INSERT INTO lines(image_id, idx, quad, kind) VALUES(?,?,?,?)",
                           [(iid, i, json.dumps(q), k) for i, (q, k) in enumerate(boxes)])
            db.executemany("INSERT INTO blocks VALUES(?,?,?,?,?)",
                           [(iid, i, json.dumps(b), lab, sc) for i, (b, lab, sc) in enumerate(blocks)])
            st.set_state(iid, DETECTED, n_lines=len(boxes))
        return "DETECTED"

    def run(self, st: State, max_pages: int | None = None) -> dict:
        stats: dict[str, int] = {}
        bs = int(self.cfg["detect"]["det_batch"])
        done, t0 = 0, time.time()
        while True:
            want = bs if max_pages is None else min(bs, max_pages - done)
            if want <= 0:
                break
            rows = st.pages_in(INGESTED, want)
            if not rows:
                break
            imgs = [cv2.imread(r["path"]) for r in rows]
            ok = []
            for r, im in zip(rows, imgs):
                if im is None:
                    st.drop(r["image_id"], "read_error", r["path"])
                    stats["read_error"] = stats.get("read_error", 0) + 1
                else:
                    ok.append((r, im))
            if ok:
                ims = [im for _, im in ok]
                r1 = list(self.det1.predict(ims, batch_size=bs))
                r2 = list(self.det2.predict(ims, batch_size=bs))
                rl = list(self.layout.predict(ims, batch_size=bs))
                for (row, im), a, b, c in zip(ok, r1, r2, rl):
                    try:
                        res = self.process(st, row, im, a, b, c)
                    except Exception as e:
                        log.exception("page %s failed", row["image_id"])
                        st.drop(row["image_id"], "error_pass1", repr(e)[:500])
                        res = "error_pass1"
                    stats[res] = stats.get(res, 0) + 1
            done += len(rows)
            log.info("pass1 %d pages, %.2f pages/s, %s", done, done / (time.time() - t0), stats)
        stats["pages"] = done
        stats["seconds"] = round(time.time() - t0, 1)
        return stats


def selftest(cfg: dict) -> None:
    import numpy as np
    import paddle
    print("paddle", paddle.__version__, "cuda", paddle.device.is_compiled_with_cuda(),
          "gpus", paddle.device.cuda.device_count())
    p = Pass1(cfg)
    img = np.full((200, 800, 3), 255, np.uint8)
    cv2.putText(img, "Hello OCR 2026", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 4)
    r1 = list(p.det1.predict([img], batch_size=1))[0]
    rl = list(p.layout.predict([img], batch_size=1))[0]
    print("det boxes", len(r1["dt_polys"]), "layout blocks", len(rl.get("boxes", [])))
