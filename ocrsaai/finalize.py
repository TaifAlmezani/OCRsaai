"""Runs after the last vote: keeps the boxes that contain text, then builds paragraphs and
reading order. finalize_page must be called inside a transaction and returns
(number of text lines, direction). The label of each line is voter A's text, unless texts
({line idx: text}) gives the labels, e.g. after a judge and a manual review."""
from __future__ import annotations

import json

from ocrsaai.geometry import quad_bbox
from ocrsaai.order import reading_order
from ocrsaai.state import State
from ocrsaai.textnorm import arabic_ratio, normalize
from ocrsaai.vote import has_text


def finalize_page(st: State, iid: str, lines: list[dict], vote_cfg: dict,
                  texts: dict[int, str] | None = None) -> tuple[int, str | None]:
    src = texts or {ln["idx"]: ln["a_text"] for ln in lines}
    finals = {ln["idx"]: normalize(src[ln["idx"]], vote_cfg) for ln in lines}
    text_ids = [ln["idx"] for ln in lines if has_text(finals[ln["idx"]])]
    rtl = arabic_ratio([finals[i] for i in text_ids]) >= 0.5
    quads = {ln["idx"]: json.loads(ln["quad"]) for ln in lines}
    blocks = [{"bbox": json.loads(b["bbox"]), "label": b["label"]} for b in st.blocks(iid)]
    paras, order = reading_order([quad_bbox(quads[i]) for i in text_ids], blocks, rtl)
    db = st.db
    db.execute("DELETE FROM paras WHERE image_id=?", (iid,))
    db.execute("UPDATE lines SET is_text=0, final_text=NULL, para_idx=NULL, order_idx=NULL WHERE image_id=?", (iid,))
    for p, para in enumerate(paras):
        db.execute("INSERT INTO paras VALUES(?,?,?,?)", (iid, p, json.dumps(para["bbox"]), para["label"]))
        for k in para["line_ids"]:
            idx = text_ids[k]
            db.execute("UPDATE lines SET is_text=1, final_text=?, para_idx=?, order_idx=? WHERE image_id=? AND idx=?",
                       (finals[idx], p, order.index(k), iid, idx))
    direction = ("rtl" if rtl else "ltr") if text_ids else None
    return len(text_ids), direction
