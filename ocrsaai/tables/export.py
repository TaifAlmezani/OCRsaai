"""Exports the reviewed tables of a batch for the training team.

  uv run --with opencv-python-headless --with numpy python -m ocrsaai.tables.export batch2

Writes DATA_ROOT/tables/<batch>/out/:
  tables.jsonl   one row per reviewed table: ids, source tags and notice, page image, table box (page pixels),
                 rotation, direction, html (one converter: grid.to_html), cells with boxes, provenance
  images/        the table at full resolution, turned upright (<table id>.png), and each page (<page id>.png)
  LABEL_GUIDE.md the label rules every batch follows
  report.md      counts and cost (report.py writes the full batch report next to it)
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter

import cv2

from . import grid
from .common import batch_dir, load_cfg, local
from .db import DB

ROT = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}
GUIDE = """# Table label guide

Every table in every batch follows these rules.

1. HTML only: <table>, <thead>/<tbody>, <tr>, <th> for header rows, <td> for everything else. Row labels in the body are <td>.
2. Cells are written in the table's own reading order. A right-to-left table starts each row with its rightmost cell and has dir="rtl"; a left-to-right table starts with its leftmost cell and has no dir. The `direction` field says which.
3. Merged cells use rowspan and colspan exactly as printed and are written once, in the first row and column they cover.
4. Text is exactly as printed, in logical (typed) order: the printed digits (Arabic-Indic or Latin), separators, brackets (also accounting negatives such as (1,250)), %, dashes and dots for zero or missing, Latin words. No translation, spelling fixes or added diacritics.
5. Empty cells stay as <td></td>; every row has the same width after spans.
6. Titles, unit lines above the table, notes and sources below it are not part of the table.
7. A table across two pages is labelled once per page; each half is its own table.
8. Labels never come from OvisOCR3. Sources: PDF text layer and ruling lines, SLANeXt, Qwen3.5-9B, Gemini 3.1 Pro, Nuqta-4B, AIN-7B. `label_provenance.checked_by_person` says whether a person checked the table or it was accepted by a rule (`accepted_by`).
9. Charts, maps and diagrams are not tables: they are left out, and the batch report lists them.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    a = ap.parse_args()
    model = load_cfg(a.batch, save=False)["gemini"]["model"]
    bd = batch_dir(a.batch)
    db = DB(bd / "tables.db")
    out = bd / "out"
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows, status = [], Counter()
    for t in db.tables():
        status[t["status"]] += 1
        if t["status"] not in ("reviewed", "auto_ok") or not t["final"]:
            continue
        p = db.page(t["page"])
        rec = json.loads(p["rec"])
        src_rec = rec.get("src") or {}
        final = json.loads(t["final"])
        auto = t["status"] == "auto_ok"
        g = grid.from_cells({**final, "dir": "rtl" if final.get("dir") == "rtl" else None})
        img = cv2.imread(str(local(p["image"])))
        x0, y0, x1, y1 = json.loads(t["box"])
        crop = img[y0:y1, x0:x1]
        if t["rotation"] in ROT:
            crop = cv2.rotate(crop, ROT[t["rotation"]])
        cv2.imwrite(str(out / "images" / f"{t['id']}.png"), crop)
        page_png = out / "images" / f"{t['page']}.png"
        if not page_png.exists():
            shutil.copyfile(local(p["image"]), page_png)
        s = t["scale"] or 1.0
        cells = [{"r": c["r"], "c": c["c"], "rowspan": c["rs"], "colspan": c["cs"], "header": bool(c["th"]),
                  "text": c["text"],
                  "box_in_table_image": [round(v / s) for v in c["box"]] if c.get("box") else None}
                 for c in g["cells"]]
        rows.append({
            "table_id": t["id"], "page_id": t["page"], "source": rec.get("source"), "pdf": rec.get("pdf"),
            "pdf_page": rec.get("page"), "kind": rec.get("kind"), "picked_because": rec.get("reason"),
            "ovis_failure_score": rec.get("ovis_score"),
            "table_box_in_page": [x0, y0, x1, y1], "rotation": t["rotation"],
            "direction": "rtl" if g.get("dir") == "rtl" else "ltr", "html": grid.to_html(g), "cells": cells,
            "n_rows": g["n_rows"], "n_cols": g["n_cols"], "scan": bool(rec.get("scan")),
            "table_image": f"images/{t['id']}.png", "page_image": f"images/{t['page']}.png",
            "label_provenance": {"structure_sources": "pdf ruling lines, SLANeXt, Qwen/Qwen3.5-9B, " + model,
                                 "cell_readers": [model, "SalahALHaismawi/Nuqta-Arabic-OCR-4B", "MBZUAI/AIN"],
                                 "checked_by_person": None if auto else final.get("by"),
                                 "accepted_by": final.get("by", "").replace("auto: ", "rule: ") if auto else "person",
                                 "structure_edited_by_person": bool(final.get("structure_edited")),
                                 "note": final.get("note", "")},
            **{k: src_rec.get(k) for k in ("usage", "official", "notice", "notice_ar", "page_url", "source_url",
                                            "title", "issue", "date", "source_name") if k in src_rec},
        })
    with open(out / "tables.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "LABEL_GUIDE.md").write_text(GUIDE)
    cost = db.cost("gemini") + db.cost("judge")
    rep = [f"# Batch {a.batch} export", "", f"Tables exported: {len(rows)}", "",
           "| Status | Tables |", "|---|---|"] + [f"| {k} | {v} |" for k, v in status.most_common()] + \
          ["", f"OpenRouter cost: ${cost:.2f}"]
    (out / "report.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
