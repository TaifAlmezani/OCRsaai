"""Builds the Hugging Face dataset of a batch's exported tables (export.py output) and, with --push, uploads it
to a PRIVATE dataset repo. One config per source, so Umm Al-Qura (personal, non-commercial) can be dropped alone.

  uv run --with datasets --with pillow --with huggingface_hub python -m ocrsaai.tables.hf_push batch2 \
      --repo OCRData/tables_batch2 [--push]      # or ./tables.sh batch2 hf --repo ... [--push]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .common import batch_dir

USAGE = {"gastat": "attribution", "ummalqura": "personal_noncommercial"}
USAGE_TEXT = {
    "attribution": "Any use, also commercial, if GASTAT is credited as the source, changes are marked, and the "
                   "material is not presented as official GASTAT statistics.",
    "personal_noncommercial": "Personal, non-commercial use only, under the written approval given by Umm Al-Qura."}


def card(batch: str, rows: list[dict], guide: str) -> str:
    n = {s: sum(r["source"] == s for r in rows) for s in USAGE}
    return f"""---
configs:
- config_name: gastat
  data_files: [{{split: train, path: data/gastat/*.parquet}}]
- config_name: ummalqura
  data_files: [{{split: train, path: data/ummalqura/*.parquet}}]
---
# Arabic table labels, {batch}

{len(rows)} tables from {len({r['page_id'] for r in rows})} pages ({n['gastat']} GASTAT, {n['ummalqura']} Umm Al-Qura), picked because base
OvisOCR3 does badly on them (failure score from its own output against the PDF; its output is never a label).
Each row: the table image (upright, full resolution), the page image, the table as HTML in its own reading
direction, cells with spans, header flags and boxes, and source tags.

**Labels:** structure from the PDF ruling lines, SLANeXt, Qwen3.5-9B and Gemini 3.1 Pro; cell text from
Gemini 3.1 Pro, Nuqta-4B and AIN-7B, checked against PDF digits. Every table was checked by a person or
accepted under the reviewer's rules (all sources agree; Gemini-only tables without flagged cells; disputed
cells take the reading that matches the PDF digits, else Gemini). `label_provenance.checked_by_person` and
`accepted_by` say which. Charts the layout model mistook for tables were removed.

**Usage:** GASTAT: {USAGE_TEXT['attribution']} Umm Al-Qura: {USAGE_TEXT['personal_noncommercial']}
Not official data of either source; labels may contain errors.

**Test sets:** no page comes from MDPBench, OmniDocBench, olmOCR-bench, KITAB-Bench or their sources.

{guide}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    import datasets as hfd
    out = batch_dir(a.batch) / "out"
    hf = batch_dir(a.batch) / "hf"
    rows = [json.loads(l) for l in open(out / "tables.jsonl", encoding="utf-8")]
    feats = hfd.Features({
        "table_id": hfd.Value("string"), "page_id": hfd.Value("string"), "source": hfd.Value("string"),
        "usage": hfd.Value("string"), "notice": hfd.Value("string"), "notice_ar": hfd.Value("string"),
        "source_url": hfd.Value("string"), "page_url": hfd.Value("string"), "title": hfd.Value("string"),
        "pdf_file": hfd.Value("string"), "pdf_page": hfd.Value("int32"), "kind": hfd.Value("string"),
        "picked_because": hfd.Value("string"), "ovis_failure_score": hfd.Value("float32"),
        "scan": hfd.Value("bool"), "rotation": hfd.Value("int32"), "direction": hfd.Value("string"),
        "html": hfd.Value("string"), "n_rows": hfd.Value("int32"), "n_cols": hfd.Value("int32"),
        "cells": hfd.Value("string"), "table_box_in_page": hfd.Sequence(hfd.Value("int32")),
        "table_image": hfd.Image(), "page_image": hfd.Image(), "label_provenance": hfd.Value("string")})
    for src in USAGE:
        sub = [r for r in rows if r["source"] == src]
        if not sub:
            continue
        recs = [{"table_id": r["table_id"], "page_id": r["page_id"], "source": src, "usage": USAGE[src],
                 "notice": r.get("notice") or "", "notice_ar": r.get("notice_ar") or "",
                 "source_url": r.get("source_url") or "", "page_url": r.get("page_url") or "",
                 "title": r.get("title") or "", "pdf_file": Path(r["pdf"]).name, "pdf_page": r["pdf_page"],
                 "kind": r["kind"], "picked_because": r["picked_because"],
                 "ovis_failure_score": float(r.get("ovis_failure_score") or 0), "scan": bool(r["scan"]),
                 "rotation": int(r["rotation"] or 0), "direction": r["direction"], "html": r["html"],
                 "n_rows": r["n_rows"], "n_cols": r["n_cols"], "cells": json.dumps(r["cells"], ensure_ascii=False),
                 "table_box_in_page": r["table_box_in_page"],
                 "table_image": {"bytes": (out / r["table_image"]).read_bytes(), "path": None},
                 "page_image": {"bytes": (out / r["page_image"]).read_bytes(), "path": None},
                 "label_provenance": json.dumps(r["label_provenance"], ensure_ascii=False)} for r in sub]
        d = hf / "data" / src
        d.mkdir(parents=True, exist_ok=True)
        hfd.Dataset.from_list(recs, features=feats).to_parquet(str(d / "train-00000.parquet"))
        print(src, len(recs))
    (hf / "README.md").write_text(card(a.batch, rows, (out / "LABEL_GUIDE.md").read_text()))
    if a.push:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
        info = api.repo_info(a.repo, repo_type="dataset")
        if not info.private:
            raise SystemExit(f"{a.repo} is not private; stopping before upload")
        api.upload_folder(folder_path=str(hf), repo_id=a.repo, repo_type="dataset",
                          commit_message=f"Table labels {a.batch}")
        print("uploaded to", a.repo, "(private)")


if __name__ == "__main__":
    main()
