"""Builds the Hugging Face dataset of an R3 export folder (r3_export / r3_collect "final": r3_tables.jsonl and its
images) and, with --push, uploads it to a PRIVATE dataset repo. Every upload needs T's yes (AGENTS.md).

  ./tables_r3.sh all hf --repo OCRData/tables_r3 [--dir <export folder>] [--push]
  python -m ocrsaai.tables.r3_hf_push --repo <org/name> [--dir <export folder>] [--out <folder>] [--one-split]
      [--push]

--dir defaults to DATA_ROOT/tables/r3/collected/final; --out (the folder that is uploaded) to <dir>/../hf_<repo
name>, rebuilt on every run. Without --push nothing leaves the machine: the parquet files and the card are written
and the row counts and the size are printed, which is what the ask to T names.

One config, two splits (train, eval) as the rows carry them, in parquet shards of at most 100 rows. With
--one-split (T, 10 December 2026: "all of it is used for training") every row goes into train; the split the
request's rule gave the row (seed 20261206, by group) stays in meta as request_split. Columns: id,
image (the image of the row: a full page, or a table crop or phone photo in a table-row export), text (the label:
Markdown with each table as HTML), language, source_name (the first word of source), source, licence, split,
capture, doc_type, source_doc_type, label_method, labeller, checked_by, page_text_by, group, group_name, and meta:
every other field of the row as one JSON string (languages, tables, table_details, label_parts, label_detail,
machine_checks, page_text_check, credit and the rest), so no field of the export is lost and the schema stays the
same for page rows and table rows.

The card names the counts per source, split and label_method, the licence line of each source as the rows carry it,
and says plainly which rows no person checked (label_method model+machine_check). The token is HF_TOKEN from the
environment; it is never printed. The repo is created private when missing, and the upload stops when the repo is
not private.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from . import r3_export

COLUMNS = ["id", "text", "language", "source", "licence", "split", "capture", "doc_type", "source_doc_type",
           "label_method", "labeller", "checked_by", "page_text_by", "group", "group_name"]
SHARD = 100


def source_name(r: dict) -> str:
    return str(r.get("source") or "").split(" ")[0] or "unknown"


def record(r: dict, root: Path) -> dict:
    out = {k: ("" if r.get(k) is None else str(r.get(k))) for k in COLUMNS}
    out["source_name"] = source_name(r)
    out["image"] = {"bytes": (root / r["image"]).read_bytes(), "path": None}
    out["meta"] = json.dumps({k: v for k, v in r.items() if k not in COLUMNS and k != "image"}, ensure_ascii=False)
    return out


def one_split(r: dict) -> dict:
    return {**r, "request_split": r.get("split"), "split": "train"}


def table(c: Counter) -> str:
    return "\n".join(f"| {k} | {v} |" for k, v in sorted(c.items()))


def card(repo: str, rows: list[dict]) -> str:
    by_src, by_split, by_method = (Counter(source_name(r) for r in rows), Counter(r["split"] for r in rows),
                                   Counter(r["label_method"] for r in rows))
    tables = sum(len(r.get("tables") or [1]) for r in rows)
    lic = {}
    for r in rows:
        lic.setdefault(source_name(r), r.get("licence") or "")
    splits = sorted(by_split)
    files = "\n".join(f"  - {{split: {s}, path: data/{s}-*.parquet}}" for s in splits)
    return f"""---
configs:
- config_name: default
  data_files:
{files}
---
# Arabic tables in both directions (R3): {repo.split('/')[-1]}

{len(rows)} rows holding {tables} tables. Each row is one image with its label in `text`: Markdown, every table as
HTML in its own reading direction (`<table dir="rtl">` or `dir="ltr"`). `meta` is a JSON string with the fields of
each table (direction, row header, totals row, spans, box in the page), who stands behind the label and what
checked it.

| Split | Rows |
|---|---|
{table(by_split)}

| Source | Rows |
|---|---|
{table(by_src)}

| label_method | Rows |
|---|---|
{table(by_method)}

## How the labels were made

Gemini 3.1 Pro wrote a draft of each table and of the page text. `model+person`: a person checked the row in the
review page. `model+machine_check`: no person looked at the row; the table was confirmed by free checks against the
source PDF (numbers row by row, ruling lines, words inside each cell, column order, a second model reading the
table), named per table in `meta.machine_checks`. `model`: no person looked at the row and the
checks did not confirm it. The request's split by document group (seed 20261206) is in the `split` column, or in
`meta.request_split` when every row is in train.

## Licence per source

{chr(10).join(f"- **{s}**: {t}" for s, t in sorted(lic.items()))}

Not an official copy of any source. Private; not for redistribution.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dir", default=str(r3_export.R3 / "collected" / "final"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--one-split", action="store_true", help="every row into train; the row's split stays in meta")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    import datasets as hfd
    root = Path(a.dir)
    out = Path(a.out) if a.out else root.parent / ("hf_" + a.repo.split("/")[-1])
    rows = [json.loads(line) for line in open(root / "r3_tables.jsonl", encoding="utf-8") if line.strip()]
    if not rows:
        raise SystemExit(f"no rows in {root / 'r3_tables.jsonl'}")
    if a.one_split:
        rows = [one_split(r) for r in rows]
    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    feats = hfd.Features({**{k: hfd.Value("string") for k in COLUMNS + ["source_name", "meta"]}, "image": hfd.Image()})
    for split in sorted({r["split"] for r in rows}):
        sub = [r for r in rows if r["split"] == split]
        n = (len(sub) + SHARD - 1) // SHARD
        for i in range(n):
            recs = [record(r, root) for r in sub[i * SHARD:(i + 1) * SHARD]]
            hfd.Dataset.from_list(recs, features=feats).to_parquet(str(out / "data" / f"{split}-{i:05d}-of-{n:05d}.parquet"))
        print(split, len(sub), "rows")
    (out / "README.md").write_text(card(a.repo, rows), encoding="utf-8")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{len(rows)} rows, {size / 1e6:.1f} MB in {out}")
    if not a.push:
        print("not uploaded (no --push)")
        return
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(a.repo, repo_type="dataset").private:
        raise SystemExit(f"{a.repo} is not private; stopping before upload")
    api.upload_folder(folder_path=str(out), repo_id=a.repo, repo_type="dataset", commit_message="R3 tables",
                      delete_patterns=["data/*.parquet"])
    print("uploaded to", a.repo, "(private)")


if __name__ == "__main__":
    main()
