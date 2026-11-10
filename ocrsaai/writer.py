"""Builds Nemotron-style records from ACCEPTED pages, writes Parquet for Hugging Face, and
writes the dataset card."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import datasets as hfd

from ocrsaai.config import vote_cfg_hash
from ocrsaai.geometry import bbox_quad, quad_bbox
from ocrsaai.state import ACCEPTED, WRITTEN, State
from ocrsaai.textnorm import script_of

log = logging.getLogger("writer")

I32 = hfd.Value("int32")
STR = hfd.Value("string")
QUAD = hfd.List(hfd.List(I32))
FEATURES = hfd.Features({
    "image": hfd.Image(),
    "image_id": STR,
    "source": STR,
    "width": I32,
    "height": I32,
    "direction": STR,
    "langs": hfd.List(STR),
    "line_bboxes": hfd.List({
        "text": STR, "bbox": hfd.List(I32), "quad": QUAD,
        "para_idx": I32, "line_idx": I32, "script": STR}),
    "para_bboxes": hfd.List({
        "bbox": hfd.List(I32), "quad": QUAD, "line_indices": hfd.List(I32), "label": STR}),
    "word_bboxes": hfd.List({
        "text": STR, "bbox": hfd.List(I32), "quad": QUAD, "line_idx": I32}),
    "relation_graph": hfd.List(hfd.List(hfd.List(I32))),
    "meta": {"voters": {"A": STR, "B": STR, "C": STR}, "norm_cfg_hash": STR, "pipeline_version": STR},
})


def split_of(image_id: str, cfg: dict) -> str:
    v = int(hashlib.sha1(image_id.encode()).hexdigest(), 16) % 100
    s = cfg["split"]
    if v < s["train"]:
        return "train"
    if v < s["train"] + s["validation"]:
        return "validation"
    return "test"


def build_record(st: State, row, cfg: dict) -> dict:
    iid = row["image_id"]
    lines = sorted((dict(r) for r in st.lines(iid) if r["is_text"]), key=lambda r: r["order_idx"])
    paras = [dict(p) for p in st.paras(iid)]
    line_bboxes = []
    for ln in lines:
        q = json.loads(ln["quad"])
        text = ln["final_text"]
        line_bboxes.append({"text": text, "bbox": quad_bbox(q), "quad": q,
                            "para_idx": ln["para_idx"], "line_idx": ln["order_idx"],
                            "script": script_of(text)})
    para_bboxes = []
    for p in paras:
        b = json.loads(p["bbox"])
        idxs = [lb["line_idx"] for lb in line_bboxes if lb["para_idx"] == p["idx"]]
        para_bboxes.append({"bbox": b, "quad": bbox_quad(b), "line_indices": idxs, "label": p["label"]})
    scripts = {lb["script"] for lb in line_bboxes}
    langs = sorted(({"ar"} if scripts & {"ar", "mixed"} else set()) | ({"en"} if scripts & {"en", "mixed"} else set()))
    v = cfg["voters"]
    return {
        "image": {"bytes": Path(row["path"]).read_bytes(), "path": f"{iid}.jpg"},
        "image_id": iid, "source": row["source"],
        "width": row["width"], "height": row["height"],
        "direction": row["direction"] or "none",
        "langs": langs,
        "line_bboxes": line_bboxes,
        "para_bboxes": para_bboxes,
        "word_bboxes": [],
        "relation_graph": [[[li] for li in p["line_indices"]] for p in para_bboxes],
        "meta": {"voters": {"A": v["A"]["model"], "B": v["B"]["model"], "C": v["C"]["model"]},
                 "norm_cfg_hash": vote_cfg_hash(cfg), "pipeline_version": cfg["pipeline_version"]},
    }


def write(cfg: dict, st: State) -> dict:
    out = Path(cfg["paths"]["out_dir"])
    (out / "data").mkdir(parents=True, exist_ok=True)
    rows = st.pages_in(ACCEPTED, 10**12)
    by_split: dict[str, list] = {}
    for r in rows:
        by_split.setdefault(split_of(r["image_id"], cfg), []).append(r)
    n_files, stamp = 0, time.strftime("%Y%m%d%H%M%S")
    per = int(cfg["output"]["rows_per_file"])
    for split, rs in by_split.items():
        for k in range(0, len(rs), per):
            chunk = rs[k:k + per]
            recs = [build_record(st, r, cfg) for r in chunk]
            rel = f"data/{split}-{stamp}-{k // per:05d}.parquet"
            path = out / rel
            tmp = path.with_suffix(".parquet.tmp")
            hfd.Dataset.from_list(recs, features=FEATURES).to_parquet(str(tmp))
            tmp.rename(path)
            with st.tx() as db:
                db.execute("INSERT INTO files VALUES(?,?,?,?,NULL)", (rel, split, len(chunk), time.time()))
                for r in chunk:
                    st.set_state(r["image_id"], WRITTEN, split=split, out_file=rel)
            n_files += 1
            log.info("wrote %s (%d pages)", rel, len(chunk))
    write_card(cfg, st)
    return {"pages": len(rows), "files": n_files}


def write_card(cfg: dict, st: State) -> None:
    out = Path(cfg["paths"]["out_dir"])
    splits = [s for (s,) in st.db.execute("SELECT DISTINCT split FROM files ORDER BY split")]
    c = st.counts()
    pages = st.db.execute("SELECT COUNT(*), COALESCE(SUM(n_lines),0) FROM pages WHERE state IN ('WRITTEN','UPLOADED')").fetchone()
    total = sum(v for k, v in c.items() if not k.startswith("_"))
    qa = st.db.execute("SELECT COUNT(*), COALESCE(SUM(verdict),0) FROM qa").fetchone()
    v = cfg["voters"]
    yaml_cfg = "\n".join(f"  - split: {s}\n    path: data/{s}-*.parquet" for s in splits)
    drops = "\n".join(f"| {k} | {n} |" for k, n in sorted(c["_drops"].items(), key=lambda x: -x[1]))
    card = f"""---
configs:
- config_name: default
  data_files:
{yaml_cfg}
language:
- ar
- en
task_categories:
- image-to-text
tags:
- ocr
---
# L_R_OCR

Line-level OCR labels (Arabic + English) produced by a **3-model unanimous vote**.
A page is saved only if **every** detected box got the identical transcription from all 3
models (or all 3 agreed it contains no text, e.g. an icon). Boxes found only by a second
detector are voted on the same way, so no readable text on a saved page is left unlabeled. Schema follows
`nvidia/OCR-Synthetic-Multilingual-v1` (bbox `[x, y, w, h]`, quads clockwise from top-left,
`relation_graph[para][line] -> [line_idx]`). Lines are the primary unit; `word_bboxes` is empty.

## Voters
- A: `{v['A']['model']}`
- B: `{v['B']['model']}`
- C: `{v['C']['model']}`
- Anchor detector: `{cfg['detect']['anchor_model']}`; coverage detector: `{cfg['detect']['coverage_model']}`

## Normalization used for the vote (and saved labels)
`{json.dumps(cfg['vote'])}`. Tashkeel is kept and must match, punctuation is strict, and
alef/ya/ta-marbuta variants and Arabic-Indic vs Latin digits are never merged.

## Stats (pipeline {cfg['pipeline_version']}, cfg hash {vote_cfg_hash(cfg)})
- Pages processed: {total} (+{c['_duplicates']} duplicates skipped)
- Pages saved: {pages[0]} ({pages[1]} lines)
- QA: {qa[1]}/{qa[0]} sampled lines judged correct

| drop reason | pages |
|---|---|
{drops}
"""
    (out / "README.md").write_text(card, encoding="utf-8")
