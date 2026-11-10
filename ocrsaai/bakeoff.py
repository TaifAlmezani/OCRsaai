"""Compare models on hand-checked pages (the gold set).

  bakeoff init --n 200    copy N pages that finished pass 1 into gold/ as <id>.jpg and <id>.json,
                          with voter A's text filled in. Fix each line's "text", then set
                          "verified": true for the page.
  bakeoff run --voter X   X is A, B, C, a candidate name from config.yaml, or ppocr (paddle
                          container). Writes reports/bakeoff/<X>.jsonl.
  bakeoff report          writes reports/bakeoff.md: exact match and CER per model, how often two
                          models give the same wrong answer, and page yield and precision for
                          every 3-model combination.

Any output with no letter or digit counts as the same "no text" answer.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import shutil
from pathlib import Path

import cv2

from ocrsaai.geometry import crop_quad
from ocrsaai.state import State
from ocrsaai.textnorm import normalize
from ocrsaai.vote import has_text


def _nz(t, vc) -> str:
    n = normalize(t, vc)
    return n if has_text(n) else ""


def _gold(cfg: dict) -> list[dict]:
    pages = []
    for j in sorted(Path(cfg["paths"]["gold"]).glob("*.json")):
        d = json.loads(j.read_text(encoding="utf-8"))
        if d.get("verified"):
            d["image"] = str(j.with_suffix(".jpg"))
            pages.append(d)
    return pages


def init(cfg: dict, st: State, n: int, seed: int = 0) -> int:
    gold = Path(cfg["paths"]["gold"])
    gold.mkdir(parents=True, exist_ok=True)
    rows = st.db.execute(
        "SELECT * FROM pages WHERE image_id IN (SELECT DISTINCT image_id FROM lines WHERE a_text IS NOT NULL) "
        "ORDER BY (abs(random()) % 1000000) LIMIT ?", (n,)).fetchall()
    for r in rows:
        shutil.copy(r["path"], gold / f"{r['image_id']}.jpg")
        lines = [dict(x) for x in st.lines(r["image_id"])]
        out = {"image_id": r["image_id"], "source": r["source"], "verified": False,
               "lines": [{"idx": x["idx"], "quad": json.loads(x["quad"]), "text": x["a_text"]} for x in lines]}
        p = gold / f"{r['image_id']}.json"
        if not p.exists():
            p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(rows)


def _crops(cfg: dict, page: dict, min_h: int):
    img = cv2.imread(page["image"])
    return [crop_quad(img, ln["quad"], cfg["crop"]["pad"], min_h) for ln in page["lines"]]


def _write_preds(cfg: dict, name: str, preds: list[dict]) -> Path:
    out = Path(cfg["paths"]["reports"]) / "bakeoff"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.jsonl"
    p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in preds), encoding="utf-8")
    return p


def run_paddle(cfg: dict) -> Path:
    from ocrsaai.voters.paddle_rec import PaddleRec
    rec = PaddleRec(cfg["bakeoff"]["ppocr"], cfg["detect"]["device"], cfg["detect"].get("paddle_kwargs"))
    preds = []
    for page in _gold(cfg):
        for ln, (t, s, _) in zip(page["lines"], rec.recognize(_crops(cfg, page, 0))):
            preds.append({"image_id": page["image_id"], "idx": ln["idx"], "text": t, "conf": s})
    return _write_preds(cfg, "ppocr", preds)


async def run_vllm(cfg: dict, name: str) -> Path:
    from ocrsaai.voters.vllm_rec import VLLMRec
    vcfg = cfg["voters"].get(name) or next(c for c in cfg["bakeoff"]["candidates"] if c["name"] == name)
    rec = VLLMRec(vcfg, cfg["vlm"])
    try:
        await rec.wait_ready(cfg["vlm"]["server_wait_s"])
        preds = []
        for page in _gold(cfg):
            crops = _crops(cfg, page, cfg["crop"]["vlm_min_height"])
            outs = await asyncio.gather(*(rec.recognize_one(c, 3 * len(ln["text"] or "") + 64)
                                          for c, ln in zip(crops, page["lines"])))
            preds += [{"image_id": page["image_id"], "idx": ln["idx"], "text": o}
                      for ln, o in zip(page["lines"], outs)]
    finally:
        await rec.close()
    return _write_preds(cfg, name, preds)


def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def report(cfg: dict) -> Path:
    vc = cfg["vote"]
    gold = _gold(cfg)
    truth = {(p["image_id"], ln["idx"]): _nz(ln["text"], vc) for p in gold for ln in p["lines"]}
    pages = {p["image_id"]: [ln["idx"] for ln in p["lines"]] for p in gold}
    preds: dict[str, dict] = {}
    for f in sorted((Path(cfg["paths"]["reports"]) / "bakeoff").glob("*.jsonl")):
        d = {}
        for line in f.read_text(encoding="utf-8").splitlines():
            x = json.loads(line)
            d[(x["image_id"], x["idx"])] = _nz(x["text"], vc)
        preds[f.stem] = d
    out = ["# Bake-off report", "", f"Gold pages: {len(gold)}, lines: {len(truth)}", "",
           "| model | line exact-match | CER |", "|---|---|---|"]
    for m, d in preds.items():
        em = sum(d.get(k) == t for k, t in truth.items()) / max(1, len(truth))
        err = sum(_lev(d.get(k) or "", t) for k, t in truth.items())
        cer = err / max(1, sum(len(t) for t in truth.values()))
        out.append(f"| {m} | {em:.4f} | {cer:.4f} |")
    out += ["", "## Pairwise: both wrong with the SAME text (undetectable by voting)", "",
            "| pair | same-wrong lines |", "|---|---|"]
    for a, b in itertools.combinations(preds, 2):
        n = sum(1 for k, t in truth.items()
                if preds[a].get(k) == preds[b].get(k) and preds[a].get(k) != t)
        out.append(f"| {a} + {b} | {n} |")
    out += ["", "## 3-model committees (all-or-nothing per page)", "",
            "| committee | page yield | page precision |", "|---|---|---|"]
    for combo in itertools.combinations(preds, 3):
        acc = good = 0
        for iid, idxs in pages.items():
            agree = all(len({preds[m].get((iid, i)) for m in combo}) == 1
                        and preds[combo[0]].get((iid, i)) is not None for i in idxs)
            if agree:
                acc += 1
                good += all(preds[combo[0]].get((iid, i)) == truth[(iid, i)] for i in idxs)
        out.append(f"| {' + '.join(combo)} | {acc / max(1, len(pages)):.3f} | "
                   f"{(good / acc) if acc else float('nan'):.4f} |")
    p = Path(cfg["paths"]["reports"]) / "bakeoff.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    return p
