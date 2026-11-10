"""Reads every detected box with one model and saves the answers to
DATA_ROOT/reports/diag_<name>.json as {"<image_id>|<box idx>": text}. Page states are not changed,
so this also covers pages that were already dropped.

  read_all_boxes.py <name> A|B|C       use a voter from config.yaml (its server must be running)
  read_all_boxes.py <name> '<json>'    any model, same fields as a voter in config.yaml

max_tokens follows the length of voter A's text, as in passes B and C. A model that wraps its
answer (HTML, for example) can set "max_tokens_fixed" in its JSON instead.
"""
import asyncio
import json
import sys
from pathlib import Path

import cv2

from ocrsaai.config import load
from ocrsaai.geometry import crop_quad
from ocrsaai.state import State
from ocrsaai.vlm_pass import max_tokens_for
from ocrsaai.voters.vllm_rec import VLLMRec


async def main(name: str, voter: str) -> None:
    cfg = load()
    st = State(cfg["paths"]["state_db"])
    vcfg = cfg["voters"][voter] if voter in cfg["voters"] else json.loads(voter)
    rec = VLLMRec(vcfg, cfg["vlm"])
    await rec.wait_ready(cfg["vlm"]["server_wait_s"])
    pad, min_h = cfg["crop"]["pad"], cfg["crop"]["vlm_min_height"]
    out = {}
    try:
        for iid, path in st.db.execute("SELECT image_id, path FROM pages ORDER BY seq").fetchall():
            lines = [dict(r) for r in st.lines(iid)]
            if not lines:
                continue
            img = cv2.imread(path)

            async def one(ln):
                crop = crop_quad(img, json.loads(ln["quad"]), pad, min_h)
                limit = vcfg.get("max_tokens_fixed") or max_tokens_for(ln, "B")
                return ln["idx"], await rec.recognize_one(crop, limit)

            for idx, text in await asyncio.gather(*(one(ln) for ln in lines)):
                out[f"{iid}|{idx}"] = text
            print(f"{name}: {len(out)} boxes", flush=True)
    finally:
        await rec.close()
    dest = Path(cfg["paths"]["reports"]) / f"diag_{name}.json"
    dest.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("wrote", dest)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    asyncio.run(main(sys.argv[1], sys.argv[2]))
