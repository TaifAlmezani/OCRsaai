"""Passes A, B and C (core container): send every box crop to a vLLM server, then vote.

  A: DETECTED -> A_DONE     checks on A's output only
  B: A_DONE   -> B_DONE     A vs B, one failed box drops the page
  C: B_DONE   -> ACCEPTED   A vs C, same rule, then reading order

max_tokens for A is estimated from the box shape; for B and C from the length of A's text.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time

import cv2

from ocrsaai.finalize import finalize_page
from ocrsaai.geometry import crop_quad, quad_bbox
from ocrsaai.state import A_DONE, ACCEPTED, B_DONE, DETECTED, DROPPED, State
from ocrsaai.vote import check_single, vote_page
from ocrsaai.voters.vllm_rec import VLLMRec

log = logging.getLogger("vlm")
STAGES = {"A": (DETECTED, A_DONE, "a_text"), "B": (A_DONE, B_DONE, "b_text"), "C": (B_DONE, ACCEPTED, "c_text")}


def max_tokens_for(ln: dict, stage: str) -> int:
    if stage == "A":
        _, _, w, h = quad_bbox(json.loads(ln["quad"]))
        return int(min(1024, 8 * w / max(h, 1) + 32))
    return int(min(1024, 3 * len(ln["a_text"] or "") + 32))


async def _page(rec: VLLMRec, cfg: dict, st: State, row, key: str, stage: str):
    img = cv2.imread(row["path"])
    if img is None:
        return row, None, "read_error"
    lines = [dict(r) for r in st.lines(row["image_id"])]
    pad, mh = cfg["crop"]["pad"], cfg["crop"]["vlm_min_height"]

    async def one(ln):
        crop = crop_quad(img, json.loads(ln["quad"]), pad, mh)
        return await rec.recognize_one(crop, max_tokens_for(ln, stage))

    outs = await asyncio.gather(*(one(ln) for ln in lines))
    for ln, o in zip(lines, outs):
        ln[key] = o
    return row, lines, None


def _decide(stage: str, lines: list[dict], vote_cfg: dict) -> tuple[str | None, str | None]:
    if stage == "A":
        for ln in lines:
            bad = check_single(ln["a_text"], "A")
            if bad:
                return bad, f"box {ln['idx']} ({ln['kind']}): A={ln['a_text']!r}"[:500]
        return None, None
    return vote_page(lines, vote_cfg, stage, "b_text" if stage == "B" else "c_text")


async def run_stage(cfg: dict, st: State, stage: str, max_pages: int | None = None) -> dict:
    src, dst, key = STAGES[stage]
    rec = VLLMRec(cfg["voters"][stage], cfg["vlm"])
    vote_cfg = cfg["vote"]
    stats: dict[str, int] = {}
    try:
        rows = st.pages_in(src, max_pages or 10**12)
        if not rows:
            return {"pages": 0}
        await rec.wait_ready(cfg["vlm"]["server_wait_s"])
        t0, done, consecutive_err = time.time(), 0, 0
        group = 16
        for k in range(0, len(rows), group):
            results = await asyncio.gather(*(_page(rec, cfg, st, r, key, stage) for r in rows[k:k + group]))
            for row, lines, err in results:
                iid = row["image_id"]
                if err:
                    st.drop(iid, err, row["path"])
                    stats[err] = stats.get(err, 0) + 1
                    continue
                if any(ln[key] is None for ln in lines):
                    consecutive_err += 1
                    stats["request_error_retry_later"] = stats.get("request_error_retry_later", 0) + 1
                    if consecutive_err >= cfg["vlm"]["max_consecutive_errors"]:
                        raise RuntimeError("too many consecutive request errors; is the vLLM server healthy?")
                    continue
                consecutive_err = 0
                reason, detail = _decide(stage, lines, vote_cfg)
                with st.tx() as db:
                    db.executemany(f"UPDATE lines SET {key}=? WHERE image_id=? AND idx=?",
                                   [(ln[key], iid, ln["idx"]) for ln in lines])
                    if reason:
                        st.set_state(iid, DROPPED, reason, detail)
                    elif dst == ACCEPTED:
                        n_text, direction = finalize_page(st, iid, lines, vote_cfg)
                        st.set_state(iid, ACCEPTED, n_lines=n_text, direction=direction)
                    else:
                        st.set_state(iid, dst)
                res = reason or dst
                stats[res] = stats.get(res, 0) + 1
            done += len(results)
            log.info("pass %s: %d/%d pages, %.2f pages/s, %s", stage, done, len(rows),
                     done / (time.time() - t0), stats)
        stats["pages"] = done
        stats["seconds"] = round(time.time() - t0, 1)
        return stats
    finally:
        await rec.close()
