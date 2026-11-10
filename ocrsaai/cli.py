"""Command line entry point: python -m ocrsaai <command>. Normally run through ./ocr.sh."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

from ocrsaai import config
from ocrsaai.state import A_DONE, B_DONE, DETECTED, INGESTED, State


def _requeue(st: State, reasons: list[str] | None) -> int:
    rows = st.db.execute("SELECT image_id, drop_reason FROM pages WHERE state='DROPPED'").fetchall()
    n = 0
    with st.tx() as db:
        for r in rows:
            reason = r["drop_reason"] or ""
            if reasons and reason not in reasons:
                continue
            if reason.endswith("_A"):
                target = DETECTED
            elif reason.endswith("_B"):
                target = A_DONE
            elif reason.endswith("_C"):
                target = B_DONE
            else:
                target = INGESTED
                for t in ("lines", "paras", "blocks"):
                    db.execute(f"DELETE FROM {t} WHERE image_id=?", (r["image_id"],))
            db.execute("UPDATE pages SET state=?, drop_reason=NULL, drop_detail=NULL WHERE image_id=?",
                       (target, r["image_id"]))
            n += 1
    return n


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ocrsaai")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest"); p.add_argument("paths", nargs="+"); p.add_argument("--root", default="/input")
    p = sub.add_parser("pass1"); p.add_argument("--max-pages", type=int)
    p = sub.add_parser("pass"); p.add_argument("stage", choices=["A", "B", "C"]); p.add_argument("--max-pages", type=int)
    sub.add_parser("write")
    p = sub.add_parser("push"); p.add_argument("--force", action="store_true")
    sub.add_parser("status")
    p = sub.add_parser("drops"); p.add_argument("--reason"); p.add_argument("--limit", type=int, default=20)
    sub.add_parser("qa")
    sub.add_parser("qa-report")
    p = sub.add_parser("requeue"); p.add_argument("--reason", action="append")
    sub.add_parser("selftest-paddle")
    p = sub.add_parser("bakeoff"); bsub = p.add_subparsers(dest="bcmd", required=True)
    b = bsub.add_parser("init"); b.add_argument("--n", type=int, default=200)
    b = bsub.add_parser("run"); b.add_argument("--voter", required=True)
    bsub.add_parser("report")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = config.load(a.config)
    st = State(cfg["paths"]["state_db"])
    out: object = None

    if a.cmd == "ingest":
        from ocrsaai.ingest import ingest
        out = ingest([Path(x) for x in a.paths], Path(a.root), cfg, st)
    elif a.cmd == "pass1":
        from ocrsaai.paddle_worker import Pass1
        out = Pass1(cfg).run(st, a.max_pages)
    elif a.cmd == "pass":
        from ocrsaai.vlm_pass import run_stage
        out = asyncio.run(run_stage(cfg, st, a.stage, a.max_pages))
    elif a.cmd == "write":
        from ocrsaai.writer import write
        out = write(cfg, st)
    elif a.cmd == "push":
        from ocrsaai.push_hf import push
        out = push(cfg, st, a.force)
    elif a.cmd == "status":
        from ocrsaai.qa import qa_stats
        out = {"pages": st.counts(), "qa": qa_stats(st),
               "files": dict(zip(("written", "uploaded"), st.db.execute(
                   "SELECT COUNT(*), COUNT(uploaded) FROM files").fetchone()))}
    elif a.cmd == "drops":
        q = "SELECT source, drop_reason, drop_detail FROM pages WHERE state='DROPPED'"
        args: list = []
        if a.reason:
            q += " AND drop_reason=?"
            args.append(a.reason)
        q += " ORDER BY seq LIMIT ?"
        args.append(a.limit)
        for r in st.db.execute(q, args):
            print(f"{r['source']}\t{r['drop_reason']}\t{r['drop_detail']}")
        return
    elif a.cmd == "qa":
        from ocrsaai.qa import serve
        serve(cfg, st)
        return
    elif a.cmd == "qa-report":
        from ocrsaai.qa import qa_stats
        out = qa_stats(st)
    elif a.cmd == "requeue":
        out = {"requeued": _requeue(st, a.reason)}
    elif a.cmd == "selftest-paddle":
        from ocrsaai.paddle_worker import selftest
        selftest(cfg)
        return
    elif a.cmd == "bakeoff":
        from ocrsaai import bakeoff
        if a.bcmd == "init":
            out = {"gold_pages_created": bakeoff.init(cfg, st, a.n)}
        elif a.bcmd == "run":
            out = str(bakeoff.run_paddle(cfg) if a.voter == "ppocr" else asyncio.run(bakeoff.run_vllm(cfg, a.voter)))
        else:
            out = str(bakeoff.report(cfg))
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
