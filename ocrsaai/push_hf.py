"""Uploads the staged Parquet files and the dataset card to the private Hugging Face repo.
Blocked until the QA sample reaches the target precision, unless --force is given."""
from __future__ import annotations

import logging
import os
import time

from huggingface_hub import HfApi

from ocrsaai.qa import qa_stats
from ocrsaai.state import UPLOADED, State
from ocrsaai.writer import write_card

log = logging.getLogger("push")


def push(cfg: dict, st: State, force: bool = False) -> dict:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set. Put it in .env (see .env.example).")
    q = qa_stats(st)
    need = min(cfg["qa"]["sample_lines"], q["total_lines"])
    if not force and q["total_lines"] > 0:
        if q["reviewed"] < need or q["precision"] < cfg["qa"]["min_precision"]:
            raise SystemExit(
                f"QA gate not passed: reviewed {q['reviewed']}/{need} lines, precision "
                f"{q['precision']:.4f} (need >= {cfg['qa']['min_precision']}). Run `./ocr.sh qa` "
                "or push with --force.")
    pending = [r[0] for r in st.db.execute("SELECT path FROM files WHERE uploaded IS NULL")]
    if not pending:
        return {"uploaded_files": 0}
    write_card(cfg, st)
    repo = cfg["output"]["repo_id"]
    api = HfApi(token=token)
    api.create_repo(repo, repo_type="dataset", private=bool(cfg["output"]["private"]), exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=cfg["paths"]["out_dir"],
                      allow_patterns=pending + ["README.md"],
                      commit_message=f"Add {len(pending)} parquet file(s)")
    now = time.time()
    with st.tx() as db:
        for p in pending:
            db.execute("UPDATE files SET uploaded=? WHERE path=?", (now, p))
            db.execute("UPDATE pages SET state=?, updated_at=? WHERE out_file=?", (UPLOADED, now, p))
    log.info("uploaded %d files to %s", len(pending), repo)
    return {"uploaded_files": len(pending), "repo": repo}
