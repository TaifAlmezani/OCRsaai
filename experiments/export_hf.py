"""Builds a dataset version from the judge + review labels of one or more test folders and (with --push)
uploads it to the Hugging Face repo with a version tag.

  experiments/core.sh export_hf.py <judge> --config <config.yaml> ... --out /data/hf_v1 --version v1
                                   [--card-file <text file>] [--push]

Every page of each folder goes in. A line's label is what the review page (review_judge.py) would save
for it: Nuqta's text where Nuqta = AIN or the judge picked Nuqta, AIN's text where the judge picked AIN,
and for a flagged line the reviewer's label if one was saved, otherwise the judge's answer (the text the
review page puts in "Label to save"). Pages with no boxes go in as blank pages. Pages where a line has no
reading are left out.

The folders' state.db files are copied first (sqlite backup) and paragraphs/reading order are built on
the copies, so the live review page and its page states are not touched. Records use the pipeline's
schema (ocrsaai/writer.py); meta.voters.C is the judge model and meta.pipeline_version the version.
The card is the YAML header (splits, languages) plus the text of --card-file.
"""
import argparse
import json
import sqlite3
from pathlib import Path

import datasets as hfd

from ocrsaai.config import load
from ocrsaai.finalize import finalize_page
from ocrsaai.state import ACCEPTED, State
from ocrsaai.writer import FEATURES, build_record, split_of


def labels_for(page_keys: list[str], judged: dict, reviews: dict) -> dict[int, str] | None:
    texts = {}
    for k in page_keys:
        r = judged[k]
        if r["status"] == "missing":
            return None
        if r["status"] == "flag":
            text = reviews[k]["text"] if k in reviews else (r["answer"] or "")
        else:
            text = r["b"] if r["status"] == "judge_B" else r["a"]
        texts[int(k.split("|")[1])] = text
    return texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("judge")
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--card-file")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "tmp").mkdir(exist_ok=True)
    per_split: dict[str, list] = {}
    n_file: dict[str, int] = {}
    stats = {"pages": 0, "blank": 0, "lines": 0, "reviewed_lines": 0, "skipped_no_reading": 0}

    def flush(split: str) -> None:
        recs = per_split.pop(split, [])
        if recs:
            n = n_file.get(split, 0)
            hfd.Dataset.from_list(recs, features=FEATURES).to_parquet(str(out / "data" / f"{split}-{n:05d}.parquet"))
            n_file[split] = n + 1

    cfg = None
    for cfg_path in a.config:
        cfg = load(cfg_path)
        name = Path(cfg_path).parent.name
        rep = Path(cfg["paths"]["reports"])
        judged = json.loads((rep / f"judge_{a.judge}.json").read_text(encoding="utf-8"))
        rf = rep / f"review_{a.judge}.json"
        reviews = json.loads(rf.read_text(encoding="utf-8")) if rf.exists() else {}
        judge_model = json.loads((rep / f"cost_judge_{a.judge}.json").read_text(encoding="utf-8"))["model"]
        copy = out / "tmp" / f"{name}.db"
        src = sqlite3.connect(cfg["paths"]["state_db"])
        dst = sqlite3.connect(copy)
        src.backup(dst)
        src.close()
        dst.close()
        st = State(str(copy))
        by_page: dict[str, list[str]] = {}
        for k in judged:
            by_page.setdefault(k.split("|")[0], []).append(k)
        for (iid,) in st.db.execute("SELECT image_id FROM pages ORDER BY seq").fetchall():
            lines = [dict(x) for x in st.lines(iid)]
            if lines:
                keys = by_page.get(iid, [])
                texts = labels_for(keys, judged, reviews) if len(keys) == len(lines) else None
                if texts is None:
                    stats["skipped_no_reading"] += 1
                    continue
                with st.tx():
                    n_text, direction = finalize_page(st, iid, lines, cfg["vote"], texts)
                    st.set_state(iid, ACCEPTED, n_lines=n_text, direction=direction)
                stats["reviewed_lines"] += sum(k in reviews for k in keys)
            row = st.db.execute("SELECT * FROM pages WHERE image_id=?", (iid,)).fetchone()
            rec = build_record(st, row, cfg)
            rec["meta"]["voters"]["C"] = f"{judge_model} (judge)"
            rec["meta"]["pipeline_version"] = a.version
            stats["pages"] += 1
            stats["lines"] += len(rec["line_bboxes"])
            stats["blank"] += not rec["line_bboxes"]
            split = split_of(iid, cfg)
            per_split.setdefault(split, []).append(rec)
            if len(per_split[split]) >= int(cfg["output"]["rows_per_file"]):
                flush(split)
        st.db.close()
        print(name, stats, flush=True)
    for split in list(per_split):
        flush(split)

    splits = sorted(n_file)
    header = "---\nconfigs:\n- config_name: default\n  data_files:\n" + "".join(
        f"  - split: {s}\n    path: data/{s}-*.parquet\n" for s in splits) + \
        "language:\n- ar\n- en\ntask_categories:\n- image-to-text\ntags:\n- ocr\n---\n"
    body = Path(a.card_file).read_text(encoding="utf-8") if a.card_file else f"# {a.version}\n"
    (out / "README.md").write_text(header + body, encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print("built", stats, {s: n_file[s] for s in splits}, flush=True)

    if a.push:
        from huggingface_hub import HfApi
        api = HfApi()
        repo = cfg["output"]["repo_id"]
        api.create_repo(repo, repo_type="dataset", private=bool(cfg["output"]["private"]), exist_ok=True)
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(out),
                          allow_patterns=["data/*.parquet", "README.md"],
                          commit_message=f"{a.version}")
        api.create_tag(repo, tag=a.version, repo_type="dataset")
        print(f"pushed {repo}, tag {a.version}", flush=True)


if __name__ == "__main__":
    main()
