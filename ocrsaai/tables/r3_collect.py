"""Gathers every R3 batch into one folder: the machine drafts, the person-checked delivery, and the person's review
record, so the whole labelled set and the reviewed version sit in one place (for example for a later upload, which
this module never does).

  ./tables_r3.sh all collect [--out <dir>] [--people <yaml>] [--batches b1 b2 ...]
  python -m ocrsaai.tables.r3_collect [--out <dir>] [--people <yaml>] [--batches b1 b2 ...] [--timeout s]

The batches are the setting r3_collect.batches of tables.yaml (a new R3 batch is added there), or --batches. Every
batch database is first copied with the sqlite backup API from a read-only connection (safe while a review page is
saving; the copy is made inside a read transaction that waits at most --timeout seconds for a lock, since the
backup call alone would wait for ever), and everything is then read from those copies, so the whole folder is one snapshot and no batch database is
ever written. No pipeline step runs, nothing is sent anywhere, nothing is paid.

The folder (default DATA_ROOT/tables/r3/collected, or r3_collect.out of tables.yaml relative to DATA_ROOT) is built
next to the old one in <out>.tmp and put in its place only when every part has been written; when a batch database
is missing or locked the run stops with a message naming it and the old folder stays as it was. A rerun rebuilds the
folder from the databases; with no change in them every file is the same but the build time in the manifest.

  draft/r3_draft.jsonl   every table that has a machine label, the label the review page shows (r3_review.shown_grid:
                         the person's saved grid when there is one, else the decided grid), in the row format of
                         r3_export.row_of with label_method "model" (or "model+person" when checked), labeller and
                         checked_by the people ids when checked (else null), and the split from the registry without
                         adding to it. Extra fields: batch; checked (a person in the people file saved it, the export
                         rule); review_status (tables.status); cells (number of cells); cells_to_look_at (cells of
                         the machine label the review page does not show green; the rule of confirmed() in
                         r3_review_ui.html: how "gemini+pdf", "gemini+pdf row", a "rule: ... matches the PDF digits"
                         or a "vote" that matches the PDF row or Gemini, and never an edited cell or one whose PDF row
                         check says differs or digits_match); structure_flags (the notes of the table's structure
                         flags); flags (count per flag kind). A source with no licence in r3_export.LICENCE gets
                         r3_export.licence_of's "unknown: ..." line (request 1.3); the export itself still refuses it.
  draft/images, draft/pages   the table crops (r3_export.crop_of) and page images of the draft rows
  draft/no_label.jsonl   tables without a machine label (for example skipped before Gemini), with their status
  final/                 r3_export of all batches (r3_export.main on the copies, with the people file): only tables a
                         person saved, eval tables only after the second check, exactly as the export delivers them,
                         with its export_report.md; then r3_check on it, check_report.md next to it.
  reviews/reviews.jsonl  one row per person-saved table: batch, table, id, page, group, split, by (the saved name),
                         labeller (its id), saved_at, edited_by, edited_at, checked_by, checker, checked_at,
                         check_edits, final (the stored grid as saved), text (the delivered HTML), machine_text (the
                         delivered HTML of the machine label) and diff, the person's changes to the machine label by
                         r3_review.check_edits: direction_changed, structure_changed, cells_changed (cells whose text
                         changed), header_cells_changed (th marks), table_fields_changed (caption, row_header,
                         totals_row, styled, mirror) and edits (the full list). A direction change alone is compared
                         with the columns turned back; when the layout of the cells changed, cells are not compared
                         one by one. diff is null when the table has no machine label. Times are UTC ISO.
  reviews/replaced.jsonl rows of an earlier reviews.jsonl that this run no longer has as they were (a table saved again,
                         or gone from its database), kept from run to run, so a saved version is never lost by a rerun
  reviews/db/<batch>.tables.db   the backup copies
  Machine-confirmed tables (status machine_confirmed, structure rule r3v2): in draft/ with label_method
                         r3_export.MACHINE_METHOD, labeller r3_export.MACHINE_LABELLER, machine_confirmed true and
                         machine_checks; they reach final/ only when the batch's r3_export.machine_confirmed allows
                         it, and are counted apart from the person-checked tables everywhere (manifest: machine-
                         confirmed, machine-confirmed in final; the audit result of r3_queue.audit_result).
  Full pages (r3_pagerow.py; when r3_export.rows is page in every batch, or with --rows page): final/ is the page-row
                         export and its check; draft/r3_pages.jsonl has one row per page: the page row as
                         r3_pagerow.build_page writes it (with the labels the review page shows for tables no one has
                         approved, so its label_method parts say "model" there; row null when the text cannot be
                         written), plus batch, page, delivered (true when final/ has it) and reasons (why it is held
                         back, empty when delivered); its image is the page in draft/pages. draft/r3_draft.jsonl and
                         reviews/ stay one row per table. The manifest then also counts per batch the pages, the
                         pages delivered, the tables in them (machine-confirmed apart) and the pages held back by
                         first reason, the pages the page text check (r3_textcheck.py) checked, corrected and held
                         back by its reasons (a page it holds also has that reason in its draft row), and the captions
                         the export dropped.
  augmented/             written by r3_augment, not by this step: kept as it is across the rebuild (moved into the
                         new folder before the swap) and counted in the manifest apart from final
  manifest.json, MANIFEST.md     per batch: tables, with a machine label, checked by a person, edited but not saved,
                         delivered in final, left out of final by reason, spend (sum of results.usd, by result
                         source); over all draft rows: counts by source, direction, split and checked; the licence of
                         each source; the code commit (with "+changes" when the work tree differs); the time.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import yaml

from . import common, r3_export, r3_format
from .review import norm_flags
from .r3_review import check_edits, person_done, shown_grid, snapshot

CONFIRMED = ("gemini+pdf", "gemini+pdf row", "vote")


def settings() -> dict:
    return (yaml.safe_load(open(common.REPO / "tables.yaml")) or {}).get("r3_collect") or {}


def iso(ts) -> str | None:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds") if ts else None


def norm(s) -> str:
    return " ".join(str(s if s is not None else "").split())


def confirmed(c: dict) -> bool:
    how = str(c.get("how") or "")
    rc = str((c.get("pdf_row") or {}).get("verdict") or "")
    if c.get("edited") or rc in ("differs", "digits_match"):
        return False
    if how == "vote":
        return rc == "match" or norm(c.get("text")) == norm((c.get("readings") or {}).get("gemini"))
    return how in CONFIRMED or (how.startswith("rule: ") and how.endswith(" matches the PDF digits"))


def backup(batch: str, src: Path, dst: Path, timeout: float) -> None:
    if not src.is_file():
        raise SystemExit(f"collect stopped: batch {batch} has no database at {src}. Nothing was changed; fix the "
                         f"batch list (r3_collect.batches in tables.yaml or --batches) or the path and run again.")
    try:
        s = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=timeout, isolation_level=None)
        d = sqlite3.connect(str(dst))
        try:
            s.execute("BEGIN")
            s.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
            s.backup(d)
            s.execute("COMMIT")
            d.execute("PRAGMA journal_mode=DELETE")
        finally:
            d.close()
            s.close()
    except sqlite3.Error as e:
        raise SystemExit(f"collect stopped: cannot read the database of batch {batch} ({src}): {e}. If a step is "
                         f"writing to it, run again when it has finished. Nothing was changed.")


def commit() -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=common.REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=common.REPO,
                               capture_output=True, text=True).stdout.strip()
        return head + ("+changes" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def diff_of(machine: dict | None, final: dict) -> dict | None:
    if not machine or not machine.get("cells"):
        return None
    edits = check_edits(snapshot(machine), final)
    fields = [e["field"] for e in edits if e["r"] is None and e["field"] not in ("dir", "structure")]
    return {"direction_changed": any(e["field"] == "dir" for e in edits),
            "structure_changed": any(e["field"] == "structure" for e in edits),
            "cells_changed": sum(1 for e in edits if e["field"] == "text"),
            "header_cells_changed": sum(1 for e in edits if e["field"] == "th"),
            "table_fields_changed": fields, "edits": edits}


def collect_batch(batch: str, copy: Path, out: Path, people: dict) -> dict:
    db = sqlite3.connect(f"file:{copy}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    res = defaultdict(dict)
    for r in db.execute("SELECT tbl, source, data FROM results WHERE source IN ('decided', 'inventory')"):
        res[r["tbl"]][r["source"]] = json.loads(r["data"]) if r["data"] else {}
    spend = {r["source"]: round(r["usd"], 4) for r in
             db.execute("SELECT source, SUM(usd) AS usd FROM results GROUP BY source HAVING SUM(usd) > 0")}
    pages = {p["id"]: p for p in db.execute("SELECT * FROM pages")}
    drafts, reviews, no_label = [], [], []
    n = Counter()
    for t in db.execute("SELECT * FROM tables ORDER BY id"):
        n["tables"] += 1
        p = pages[t["page"]]
        rec = json.loads(p["rec"])
        final = json.loads(t["final"]) if t["final"] else None
        decided = res[t["id"]].get("decided") or {}
        inv = res[t["id"]].get("inventory") or {}
        checked = person_done(t["status"], final, people)
        if final and not checked:
            n["edited, not saved by a person"] += 1
        grid = shown_grid(final, decided, inv)
        machine = shown_grid(None, decided, inv)
        if not grid or not grid.get("cells"):
            no_label.append({"batch": batch, "table": t["id"], "status": t["status"], "error": t["error"]})
            continue
        n["with a machine label"] += 1
        group, group_name = r3_export.group_of(rec)
        split = r3_export.split_of(group, record=False)
        labeller = people[str(final["by"])] if checked else None
        checker = people.get(str(final.get("checked_by"))) if checked and final.get("checked_by") else None
        mc = t["status"] == "machine_confirmed"
        row = r3_export.row_of(t, rec, grid, group, group_name, split,
                               r3_export.MACHINE_LABELLER if mc else labeller, checker,
                               "model+person" if checked else r3_export.MACHINE_METHOD if mc else "model")
        if mc:
            n["machine-confirmed"] += 1
            row.update({"machine_confirmed": True, "machine_checks": r3_export.machine_checks(decided)})
        flags = norm_flags(t["flags"])
        cells = (machine or grid)["cells"]
        row.update({"batch": batch, "checked": checked, "review_status": t["status"], "cells": len(cells),
                    "cells_to_look_at": sum(1 for c in cells if not confirmed(c)),
                    "structure_flags": [str(f.get("note") or "") for f in flags if f.get("kind") == "structure"],
                    "flags": dict(Counter(str(f.get("kind")) for f in flags))})
        drafts.append(row)
        cv2.imwrite(str(out / "draft" / row["image"]), r3_export.crop_of(t, p))
        if not (out / "draft" / row["page_image"]).exists():
            shutil.copyfile(common.local(p["image"]), out / "draft" / row["page_image"])
        if checked:
            n["checked by a person"] += 1
            reviews.append({
                "batch": batch, "table": t["id"], "id": row["id"], "page": t["page"], "group": group, "split": split,
                "by": final["by"], "labeller": labeller, "saved_at": iso(final.get("ts")),
                "edited_by": final.get("edited_by"), "edited_at": iso(final.get("edited_ts")),
                "checked_by": final.get("checked_by"), "checker": checker,
                "checked_at": iso(final.get("checked_ts")), "check_edits": final.get("check_edits"),
                "final": final, "text": r3_format.to_html(r3_format.delivered(final)),
                "machine_text": r3_format.to_html(r3_format.delivered(machine)) if machine and machine.get("cells")
                else None,
                "diff": diff_of(machine, final)})
    db.close()
    return {"drafts": drafts, "reviews": reviews, "no_label": no_label, "counts": dict(n), "spend": spend}


def draft_pages(batch: str, copy: Path, out: Path, people: dict, exported: set[str]) -> list[dict]:
    """One draft row per page of a batch (see the doc); copies the page images to draft/pages."""
    from .r3_pagerow import build_page
    bset = r3_export.batch_settings(batch)
    db = sqlite3.connect(f"file:{copy}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    rows = []
    for prow in db.execute("SELECT * FROM pages ORDER BY id").fetchall():
        res = build_page(db, prow, people, bset)
        row = res["row"]
        ids = ["R3_" + d["table"] for d in (row or {}).get("table_details") or []]
        if row is not None:
            row = {**row, "image": f"pages/{prow['id']}.png"}
            dst = out / "draft" / row["image"]
            if not dst.exists():
                shutil.copyfile(common.local(prow["image"]), dst)
        rows.append({"batch": batch, "page": prow["id"], "delivered": not res["reasons"] and bool(ids) and
                     all(i in exported for i in ids), "reasons": res["reasons"], "row": row})
    db.close()
    return rows


def write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()] if path.is_file() else []


def replaced(old: Path, new_rows: list[dict]) -> list[dict]:
    """Rows of the previous run's reviews/replaced.jsonl, then its reviews.jsonl rows that are not in new_rows."""
    keep = read_jsonl(old / "reviews" / "replaced.jsonl")
    now = {json.dumps(r, sort_keys=True, ensure_ascii=False) for r in new_rows}
    seen = {json.dumps(r, sort_keys=True, ensure_ascii=False) for r in keep}
    for r in read_jsonl(old / "reviews" / "reviews.jsonl"):
        k = json.dumps(r, sort_keys=True, ensure_ascii=False)
        if k not in now and k not in seen:
            keep.append(r)
            seen.add(k)
    return keep


def manifest_md(m: dict) -> str:
    out = ["# R3 collected tables", "",
           f"Built {m['built_at']} from code {m['commit']}. Batches: {', '.join(m['batches'])}. People file: "
           f"{m['people_file']}.", "",
           "Nothing in this folder was uploaded. `draft/` holds machine labels that no person has checked unless the "
           "row says `checked: true`; only `final/` is a delivery.", "",
           "| Batch | Tables | Machine label | Checked by a person | Machine-confirmed (no person) | Edited, not saved "
           "| In final | of them machine-confirmed | Spend $ |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b, s in m["per_batch"].items():
        c = s["counts"]
        out.append(f"| {b} | {c.get('tables', 0)} | {c.get('with a machine label', 0)} | "
                   f"{c.get('checked by a person', 0)} | {c.get('machine-confirmed', 0)} | "
                   f"{c.get('edited, not saved by a person', 0)} | {s['in_final']} | {s.get('machine_in_final', 0)} | "
                   f"{sum(s['spend'].values()):.2f} |")
    if m.get("rows") == "page":
        out += ["", "Final has one row per page (doc_type table_page).", "",
                "| Batch | Pages | Pages delivered | Tables delivered | of them machine-confirmed |",
                "|---|---:|---:|---:|---:|"]
        for b, c in (m["final"].get("per_batch") or {}).items():
            out.append(f"| {b} | {c.get('pages', 0)} | {c.get('pages delivered', 0)} | {c.get('tables delivered', 0)} "
                       f"| {c.get('machine tables delivered', 0)} |")
        tc, held = m["final"].get("page_text_check") or {}, m["final"].get("page_text_check_held") or {}
        out += ["", f"Page text check against the PDF text layer (Gemini-only page text, r3_textcheck): pages checked "
                f"{tc.get('pages checked', 0)}, corrected {tc.get('pages corrected', 0)} "
                f"({tc.get('words and numbers corrected', 0)} words and numbers), held back by it "
                f"{tc.get('pages held by it', 0)}" + (": " + ", ".join(f"{k} {v}" for k, v in held.items()) if held
                                                      else "") + ". Captions dropped as the line printed above the "
                f"table: {m['final'].get('captions_dropped', 0)}."]
    out += ["", f"Final: {m['final']['exported']} rows (train {m['final']['by_split'].get('train', 0)}, eval "
            f"{m['final']['by_split'].get('eval', 0)}); checker exit code {m['final']['check_exit']} "
            "(0 = every row passes). " + ("Pages held back (first reason):" if m.get("rows") == "page" else
                                          "Left out of final:"), ""]
    out += [f"- {k}: {v}" for k, v in m["final"]["left"].items()] or ["- none"]
    a = m.get("audit") or {}
    if a.get("audit_tables"):
        out += ["", f"Audit of machine-confirmed tables: {a['audit_tables']} queued, {a['saved']} saved by a person: "
                f"{a['unchanged']} unchanged, {a['changed']} changed"
                + (f" (at most {a['changed_upper_95']:.0%} changed, 95% upper bound)" if a["saved"] else "") + "."]
    ag = m.get("augmented") or {}
    out += ["", f"Augmented images (`augmented/`, r3_augment): {ag.get('rows', 0)} rows"
            + (" (" + ", ".join(f"{k} {v}" for k, v in sorted(ag["by"].items())) + ")" if ag.get("by") else "")
            + ". They are train only, carry no label of their own, are not in `final/` and are not counted in "
            "the R3 minimums."]
    out += ["", f"Reviews kept: {m['reviews']} saved tables in `reviews/reviews.jsonl`, {m['replaced']} earlier "
            "versions in `reviews/replaced.jsonl`.", "", "## Draft rows", ""]
    for k in ("source", "direction", "split", "checked"):
        out.append(f"- by {k}: " + ", ".join(f"{a} {b}" for a, b in m["draft"][k].items()))
    out += ["", "## Licence per source", ""] + [f"- {k}: {v}" for k, v in m["licence"].items()]
    out += ["", "## Spend per batch (USD, sum of results.usd by step)", ""]
    out += [f"- {b}: " + (", ".join(f"{k} {v:.3f}" for k, v in s["spend"].items()) or "0")
            for b, s in m["per_batch"].items()]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> dict:
    from . import r3_queue
    st = settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", nargs="+", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--people", default=None)
    ap.add_argument("--timeout", type=float, default=30.0, help="seconds to wait for a locked batch database")
    ap.add_argument("--rows", choices=["table", "page"], default=None,
                    help="final/ with one row per table or per page (default: the batches' r3_export.rows)")
    a = ap.parse_args(argv)
    batches = list(dict.fromkeys(a.batches or st.get("batches") or []))
    if not batches:
        raise SystemExit("no batches: set r3_collect.batches in tables.yaml or pass --batches")
    if a.rows is None:
        modes = {r3_export.batch_settings(b)["rows"] for b in batches}
        if len(modes) > 1:
            raise SystemExit(f"the batches set different r3_export.rows ({sorted(modes)}); pass --rows")
        a.rows = modes.pop()
    out = Path(a.out) if a.out else common.DATA / (st.get("out") or "tables/r3/collected")
    people_file = Path(a.people or r3_export.PEOPLE)
    people = r3_export.read_people(people_file)
    if out.exists() and any(f.name != "augmented" for f in out.iterdir()) and not (out / "manifest.json").exists():
        raise SystemExit(f"{out} is not empty and holds no earlier collect (no manifest.json); nothing was changed")
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        for d in ("draft/images", "draft/pages", "reviews/db"):
            (tmp / d).mkdir(parents=True, exist_ok=True)
        copies = {}
        for b in batches:
            copies[b] = tmp / "reviews" / "db" / f"{b}.tables.db"
            backup(b, common.DATA / "tables" / b / "tables.db", copies[b], a.timeout)
        per = {b: collect_batch(b, copies[b], tmp, people) for b in batches}
        drafts = [r for b in batches for r in per[b]["drafts"]]
        reviews = [r for b in batches for r in per[b]["reviews"]]
        write_jsonl(tmp / "draft" / "r3_draft.jsonl", drafts)
        write_jsonl(tmp / "draft" / "no_label.jsonl", [r for b in batches for r in per[b]["no_label"]])
        write_jsonl(tmp / "reviews" / "reviews.jsonl", reviews)
        old_versions = replaced(out, reviews)
        write_jsonl(tmp / "reviews" / "replaced.jsonl", old_versions)
        with contextlib.redirect_stdout(io.StringIO()):
            fin = r3_export.main(["--batches", *batches, "--out", str(tmp / "final"), "--people", str(people_file),
                                  "--rows", a.rows], db_paths=copies)
        chk = subprocess.run([sys.executable, "-m", "ocrsaai.tables.r3_check", str(tmp / "final")],
                             cwd=common.REPO, capture_output=True, text=True)
        if not (tmp / "final" / "check_report.md").exists():
            raise SystemExit(f"collect stopped: the checker did not run on final/: {chk.stderr[-2000:]}")
        rep = tmp / "final" / "check_report.md"
        rep.write_text(rep.read_text().replace(str(tmp / "final"), str(out / "final"), 1))
        final_rows = read_jsonl(tmp / "final" / "r3_tables.jsonl")
        exported = {r["id"] for r in final_rows}
        if a.rows == "page":
            exported = {"R3_" + d["table"] for r in final_rows for d in r.get("table_details") or []}
            write_jsonl(tmp / "draft" / "r3_pages.jsonl",
                        [x for b in batches for x in draft_pages(b, copies[b], tmp, people, exported)])
        sources = sorted({r["group"].split(":")[0] for r in drafts})
        m = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": commit(),
             "batches": batches, "people_file": str(people_file), "out": str(out), "rows": a.rows,
             "per_batch": {b: {"counts": per[b]["counts"], "spend": per[b]["spend"],
                               "in_final": sum(1 for r in per[b]["drafts"] if r["id"] in exported),
                               "machine_in_final": sum(1 for r in per[b]["drafts"] if r["id"] in exported
                                                       and r.get("machine_confirmed"))}
                           for b in batches},
             "audit": r3_queue.audit_result([t for b in batches for t in r3_queue.load(b, copies[b], people)]),
             "final": {**fin, "check_exit": chk.returncode},
             "reviews": len(reviews), "replaced": len(old_versions),
             "draft": {"source": dict(Counter(r["group"].split(":")[0] for r in drafts)),
                       "direction": dict(Counter(r["tables"][0]["dir"] for r in drafts)),
                       "split": dict(Counter(r["split"] for r in drafts)),
                       "checked": dict(Counter("checked" if r["checked"] else "not checked" for r in drafts))},
             "licence": {s: r3_export.licence_of(s) for s in sources}}
        aug = read_jsonl(out / "augmented" / "augmented.jsonl") if (out / "augmented").is_dir() else []
        m["augmented"] = {"rows": len(aug), "by": dict(Counter(f"{r.get('batch')}/{r.get('source_kind')}"
                                                              for r in aug))}
        (tmp / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n")
        (tmp / "MANIFEST.md").write_text(manifest_md(m))
        old = out.with_name(out.name + ".old")
        if old.exists():
            shutil.rmtree(old)
        if (out / "augmented").is_dir():
            (out / "augmented").rename(tmp / "augmented")
        if out.exists():
            out.rename(old)
        tmp.rename(out)
        if old.exists():
            shutil.rmtree(old)
    except BaseException:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(manifest_md(m))
    print(f"written to {out}")
    return m


if __name__ == "__main__":
    main()
