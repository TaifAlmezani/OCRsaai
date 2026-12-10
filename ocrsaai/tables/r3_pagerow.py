"""Full-page rows of the R3 export (DATA_REQUEST v6.2, 1.1, 1.5 and R3 (b) "Unit": the full page is best): one row
per page, the page image with its Markdown, every table as HTML in its place. Called by r3_export.main when the
export runs with --rows page or every batch sets r3_export.rows: page (default table: the table-crop rows, unchanged).

A page row:
  id "R3_<page id>", image images/R3_<page id>.png (the page image as the pipeline rendered it), text (below),
  language "ar", languages (r3_export.languages over the cells of every table and the text outside them), source
  (source name, PDF, page, page URL), licence (r3_export.licence_of; a journal row names its article) and credit on
  journal rows (authors, title, journal, year, licence, URL; CC BY asks for it), labeller, checked_by, label_method,
  group, group_name and split (r3_export.group_of and split_of: every table of a page is on the page's side),
  capture, doc_type "table_page", tables (request 1.5: one {dir, row_header, totals_row} per table, in the order the
  tables stand in text), source_doc_type, table_details (same order: table id, k, box_in_page, has_spans,
  header_rows, mirror_layout, styled, label_method, labeller, checked_by of each table), label_parts ({"tables": the
  label_method of each table, "page_text": "model+person" when a person saved the page text in the review page, else
  "model"}), page_text_by (the id of that person, or "model"), and machine_checks when label_method is
  model+machine_check (what confirmed each machine-confirmed table, prefixed "table <n>: ", and "page text: ..." for
  a Gemini page text no person saved).

text: r3_pagetext.join of the page text (the text a person saved, r3_pagetext.saved_text, else the latest good Gemini
draft of the batch's pagetext.prompt_version) with the table labels: a person's saved grid, or for a
machine-confirmed table the grid the review page shows (r3_review.shown_grid of the decided grid), as r3_export
delivers them. join writes each table with r3_format.to_html(r3_format.delivered(grid)), each figure (a chart, image
or seal box, and a table Gemini called not a table) as its <img src="images/bbox_X0_Y0_X1_Y1.jpg" /> tag with the 0 to
1000 box the draft step stored, and applies r3_format.deliver_text to every other line: tatweel next to a letter
dropped and a percent value written number first (T's label rules of 9 Dec, I/L and Q). Digits, separators and
every other character of the page text are left as Gemini wrote them ("as printed", request 1.1).

A page goes out only when all of these hold, else it is held back with every reason found:
  - it has a good page-text draft (a page whose draft failed twice, or that was never drafted, is held);
  - every table on it that is not "not_table" is approved by r3_export.approval: saved by a person in the people
    file (eval: with a second person, unless person_eval_one_check), or machine_confirmed with the batch's
    r3_export.machine_confirmed (eval: machine_eval). A skipped table holds its page;
  - every such table has its mark in the page text, and no table is printed sideways (tables.rotation; the page
    text and figure boxes refer to the page as it is, so the page is not turned);
  - on the eval side, page text no person saved needs machine_eval (T, 10 Dec: Gemini's page text is trusted, eval
    included; T reviews at most 30 pages);
  - the labeller and the second checker are not the same person.
labeller: the first person among the tables in text order, else the person who saved the page text, else "machine".
checked_by: the first second checker among the tables, or null. label_method: model+person only when every table
was saved by a person and a person saved the page text; otherwise model+machine_check (r3_export.MACHINE_METHOD),
also for a page whose tables a person saved but whose page text only Gemini wrote, since that text no person
checked. label_parts says which part is which.

Figure text evidence (figure_text.jsonl, one line per delivered row with a figure): the PDF text layer is read over
the whole page (pdfnumbers.read_words; a scan, a turned page or a glyph-code layer gives none) and a word is "figure
only" when its centre is inside a figure box and the same token appears nowhere else on the page. Tokens are numbers
of two or more digits (compared by their digits) and Latin words of three or more letters (lower case); Arabic text
of the layer is not trusted (pdftext.py). r3_check fails a row whose text outside tables and figure tags holds a
figure-only token.

Phone-photo and augmented page rows are task T25: --photos other than none stops the page export.

export_pages writes into --out: r3_tables.jsonl (the page rows), images/R3_<page>.png, hashes.jsonl (id, sha256,
dHash of each image), figure_text.jsonl and export_report.md (pages and tables delivered, who checked them, pages held
back by reason and their ids). build_page gives one page's row and reasons without writing anything; r3_collect uses
it for its draft rows.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2

from . import r3_export as ex
from . import r3_format, r3_pagetext as pt
from .common import local
from .pdftext import NUM, digits_key

FIGURE_TAG = re.compile(r'<img src="images/bbox_(\d+)_(\d+)_(\d+)_(\d+)\.jpg" />')
TABLE_HTML = re.compile(r"<table\b.*?</table>", re.S)
LATIN_WORD = re.compile(r"[A-Za-z]{3,}")
PAGE_TEXT = "page text: Gemini draft (prompt {p}), no person; format checks passed (every mark once, no table, " \
            "figure tags, no loop)"


def page_source(rec: dict) -> str:
    src = rec.get("src") or {}
    name = rec["source"] + (f" ({src['source_name']})" if src.get("source_name") else "")
    parts = [name, f"PDF {Path(rec['pdf']).name}", f"page {rec['page']}"]
    if src.get("page_url"):
        parts.append(f"page URL {src['page_url']}")
    return "; ".join(parts)


def tokens(text: str) -> set[str]:
    out = {digits_key(m) for m in NUM.findall(text or "") if len(digits_key(m)) >= 2}
    return out | {w.lower() for w in LATIN_WORD.findall(text or "")}


def outside_tables(text: str) -> str:
    return FIGURE_TAG.sub("", TABLE_HTML.sub("", text or ""))


def table_names(markdown: str) -> list[str]:
    out = []
    for line in markdown.splitlines():
        m = pt.MARK.fullmatch(line.strip())
        if m and m.group(1) == "TABLE":
            out.append(f"TABLE {m.group(2)}")
    return out


def draft_failure(db: sqlite3.Connection, page: str, prompt: str) -> str | None:
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pagetext'").fetchone():
        return None
    r = db.execute("SELECT error FROM pagetext WHERE page=? AND prompt=? AND NOT ok ORDER BY attempt DESC LIMIT 1",
                   (page, prompt)).fetchone()
    return r["error"] if r else None


def build_page(db: sqlite3.Connection, prow: sqlite3.Row, people: dict, bset: dict, allow_unchecked: bool = False
               ) -> dict:
    """{"page", "row" (None when the text cannot be written), "reasons" (empty when the page goes out), "group",
    "split", "machine_tables", "person_tables"}. Reads only; the split registry is not added to."""
    from .r3_review import shown_grid
    pid = prow["id"]
    rec = json.loads(prow["rec"])
    tabs = list(db.execute("SELECT * FROM tables WHERE page=? ORDER BY k", (pid,)))
    group, group_name = ex.group_of(rec)
    split = ex.split_of(group, record=False)
    out = {"page": pid, "row": None, "reasons": [], "group": group, "split": split, "machine_tables": 0,
           "person_tables": 0}
    reasons = out["reasons"]
    shim = SimpleNamespace(c=db)
    prompt = bset["pagetext_prompt"]
    d = pt.draft(shim, pid, prompt)
    saved = pt.saved_text(shim, pid)
    if saved and str(saved["by"]) not in people:
        saved = None
    labelled = [t for t in tabs if t["status"] != "not_table"]
    if not labelled:
        reasons.append("no table on the page")
    if d is None:
        why = draft_failure(db, pid, prompt)
        reasons.append(f"page-text draft failed ({why})" if why else "no page-text draft")
    turned = sorted({t["rotation"] for t in labelled if t["rotation"]})
    if turned:
        reasons.append(f"a table is printed sideways (rotation {', '.join(map(str, turned))})")
    aps, grids = {}, {}
    for t in labelled:
        ap = ex.approval(db, t, rec, people, bset, allow_unchecked, record=False)
        aps[t["id"]] = ap
        if ap["reason"]:
            reasons.append(f"table {t['id']}: {ap['reason']}")
            res = {r["source"]: json.loads(r["data"]) if r["data"] else {} for r in db.execute(
                "SELECT source, data FROM results WHERE tbl=? AND source IN ('decided', 'inventory')", (t["id"],))}
            grids[t["id"]] = shown_grid(json.loads(t["final"]) if t["final"] else None, res.get("decided") or {},
                                        res.get("inventory") or {})
        else:
            grids[t["id"]] = ap["grid"]
    if d is None or not labelled:
        return out
    md = saved["markdown"] if saved else d["markdown"]
    names = table_names(md)
    order = [d["marks"][n]["table"] for n in names if n in d["marks"]]
    by_id = {t["id"]: t for t in labelled}
    for t in labelled:
        if order.count(t["id"]) != 1:
            reasons.append(f"table {t['id']}: its mark is not once in the page text")
    order = [tid for tid in dict.fromkeys(order) if tid in by_id]
    if len(order) != len(labelled):
        return out
    if any(not (grids.get(tid) or {}).get("cells") for tid in order):
        reasons.append("a table has no label to write")
        return out
    text = pt.join(md, d["marks"], {n: grids[d["marks"][n]["table"]] for n in names if n in d["marks"]})
    text_person = saved is not None
    if split == "eval" and not text_person and not bset["machine_eval"] and not allow_unchecked:
        reasons.append("eval, page text not checked by a person")
    entries, details, parts, checks, persons, checkers, cells = [], [], [], [], [], [], []
    for i, tid in enumerate(order, 1):
        t, ap = by_id[tid], aps[tid]
        machine = ap["machine"]
        label = r3_format.delivered(grids[tid])
        meta = r3_format.table_meta(label)
        method = ex.MACHINE_METHOD if machine else "model+person"
        if ap["reason"] is None:
            out["machine_tables" if machine else "person_tables"] += 1
            if machine:
                checks += [f"table {i}: {c}" for c in ex.machine_checks(ap["decided"])]
            else:
                persons.append(ap["labeller"])
                if ap["checked_by"]:
                    checkers.append(ap["checked_by"])
        entries.append({k: meta[k] for k in ("dir", "row_header", "totals_row")})
        details.append({"table": tid, "k": t["k"], "box_in_page": json.loads(t["box"]),
                        "has_spans": meta["has_spans"], "header_rows": meta["header_rows"],
                        "mirror_layout": bool(grids[tid].get("mirror")),
                        "styled": [str(x) for x in grids[tid].get("styled") or [] if isinstance(x, str)],
                        "label_method": method if ap["reason"] is None else "model",
                        "labeller": ap["labeller"] if ap["reason"] is None else None,
                        "checked_by": ap["checked_by"] if ap["reason"] is None else None})
        parts.append(details[-1]["label_method"])
        cells += label["cells"] + ([{"text": label["caption"]}] if label.get("caption") else [])
    saver = people[str(saved["by"])] if text_person else None
    if not text_person:
        checks.append(PAGE_TEXT.format(p=prompt))
    labeller = persons[0] if persons else saver or ex.MACHINE_LABELLER
    checked_by = checkers[0] if checkers else None
    if checked_by is not None and checked_by == labeller:
        reasons.append("labeller and checker are the same person")
    all_person = text_person and all(p == "model+person" for p in parts)
    row = {"id": "R3_" + pid, "image": f"images/R3_{pid}.png", "text": text, "language": "ar"}
    langs = ex.languages({"cells": cells + [{"text": outside_tables(text)}]})
    if langs:
        row["languages"] = langs
    row.update({
        "source": page_source(rec), "licence": ex.licence_of(rec["source"], rec.get("src") or {}),
        **({"credit": ex.credit_of(rec.get("src") or {})} if rec["source"] == "journals" else {}),
        "labeller": labeller, "checked_by": checked_by,
        "label_method": "model+person" if all_person else ex.MACHINE_METHOD,
        "group": group, "group_name": group_name, "split": split,
        "capture": "scan" if rec.get("scan") else "digital", "doc_type": "table_page",
        "tables": entries, "source_doc_type": ex.DOC_TYPE.get(rec["source"], "unknown"), "table_details": details,
        "label_parts": {"tables": parts, "page_text": "model+person" if text_person else "model"},
        "page_text_by": saver or "model"})
    if not all_person:
        row["machine_checks"] = checks
    out["row"] = row
    return out


def figure_text(rec: dict, prow: sqlite3.Row, text: str) -> dict:
    """{"layer": "ok" or why there is no evidence, "figures": [{"box", "only"}]} for the figure tags of a page text."""
    from .pdfnumbers import read_words
    boxes = [list(map(int, m.groups())) for m in FIGURE_TAG.finditer(text)]
    if rec.get("scan"):
        return {"layer": "scan", "figures": [{"box": b, "only": []} for b in boxes]}
    W, H = json.loads(prow["size"]) if prow["size"] else (None, None)
    if not W:
        return {"layer": "no page size", "figures": [{"box": b, "only": []} for b in boxes]}
    try:
        words, why = read_words(str(local(rec["pdf"])), rec["page"], [0, 0, W, H], (W, H))
    except Exception as e:
        words, why = [], f"text layer unreadable: {str(e)[:80]}"
    if why or not words:
        return {"layer": why or "no text layer", "figures": [{"box": b, "only": []} for b in boxes]}
    px = [[b[0] * W / 1000, b[1] * H / 1000, b[2] * W / 1000, b[3] * H / 1000] for b in boxes]

    def inside(w, b):
        x, y = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
        return b[0] <= x <= b[2] and b[1] <= y <= b[3]

    rest = tokens(" ".join(w["text"] for w in words if not any(inside(w, b) for b in px)))
    figs = []
    for b, p in zip(boxes, px):
        mine = tokens(" ".join(w["text"] for w in words if inside(w, p)))
        figs.append({"box": b, "only": sorted(mine - rest)})
    return {"layer": "ok", "figures": figs}


def first_reason(reasons: list[str]) -> str:
    r = reasons[0]
    return "a table: " + r.split(": ", 1)[1] if r.startswith("table ") and ": " in r else r


def export_pages(a, db_paths: dict[str, Path] | None = None) -> dict:
    """The page-row export of r3_export.main (a: its parsed arguments). Returns the counts of the report."""
    if a.photos != "none":
        raise SystemExit("--photos is not built for page rows yet (phone-photo page rows are task T25)")
    people = ex.read_people(a.people)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()) and not (out / "r3_tables.jsonl").exists():
        raise SystemExit(f"{out} is not empty and holds no earlier R3 export")
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows, hashes, figs = [], [], []
    held, held_ids = Counter(), {}
    per: dict[str, Counter] = {}
    for batch in dict.fromkeys(a.batches):
        path = (db_paths or {}).get(batch) or ex.DATA / "tables" / batch / "tables.db"
        if not path.exists():
            raise SystemExit(f"no tables.db for {batch}: {path}")
        bset = ex.batch_settings(batch)
        n = per[batch] = Counter()
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        n["tables"] = db.execute("SELECT COUNT(*) FROM tables WHERE status != 'not_table'").fetchone()[0]
        for prow in db.execute("SELECT * FROM pages ORDER BY id").fetchall():
            n["pages"] += 1
            res = build_page(db, prow, people, bset, a.dry_run_allow_unchecked)
            if res["reasons"]:
                why = first_reason(res["reasons"])
                held[why] += 1
                held_ids.setdefault(why, []).append(f"{prow['id']}: {'; '.join(res['reasons'])}")
                continue
            ex.split_of(res["group"])
            row = res["row"]
            n["pages delivered"] += 1
            n["tables delivered"] += len(row["tables"])
            n["machine tables delivered"] += res["machine_tables"]
            n["person tables delivered"] += res["person_tables"]
            n["pages " + row["label_method"]] += 1
            ip = out / row["image"]
            src = local(prow["image"])
            if src.suffix.lower() == ".png":
                shutil.copyfile(src, ip)
            else:
                cv2.imwrite(str(ip), cv2.imread(str(src)))
            img = cv2.imread(str(ip))
            if img is None:
                raise SystemExit(f"{prow['id']}: cannot read the page image {prow['image']}")
            hashes.append({"id": row["id"], "sha256": hashlib.sha256(ip.read_bytes()).hexdigest(),
                           "dhash": ex.dhash(img)})
            if FIGURE_TAG.search(row["text"]):
                figs.append({"id": row["id"], **figure_text(json.loads(prow["rec"]), prow, row["text"])})
            rows.append(row)
        db.close()
    keep = {Path(r["image"]).name for r in rows}
    for d in ("images", "pages"):
        if (out / d).is_dir():
            for f in (out / d).iterdir():
                if f.name not in keep:
                    f.unlink()
    for name, items in (("r3_tables.jsonl", rows), ("hashes.jsonl", hashes), ("figure_text.jsonl", figs)):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_split = Counter(r["split"] for r in rows)
    tab_split = Counter()
    for r in rows:
        tab_split[r["split"]] += len(r["tables"])
    total = sum(per.values(), Counter())
    rep = [ex.REHEARSAL, ""] if a.dry_run_allow_unchecked else []
    rep += [f"# R3 export, full pages: {', '.join(dict.fromkeys(a.batches))}", "",
            f"Pages in the databases: {total['pages']} ("
            f"{', '.join(b + ' ' + str(c['pages']) for b, c in per.items())}); "
            f"tables on them (not counting not_table): {total['tables']}",
            f"Pages delivered: {len(rows)} (train {by_split['train']}, eval {by_split['eval']}), holding "
            f"{total['tables delivered']} tables (train {tab_split['train']}, eval {tab_split['eval']})",
            f"Tables in delivered pages: saved by a person {total['person tables delivered']}, machine-confirmed "
            f"{total['machine tables delivered']}",
            f"Page rows by label_method: model+person {total['pages model+person']}, {ex.MACHINE_METHOD} "
            f"{total['pages ' + ex.MACHINE_METHOD]}",
            f"Pages held back: {sum(held.values())}", "", "| Held back because (first reason) | Pages |", "|---|---|"]
    rep += [f"| {k} | {v} |" for k, v in held.most_common()]
    rep += ["", "| Batch | Pages | Delivered | Tables delivered | of them machine-confirmed |", "|---|---|---|---|---|"]
    rep += [f"| {b} | {c['pages']} | {c['pages delivered']} | {c['tables delivered']} | "
            f"{c['machine tables delivered']} |" for b, c in per.items()]
    rep += ["", f"People file: {a.people}", f"Split registry: {ex.SPLITS}", ""]
    for k, ids in held_ids.items():
        rep += [f"## {k}", ""] + [f"- {i}" for i in ids] + [""]
    (out / "export_report.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep[:rep.index(f"People file: {a.people}") + 2]))
    return {"seen": {b: c["pages"] for b, c in per.items()}, "exported": len(rows), "by_split": dict(by_split),
            "left": dict(held), "photo_rows": 0, "machine": dict(Counter(r["split"] for r in rows
                                                                         if r["label_method"] == ex.MACHINE_METHOD)),
            "rows": "page", "tables_exported": total["tables delivered"],
            "per_batch": {b: dict(c) for b, c in per.items()}}
