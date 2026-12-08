"""Batch report: what the machine steps did, what is left for a person, and what it cost.

  python -m ocrsaai.tables.report batch2        -> DATA_ROOT/tables/<batch>/report.md (also printed)

Counts come from tables.db, pages.jsonl and filtered.jsonl only, so the report can be rebuilt at any time.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from .common import batch_dir, read_jsonl
from .db import DB


def table(head: list[str], rows: list) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
           ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def build(batch: str) -> str:
    bd = batch_dir(batch)
    db = DB(bd / "tables.db")
    pages = {p["id"]: p for p in db.pages()}
    main = {pid for pid, p in pages.items() if not json.loads(p["rec"]).get("reserve")}
    tabs = db.tables()
    tmain = [t for t in tabs if t["page"] in main]
    out = [f"# Batch {batch}: machine run report", ""]

    filt = read_jsonl(bd / "filtered.jsonl")
    out += ["## Pages", "",
            f"{len(main)} pages picked, {len(pages) - len(main)} reserve, {len(tmain)} tables on the picked pages.",
            f"Left out before picking: {sum('font' in r['why'] for r in filt)} candidate pages whose fonts did not render, "
            f"{sum('chart' in r['why'] for r in filt)} whose only table boxes were charts. "
            f"Chart boxes dropped from picked pages: {sum(len(json.loads(p['rec']).get('dropped_boxes') or []) for p in pages.values())}.", ""]

    st = Counter(t["status"] for t in tmain)
    names = {"auto_ok": "accepted by rule", "needs_review": "needs a person", "reviewed": "checked by a person",
             "not_table": "not a table (Gemini)", "skipped": "skipped", "failed": "failed", "needs_qwen": "waiting for Qwen"}
    out += ["## Tables (picked pages)", ""] + table(["Status", "Tables"], [(names.get(k, k), v) for k, v in st.most_common()])
    nt = [t for t in tmain if t["status"] in ("not_table", "skipped", "failed")]
    if nt:
        out += ["", "Not labelled, with the reason:", ""] + [f"- `{t['id']}`: {t['error'] or t['status']}" for t in nt]

    acc, sup, how, fl, sk, rows_not_run = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
    banded = qwen_asked = qwen_ok = 0
    for t in tmain:
        d = (db.get(t["id"], "decided") or {}).get("data") or {}
        if d.get("accept"):
            acc[d["accept"]] += 1
        s = (db.get(t["id"], "structure") or {}).get("data") or {}
        if s.get("support"):
            sup["+".join(s["support"])] += 1
        for c in (d.get("grid") or {}).get("cells", []):
            how[c.get("how") or "?"] += 1
        kinds = set()
        for f in json.loads(t["flags"] or "[]"):
            if isinstance(f, dict):
                fl[f.get("kind")] += 1
                if f.get("kind") == "structure":
                    kinds.add(f["note"].split(":")[0])
        sk.update(kinds)
        if d.get("pdf_rows") and not d["pdf_rows"].get("ran"):
            rows_not_run[d["pdf_rows"].get("reason") or "?"] += 1
        g = db.get(t["id"], "gemini")
        banded += bool(g and (g["data"] or {}).get("banded"))
        q = db.get(t["id"], "qwen")
        qwen_asked += q is not None
        qwen_ok += bool(q and q["ok"])
    out += ["", "## How tables were settled", ""] + table(["Accepted by rule", "Tables"], acc.most_common())
    out += [""] + table(["Structure agreed by", "Tables"], sup.most_common())
    out += ["", f"Qwen asked on {qwen_asked} tables ({qwen_ok} usable answers). Gemini read {banded} tables in bands of rows.", ""]
    total = sum(how.values()) or 1
    labels = {"gemini+pdf": "Gemini matches the PDF digits", "vote": "two or more readers agree",
              "gemini only": "Gemini only (no second reading)", "unsure": "readers disagree (yellow)",
              "gemini+pdf row": "Gemini matches the PDF number in its row (digits and form)",
              "gemini+pdf row (digits)": "Gemini matches the PDF digits in its row, printed form differs (blue)",
              "rule: Gemini (no reading matches the PDF)": "readers disagree, no reading matches the PDF: Gemini's"}
    for r in ("gemini", "nuqta", "ain"):
        name = {"gemini": "Gemini", "nuqta": "Nuqta", "ain": "AIN"}[r]
        labels[f"rule: {r} matches the PDF digits"] = f"readers disagree, {name} matches the PDF digits under the cell"
        labels[f"rule: {r} matches the PDF row"] = (f"vote or rule overturned: {name} matches the PDF number in its "
                                                    "row (not shown as confirmed)")
    out += table(["Cells settled by", "Cells", "Share"],
                 [(labels.get(k, k), v, f"{100 * v / total:.1f}%") for k, v in how.most_common()])
    fnames = {"cell": "yellow: readers disagree", "digits": "red: digits differ from the PDF",
              "total": "red: total does not add up", "structure": "structure (banner)", "rule": "settled by the PDF-then-Gemini rule",
              "gemini_only": "Gemini-only note", "judge": "second check disagrees", "sample": "random check of an accepted page",
              "form": "blue: digits match the PDF in their row, printed form differs (PDF form offered)"}
    out += ["", "## Flags", ""] + table(["Flag", "Count"], [(fnames.get(k, k), v) for k, v in fl.most_common()])
    snames = {"columns": "label rows in mirrored column order (PDF row check)",
              "rows": "rows missing, extra or out of line against the PDF text (PDF row check)",
              "direction": "direction to confirm or Gemini's direction differs", "structure": "grid: sources disagree or rows lack cells",
              "tatweel": "read with the shortened-tatweel retry"}
    if sk:
        out += ["", "Structure flags by type (table banner):", ""] + \
            table(["Structure flag", "Tables"], [(snames.get(k, k), v) for k, v in sk.most_common()])
    if rows_not_run:
        out += ["", "PDF row check not run:", ""] + table(["Reason", "Tables"], rows_not_run.most_common())

    left_pages = {t["page"] for t in tmain if t["status"] == "needs_review"}
    out += ["", "## Left for review", "",
            f"{len(left_pages)} of {len(main)} pages ({sum(1 for t in tmain if t['status'] == 'needs_review')} tables) need a person."]

    judged = [db.get(t["id"], "judge") for t in tabs]
    judged = [j for j in judged if j]
    if judged:
        ok = [j for j in judged if j["ok"]]
        agree = sum(1 for j in ok if not j["data"]["flags"])
        out += ["", "## Second check", "",
                f"{len(judged)} tables judged, {agree} agree with the label, {len(ok) - agree} sent back to review, "
                f"{len(judged) - len(ok)} failed."]

    cost = Counter()
    for r in db.c.execute("SELECT source, SUM(usd) FROM results GROUP BY source"):
        if r[1]:
            cost[r[0]] = r[1]
    tot = sum(cost.values())
    out += ["", "## Cost (OpenRouter)", ""] + table(["Source", "USD"], [(k, f"{v:.2f}") for k, v in cost.most_common()])
    out += ["", f"Total ${tot:.2f}: ${tot / max(1, len(tabs)):.3f} per table, ${tot / max(1, len(pages)):.3f} per page "
            f"({len(tabs)} tables on {len(pages)} pages, reserve included)."]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    a = ap.parse_args()
    text = build(a.batch)
    (batch_dir(a.batch) / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
