"""Failure score of base OvisOCR3 on candidate pages, with no labels: Ovis's own output (from
experiments/ovis_read.py) is compared with the PDF text layer and the layout model's table boxes.
Ovis output is used to choose pages only, never as a label.

  uv run --with pdfplumber python -m ocrsaai.tables.ovis_score batch1

Reads DATA_ROOT/tables/<batch>/candidates.jsonl and cands/ovis.jsonl + cands/ovis/<id>.md.
Writes cands/ovis_score.jsonl: id, score and each signal.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter

from . import grid
from .common import batch_dir, read_jsonl, write_jsonl
from .pdftext import digits_key, number_rows, numbers, words_in_box

TABLE = re.compile(r"<table\b.*?</table>", re.S | re.I)


def ovis_tables(md: str) -> list[dict]:
    return [grid.from_html(t) for t in TABLE.findall(md or "")]


def rows_numbers(g: dict) -> list[list[str]]:
    rows: dict[int, list[tuple[int, str]]] = {}
    for c in g["cells"]:
        for k in numbers(c["text"]):
            rows.setdefault(c["r"], []).append((c["c"], k))
    return [[k for _, k in sorted(v)] for _, v in sorted(rows.items())]


def bracket_odd(g: dict) -> int:
    n = 0
    for c in g["cells"]:
        t = c["text"]
        if "(" in t or ")" in t:
            if t.count("(") != t.count(")") or t.find(")") < t.find("(") or re.search(r"\)\s*\(", t):
                n += 1
    return n


def score_page(c: dict, ov: dict, md: str) -> dict:
    s = {"loop": 0.0, "table_count": 0.0, "numbers_lost": 0.0, "mirrored": 0.0, "shape": 0.0, "brackets": 0.0,
         "low_conf": 0.0}
    info = {}
    if ov.get("finish") == "length":
        s["loop"] = 3.0
    tabs = ovis_tables(md)
    n_lay = len(c["tables_layout"])
    info["ovis_tables"], info["layout_tables"] = len(tabs), n_lay
    s["table_count"] = 1.5 * min(2, abs(len(tabs) - n_lay))
    s["low_conf"] = min(2.0, -10 * float(ov.get("mean_logprob") or 0)) + min(2.0, 10 * float(ov.get("low_conf_frac") or 0))
    s["brackets"] = min(2.0, sum(bracket_odd(t) for t in tabs))
    if not c["scan"]:
        pdf_nums, pdf_rows, positional = Counter(), [], True
        for b in c["tables_layout"]:
            ws, ok = words_in_box(c["pdf"], c["page"], b, c["layout_wh"])
            positional = positional and ok
            for w in ws:
                for k in numbers(w["text"]):
                    pdf_nums[k] += 1
            if ok:
                pdf_rows += number_rows(ws)
        ov_nums = Counter(k for t in tabs for row in rows_numbers(t) for k in row)
        if sum(pdf_nums.values()) >= 10:
            hit = sum(min(v, ov_nums[k] + ov_nums[k[::-1]]) for k, v in pdf_nums.items())
            info["pdf_numbers"], info["numbers_found"] = sum(pdf_nums.values()), hit
            s["numbers_lost"] = round(4 * (1 - hit / sum(pdf_nums.values())), 3)
        if positional and pdf_rows:
            want_rtl = c.get("direction_hint") != "ltr"
            right = wrong = 0
            pdf_by_set = [(set(w["key"] for w in r), r) for r in pdf_rows if len(r) >= 3]
            for t in tabs:
                for row in rows_numbers(t):
                    if len(row) < 3:
                        continue
                    best = max(pdf_by_set, key=lambda pr: len(pr[0] & set(row)), default=None)
                    if not best or len(best[0] & set(row)) < 3:
                        continue
                    ltr = [w["key"] for w in best[1] if w["key"] in row]
                    seq = [k for k in row if k in set(ltr)]
                    if seq == (ltr[::-1] if want_rtl else ltr):
                        right += 1
                    elif seq == (ltr if want_rtl else ltr[::-1]):
                        wrong += 1
            info["rows_right"], info["rows_mirrored"] = right, wrong
            if right + wrong:
                s["mirrored"] = round(3 * wrong / (right + wrong), 3)
            ov_rows = sum(len(rows_numbers(t)) for t in tabs)
            info["pdf_number_rows"], info["ovis_number_rows"] = len(pdf_rows), ov_rows
            if len(pdf_rows) >= 4 and abs(ov_rows - len(pdf_rows)) > 0.2 * len(pdf_rows):
                s["shape"] = 1.0
    return {"score": round(sum(s.values()), 3), "signals": s, "info": info}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    a = ap.parse_args()
    bd = batch_dir(a.batch)
    ov = {r["id"]: r for r in read_jsonl(bd / "cands" / "ovis.jsonl")}
    out = []
    for c in read_jsonl(bd / "candidates.jsonl"):
        if c["id"] not in ov:
            continue
        md_p = bd / "cands" / "ovis" / f"{c['id']}.md"
        md = md_p.read_text() if md_p.exists() else ""
        try:
            r = score_page(c, ov[c["id"]], md)
        except Exception as e:  # a broken PDF must not stop the scoring
            r = {"score": 0.0, "signals": {}, "info": {"error": str(e)[:200]}}
        out.append({"id": c["id"], "kind": c["kind"], **r})
    write_jsonl(bd / "cands" / "ovis_score.jsonl", out)
    by = Counter()
    for r in out:
        for k, v in r["signals"].items():
            if v:
                by[k] += 1
    print(f"scored {len(out)} pages; pages with each signal: {dict(by)}")


if __name__ == "__main__":
    main()
