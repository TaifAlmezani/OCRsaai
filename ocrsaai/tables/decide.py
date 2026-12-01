"""Cell vote and checks: turns the structure, Gemini's text and the local readings into one grid per table with
flags that tell the reviewer where to look.

  uv run --with pyyaml python -m ocrsaai.tables.decide batch1

Per cell: settled by Gemini + PDF digits (no GPU), or at least two of Gemini / Nuqta / AIN agree after the
vote rules in config.yaml (tashkeel and punctuation strict). Otherwise the cell is flagged with every reading
as a choice. Checks: digits against the PDF text layer, totals rows, risky characters (brackets, %, dashes,
separators), structure flags from the vote. Source "decided"; table status -> needs_review (batch 1 is fully
reviewed; `clean` tells the review page which tables to show first).
"""
from __future__ import annotations

import argparse
import json
import re

import yaml

from ocrsaai.textnorm import normalize

from . import grid
from .cells import NUMERIC, pdf_digits, settled_without_gpu
from .common import REPO, batch_dir
from .db import DB
from .pdftext import AR_DIGITS, digits_key

RISKY = re.compile(r"[()%\-–—−٫٬]|\.\.")
TOTAL = re.compile(r"إجمالي|الإجمالي|المجموع|الجملة|Total|TOTAL", re.I)


def as_number(t: str) -> float | None:
    s = t.translate(AR_DIGITS).replace("٬", "").replace(",", "").replace("٫", ".").strip()
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()").replace("%", "").strip()
    if not re.fullmatch(r"-?\d+(\.\d+)?", s):
        return None
    v = float(s)
    return -v if neg else v


def totals_flags(g: dict) -> list[dict]:
    """Rows whose label says total: every numeric column must equal the sum of the body rows above it,
    up to the previous total row. Only checked when every value parses."""
    rows: dict[int, dict[int, dict]] = {}
    for c in g["cells"]:
        rows.setdefault(c["r"], {})[c["c"]] = c
    flags, start = [], None
    for r in sorted(rows):
        cells = rows[r]
        if all(c["th"] for c in cells.values()):
            start = r + 1
            continue
        if start is None:
            start = r
        label = " ".join(c["text"] for c in cells.values() if as_number(c["text"]) is None)
        if TOTAL.search(label):
            for col, c in cells.items():
                v = as_number(c["text"])
                if v is None:
                    continue
                parts = [as_number(rows[k][col]["text"]) for k in range(start, r) if k in rows and col in rows[k]]
                if not parts or any(p is None for p in parts):
                    continue
                s = sum(parts)
                if abs(s - v) > max(1.0, 0.005 * abs(v)):
                    flags.append({"r": c["r"], "c": c["c"], "kind": "total",
                                  "note": f"sum of the rows above is {s:g}, the total cell says {c['text']}"})
            start = r + 1
    return flags


def decide_table(db: DB, t, vcfg: dict) -> dict:
    s = db.get(t["id"], "structure")["data"]
    g = json.loads(json.dumps(s["grid"]))
    pdf = pdf_digits(db, t["id"])
    sup = "pdfgrid" in (s.get("support") or [])
    ra = (db.get(t["id"], "cellsA") or {}).get("data") or {}
    rb = (db.get(t["id"], "cellsB") or {}).get("data") or {}
    support = s.get("support") or []
    # when the cell boxes came from a grid that did not agree with Gemini, the local readers may have read the
    # wrong region: their readings may confirm Gemini but never replace it
    confirm_only = support == ["gemini"]
    flags = [{"kind": "structure", "note": f} for f in s.get("flags", [])]
    for c in g["cells"]:
        key = f"{c['r']},{c['c']}"
        gm = c.get("gemini", c.get("text", ""))
        c["readings"] = {"gemini": gm, "nuqta": ra.get(key), "ain": rb.get(key)}
        if settled_without_gpu(c, pdf, sup):
            c["text"], c["how"] = gm, "gemini+pdf"
        else:
            loc = [v for v in (ra.get(key), rb.get(key)) if v is not None]
            # a reading far longer than Gemini's comes from a box that covers more than this cell
            loc = [v for v in loc if not (gm.strip() and len(v.strip()) > 2.5 * len(gm.strip()) + 4)]
            opts = [v for v in [gm] + loc if v is not None]
            if len(opts) == 1:
                c["text"], c["how"] = gm, "gemini only"
                continue
            if confirm_only:
                same = any(normalize(v, vcfg) == normalize(gm, vcfg) for v in loc)
                c["text"], c["how"] = gm, ("vote" if same else "gemini only")
                continue
            norm = [normalize(v, vcfg) for v in opts]
            agreed = next((opts[i] for i in range(len(opts)) if norm.count(norm[i]) >= 2), None)
            if agreed is not None:
                c["text"], c["how"] = agreed if gm is None or normalize(gm, vcfg) != normalize(agreed, vcfg) else gm, "vote"
            else:
                c["text"], c["how"] = gm, "unsure"
                flags.append({"r": c["r"], "c": c["c"], "kind": "cell", "note": "readers disagree"})
        d = pdf.get((c["r"], c["c"])) if sup else None
        if d is not None and (c["text"].strip() or d) and NUMERIC.match(c["text"] or "0"):
            if digits_key(c["text"]) not in (d, d[::-1]):
                flags.append({"r": c["r"], "c": c["c"], "kind": "digits",
                              "note": f"PDF digits under this cell: {d or 'none'}"})
        if RISKY.search(c["text"] or ""):
            c["risky"] = True
    only = sum(1 for c in g["cells"] if c.get("how") == "gemini only")
    if only:
        flags.append({"kind": "structure", "note": f"{only} cells were read by Gemini only (no cell box): compare them with the scan"})
    flags += totals_flags(g)
    strong = [f for f in flags if f["kind"] in ("cell", "digits", "total", "structure")]
    return {"grid": g, "flags": flags, "clean": not strong, "dir": s.get("dir"), "support": s.get("support"),
            "agree": s.get("agree")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    a = ap.parse_args()
    vcfg = yaml.safe_load(open(REPO / "config.yaml"))["vote"]
    db = DB(batch_dir(a.batch) / "tables.db")
    n = clean = 0
    for t in db.tables():
        if t["status"] not in ("structured", "needs_review"):
            continue
        d = decide_table(db, t, vcfg)
        db.put(t["id"], "decided", True, d)
        db.set_table(t["id"], status="needs_review", flags=d["flags"])
        n += 1
        clean += d["clean"]
    print(f"decided {n} tables, {clean} clean (no flags)")


if __name__ == "__main__":
    main()
