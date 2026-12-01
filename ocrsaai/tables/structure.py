"""Structure vote: decides each table's direction and grid from the sources that exist, cheapest first.

  uv run python -m ocrsaai.tables.structure batch1

Sources: pdfgrid (exact, born-digital only), gemini (HTML with text), tsr (SLANeXt, left to right, mirrored here
for right-to-left tables), qwen (only asked when the others do not settle it). Two grids agree when
grid.structure_agree >= AGREE.

Fast path: pdfgrid and gemini agree -> done. Otherwise tsr breaks the tie; on born-digital pages a tie broken
by tsr also needs qwen (3 of 4), on scans 2 of 3 is enough. No agreement -> needs review with the best grid.
Direction: right to left unless the pick step saw a mostly Latin table; Gemini's own dir is a second opinion
and a disagreement is flagged (one key in review).
Writes source "structure": {dir, grid (with text from Gemini where it fits, cell boxes in crop pixels),
agree, sources, flags}; table status -> "structured" or "needs_qwen".
"""
from __future__ import annotations

import argparse
import json

from . import grid
from .common import batch_dir
from .db import DB
from .pdftext import digits_key


def digit_matches(gem: dict, pdf: dict) -> int:
    """How many cells' digits in Gemini's grid equal the PDF digits in the same slot."""
    by = {(c["r"], c["c"]): "".join(c.get("digits") or []) for c in pdf["cells"]}
    n = 0
    for c in gem["cells"]:
        d = by.get((c["r"], c["c"]))
        k = digits_key(c.get("text", ""))
        if d and k and k in (d, d[::-1]):
            n += 1
    return n

AGREE = 0.95


def to_crop_boxes(g: dict, table_box, scale: float) -> dict:
    """pdfgrid boxes are page pixels; move them into the model crop's pixels."""
    out = json.loads(json.dumps(g))
    for c in out["cells"]:
        b = c.get("box")
        if b:
            c["box"] = [(b[0] - table_box[0]) * scale, (b[1] - table_box[1]) * scale,
                        (b[2] - table_box[0]) * scale, (b[3] - table_box[1]) * scale]
    return out


def merge_text(base: dict, gem: dict | None) -> dict:
    """Keep base's slots and boxes, take text and header flags from Gemini where the same slot exists."""
    out = json.loads(json.dumps(base))
    if not gem:
        return out
    by = {(c["r"], c["c"], c["rs"], c["cs"]): c for c in gem["cells"]}
    for c in out["cells"]:
        g = by.get((c["r"], c["c"], c["rs"], c["cs"]))
        if g:
            c["text"], c["th"] = g["text"], g["th"]
            c["gemini"] = g["text"]
    return out


def boxes_onto(target: dict, donor: dict | None) -> dict:
    if not donor:
        return target
    by = {(c["r"], c["c"], c["rs"], c["cs"]): c.get("box") for c in donor["cells"]}
    for c in target["cells"]:
        b = by.get((c["r"], c["c"], c["rs"], c["cs"]))
        if b and not c.get("box"):
            c["box"] = b
    return target


QWEN = True  # batch 1 runs without the Qwen step (--no-qwen): a 2-source agreement goes to review flagged


def decide(t, rec: dict, src: dict) -> dict:
    flags = []
    want = "ltr" if rec.get("direction_hint") == "ltr" else "rtl"
    gem = src.get("gemini")
    if gem:
        gdir = "rtl" if gem.get("dir") == "rtl" else "ltr"
        if gdir != want:
            flags.append(f"direction: Gemini says {gdir}, page check says {want}")
            gem = grid.mirror(gem)
        gem["dir"] = want if want == "rtl" else None
    pdf = src.get("pdfgrid")
    if gem and pdf:
        # a uniform grid looks the same mirrored, so check the direction with the digits under each cell
        same, mir = digit_matches(gem, pdf), digit_matches(grid.mirror(gem), pdf)
        if mir > same + 2 and mir >= 0.6 * max(1, sum(1 for c in pdf["cells"] if c.get("digits"))):
            gem = grid.mirror(gem)
            gem["dir"] = want if want == "rtl" else None
            flags.append("direction: Gemini wrote the columns in the opposite order; turned round using the PDF digits")
    tsr = src.get("tsr")
    if tsr and want == "rtl":
        tsr = grid.mirror(tsr)
    qwen = src.get("qwen")
    if qwen:
        qdir = "rtl" if qwen.get("dir") == "rtl" else "ltr"
        if qdir != want:
            qwen = grid.mirror(qwen)
    have = {k: v for k, v in (("pdfgrid", pdf), ("gemini", gem), ("tsr", tsr), ("qwen", qwen)) if v and v["cells"]}
    names = list(have)
    agree = {f"{a}~{b}": round(grid.structure_agree(have[a], have[b]), 3) for i, a in enumerate(names) for b in names[i + 1:]}

    def ok(a, b):
        return agree.get(f"{a}~{b}", agree.get(f"{b}~{a}", 0)) >= AGREE

    scan = bool(rec.get("scan")) or "pdfgrid" not in have
    chosen, support = None, []
    if "pdfgrid" in have and "gemini" in have and ok("pdfgrid", "gemini"):
        chosen, support = "pdfgrid", ["pdfgrid", "gemini"]
    else:
        # any pair that agrees, counted with all who agree with it
        best = []
        for a in names:
            group = [a] + [b for b in names if b != a and ok(a, b)]
            if len(group) > len(best):
                best = group
        need = 2 if scan else 3
        if len(best) >= need:
            chosen, support = best[0], best
        elif len(best) == 2 and not scan and "qwen" not in have:
            if QWEN:
                return {"status": "needs_qwen", "agree": agree, "flags": flags}
            chosen, support = best[0], best
            flags.append(f"structure: only {' and '.join(best)} agree; please check rows and columns")
    if chosen:
        base = have[chosen]
        if chosen != "gemini":
            g = merge_text(base, have.get("gemini") if "gemini" in support else None)
        else:
            g = boxes_onto(json.loads(json.dumps(base)), have.get("pdfgrid") or have.get("tsr"))
        if chosen == "pdfgrid" and "gemini" not in support:
            flags.append("structure: Gemini's grid differs, so cell text needs reading")
    else:
        pick = "gemini" if "gemini" in have else (names[0] if names else None)
        if not pick:
            return {"status": "failed", "error": "no structure source", "agree": agree, "flags": flags}
        g = boxes_onto(json.loads(json.dumps(have[pick])), have.get("pdfgrid") or have.get("tsr"))
        flags.append(f"structure: sources disagree ({', '.join(names)}), showing {pick}")
        support = [pick]
    g["dir"] = "rtl" if want == "rtl" else None
    g = grid.from_cells(g)
    if g["problems"]:
        flags.append("structure: " + "; ".join(g["problems"][:3]))
    return {"status": "structured", "dir": want, "grid": g, "agree": agree, "support": support,
            "scan": scan, "flags": flags}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--no-qwen", action="store_true")
    ap.add_argument("--status", default="", help="only tables in this status")
    a = ap.parse_args()
    global QWEN
    QWEN = not a.no_qwen
    db = DB(batch_dir(a.batch) / "tables.db")
    stats: dict = {}
    for t in db.tables():
        if t["status"] in ("reviewed", "exported", "skipped"):
            continue
        if a.status and t["status"] != a.status:
            continue
        rec = json.loads(db.page(t["page"])["rec"])
        box, scale = json.loads(t["box"]), t["scale"]
        src = {}
        for name in ("pdfgrid", "gemini", "tsr", "qwen"):
            r = db.get(t["id"], name)
            if r and r["ok"] and r["data"]:
                g = r["data"]["grid"] if "grid" in r["data"] else r["data"]
                src[name] = to_crop_boxes(g, box, scale) if name == "pdfgrid" else g
        d = decide(t, rec, src)
        db.put(t["id"], "structure", d["status"] == "structured", d, error=d.get("error", ""))
        db.set_table(t["id"], status=d["status"], flags=d.get("flags", []))
        key = d["status"] + ("/" + "+".join(d.get("support", [])) if d.get("support") else "")
        stats[key] = stats.get(key, 0) + 1
    for k, v in sorted(stats.items(), key=lambda kv: -kv[1]):
        print(f"{v:4d}  {k}")


if __name__ == "__main__":
    main()
