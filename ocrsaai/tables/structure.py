"""Structure vote: decides each table's direction and grid from the sources that exist, cheapest first.

  python -m ocrsaai.tables.structure batch2 [--only <table id> ...] [--set qwen.enabled=false]

Sources: pdfgrid (exact, born-digital only; turned with the crop when the table is sideways), gemini (HTML
with text), tsr (SLANeXt, left to right, mirrored here for right-to-left tables), qwen (Qwen3.5-9B HTML, only
asked when the others do not settle it). Two grids agree when grid.structure_agree >= structure.agree.

Fast path: pdfgrid and gemini agree -> done. Otherwise the largest group of agreeing sources wins if it has
3 members on born-digital pages or 2 on scans. Not settled and Qwen not asked yet -> status "needs_qwen"
(qwen.py reads those tables, then this step runs again). Still not settled: a 2-source agreement on a
born-digital page is used with a flag; otherwise Gemini's grid is shown flagged.
Cell boxes come from a grid that agrees with the chosen one when possible; grid.box_agrees records whether
they do, and decide.py lets Nuqta/AIN only confirm Gemini when they do not.
Direction: right to left unless the pick step saw a mostly Latin table; Gemini's own dir is a second opinion
and a disagreement is flagged (one key in review).
Per-table hints (R3 pages, whose row has table_dirs {"<k>": "rtl" | "ltr" | "unsure"}): rtl or ltr is the
direction, and a different Gemini dir gets the same flag; unsure takes Gemini's dir as the proposal with the flag
"direction: no layout signal, Gemini proposes <dir>; confirm on the image" (rtl when Gemini has no answer).
Every source grid is brought to the chosen direction before grids are compared: Gemini and Qwen by their own
dir, the table model (left to right) when the choice is rtl, and the PDF grid by the direction it was built with
(grid.dir); when that differs, the stored pdfgrid result is replaced by its mirror, so the PDF digits that
cells.py and decide.py look up by slot stay in the chosen order. The grid's dir is then "rtl" or "ltr" (old
pages keep "rtl" or null), and it keeps Gemini's cell lines and caption when Gemini's text is used.
A table Gemini read with the shortened-tatweel retry (gemini.py, result field retry: "char_loop") whose text has ـ
gets the flag TATWEEL_FLAG, so the reviewer checks the stretched words; results without that field get nothing.
A banded Gemini answer of prompt r3d whose bands wrote different directions (result fields band_dirs, want_dir)
gets the flag of band_dir_flags naming the bands; answers without those fields get nothing.
--only runs the step on those tables alone (after a re-read of some tables), leaving the others as they are.
structure.approx_boxes (default false; batch 1 and 2 ran without it): after the vote, every cell of the chosen
grid without an exact box gets an approximate one from the PDF words, number tokens and rules and the table model
(cellboxes.py; cell fields box, box_how, box_words). When the boxes came from a grid that does not agree
(box_agrees False) they are dropped first, since they were matched by slot and may cover another cell. It runs in
main() after decide(), because it needs the PDF page and the crop size; decide() stays a pure function of the
source grids. The counts are kept as "boxes" in the result.
Writes source "structure": {dir, grid (with text from Gemini where it fits, cell boxes in crop pixels),
agree, sources, flags}; table status -> "structured" or "needs_qwen".
"""
from __future__ import annotations

import argparse
import json

from . import cellboxes, grid
from .common import add_cfg_args, batch_dir, load_cfg
from .db import DB
from .pdfgrid import table_hint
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


def rotate_box(b, rotation: int, w0: float, h0: float) -> list[float]:
    """A box in the crop as cut from the page, moved into the crop after tsr.py turned it upright
    (the same cv2.rotate: 90 = counter-clockwise, 270 = clockwise)."""
    pts = [(b[0], b[1]), (b[2], b[3])]
    if rotation == 90:
        pts = [(y, w0 - x) for x, y in pts]
    elif rotation == 270:
        pts = [(h0 - y, x) for x, y in pts]
    elif rotation == 180:
        pts = [(w0 - x, h0 - y) for x, y in pts]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def to_crop_boxes(g: dict, table_box, scale: float, rotation: int = 0, rtl: bool = True) -> dict:
    """pdfgrid boxes are page pixels; move them into the model crop's pixels. When the crop was turned
    upright the grid is rebuilt from the turned boxes, because rows and columns change place (90/270) or
    order (180) with the page. Batch 1: 10 tables turned 180 degrees had 480 of the 1,234 yellow cells,
    all from boxes left in page orientation."""
    from .pdfgrid import grid_from_cells
    out = json.loads(json.dumps(g))
    w0, h0 = (table_box[2] - table_box[0]) * scale, (table_box[3] - table_box[1]) * scale
    for c in out["cells"]:
        b = c.get("box")
        if b:
            b = [(b[0] - table_box[0]) * scale, (b[1] - table_box[1]) * scale,
                 (b[2] - table_box[0]) * scale, (b[3] - table_box[1]) * scale]
            c["box"] = rotate_box(b, rotation, w0, h0) if rotation else b
    if rotation and out["cells"]:
        cells = [c for c in out["cells"] if c.get("box")]
        ng = grid_from_cells([tuple(c["box"]) for c in cells], rtl, tol=8.0 * scale)  # 3 pt at 200 dpi
        # grid_from_cells keeps the input order except for degenerate boxes; match back by box
        by_box = {tuple(round(v, 3) for v in c["box"]): c for c in cells}
        for c in ng["cells"]:
            src = by_box.get(tuple(round(v, 3) for v in c["box"]))
            if src:
                c["digits"] = src.get("digits")
        ng["strategy"] = g.get("strategy")
        ng["turned"] = rotation
        out = ng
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
            if g.get("lines"):
                c["lines"] = g["lines"]
            else:
                c.pop("lines", None)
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


QWEN = True        # qwen.enabled: ask Qwen when the others do not settle the grid (batch 1 ran without it)
QWEN_SCANS = True  # qwen.scans: also on scans, where only Gemini and the table model exist
APPROX = False     # structure.approx_boxes: approximate boxes for cells no agreeing grid gives a box (cellboxes.py)
TATWEEL_FLAG = "tatweel: read with the shortened-tatweel retry; check stretched words"


def retry_flags(r: dict | None) -> list[str]:
    """The flag of a Gemini answer made by the character-loop retry that has tatweel in its text."""
    d = r["data"] if r and r["ok"] and r["data"] else {}
    return [TATWEEL_FLAG] if d.get("retry") == "char_loop" and "ـ" in d.get("html", "") else []


def band_dir_flags(r: dict | None) -> list[str]:
    """The flag of a banded Gemini answer (prompt r3d) whose bands wrote different directions."""
    d = r["data"] if r and r["ok"] and r["data"] else {}
    odd = [k for k, x in enumerate(d.get("band_dirs") or [], 1) if x != d.get("want_dir")]
    return [f"direction: Gemini's bands disagree (table {d['want_dir']}, band {', '.join(map(str, odd))} wrote "
            f"the other way); check the column order of every row"] if odd else []


def own_hint(rec: dict, t) -> str | None:
    """The table's entry in the page row's table_dirs, or None on pages without per-table hints."""
    dirs = rec.get("table_dirs")
    return dirs.get(str(t["k"])) if dirs and t is not None else None


def directed(t, rec: dict, src: dict) -> tuple[str, str | None, dict, list[str]]:
    """The first part of decide: the chosen direction, the table's own hint, every source grid brought to that
    direction (name -> grid, empty grids left out) and the direction flags. pagecheck.py and r3_confirm.py use it to
    see Gemini's grid exactly as the vote saw it."""
    flags = []
    own = own_hint(rec, t)
    want = "ltr" if rec.get("direction_hint") == "ltr" else "rtl"
    gem = src.get("gemini")
    gdir = ("rtl" if gem.get("dir") == "rtl" else "ltr") if gem else None
    if own in ("rtl", "ltr"):
        want = own
    elif own is not None:
        want = gdir or "rtl"
        flags.append(f"direction: no layout signal, Gemini proposes {gdir}; confirm on the image" if gdir else
                     "direction: no layout signal and no Gemini answer, rtl proposed; confirm on the image")
    gdir_out = want if own is not None or want == "rtl" else None
    if gem:
        if gdir != want:
            flags.append(f"direction: Gemini says {gdir}, page check says {want}")
            gem = grid.mirror(gem)
        gem["dir"] = gdir_out
    pdf = src.get("pdfgrid")
    if pdf and ("rtl" if pdf.get("dir") == "rtl" else "ltr") != want:
        pdf = grid.mirror(pdf)
        pdf["dir"] = want
    if gem and pdf:
        # a uniform grid looks the same mirrored, so check the direction with the digits under each cell
        same, mir = digit_matches(gem, pdf), digit_matches(grid.mirror(gem), pdf)
        if mir > same + 2 and mir >= 0.6 * max(1, sum(1 for c in pdf["cells"] if c.get("digits"))):
            gem = grid.mirror(gem)
            gem["dir"] = gdir_out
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
    return want, own, have, flags


def decide(t, rec: dict, src: dict, qwen_tried: bool = False) -> dict:
    want, own, have, flags = directed(t, rec, src)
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
        elif QWEN and not qwen_tried and (not scan or QWEN_SCANS):
            return {"status": "needs_qwen", "agree": agree, "flags": flags}
        elif len(best) == 2 and not scan:
            chosen, support = best[0], best
            flags.append(f"structure: only {' and '.join(best)} agree; please check rows and columns")
    def with_boxes(base_name: str, group: list) -> tuple[dict, str | None, bool]:
        """The grid with cell boxes. Boxes come from a grid that agrees with it when one has boxes
        (box_agrees = True); otherwise from any grid with boxes, matched by slot, which may point at the
        wrong cell (box_agrees = False: local readers may then only confirm Gemini)."""
        g = json.loads(json.dumps(have[base_name]))
        if base_name == "gemini":
            for c in g["cells"]:
                c["gemini"] = c["text"]  # Gemini's own reading of the slot (also when it is empty)
        if any(c.get("box") for c in g["cells"]):
            return g, base_name, True
        donors = [n for n in ("pdfgrid", "tsr") if n in have and n != base_name]
        good = [n for n in donors if n in group or ok(n, base_name)]
        if good:
            return boxes_onto(g, have[good[0]]), good[0], True
        if donors:
            return boxes_onto(g, have[donors[0]]), donors[0], False
        return g, None, False

    if chosen:
        if chosen != "gemini":
            g, box_src, box_ok = with_boxes(chosen, support)
            g = merge_text(g, have.get("gemini") if "gemini" in support else None)
        else:
            g, box_src, box_ok = with_boxes("gemini", support)
        if chosen == "pdfgrid" and "gemini" not in support:
            flags.append("structure: Gemini's grid differs, so cell text needs reading")
    else:
        pick = "gemini" if "gemini" in have else (names[0] if names else None)
        if not pick:
            return {"status": "failed", "error": "no structure source", "agree": agree, "flags": flags}
        g, box_src, box_ok = with_boxes(pick, [pick])
        flags.append(f"structure: sources disagree ({', '.join(names)}), showing {pick}")
        support = [pick]
    if "gemini" in support and have["gemini"].get("caption"):
        g["caption"] = have["gemini"]["caption"]
    g["dir"] = want if own is not None else ("rtl" if want == "rtl" else None)
    g["box_source"], g["box_agrees"] = box_src, box_ok
    g = grid.from_cells(g)
    if g["problems"]:
        flags.append("structure: " + "; ".join(g["problems"][:3]))
    return {"status": "structured", "dir": want, "grid": g, "agree": agree, "support": support,
            "scan": scan, "flags": flags}


def sources(db: DB, t, rec: dict) -> dict:
    """The stored grids of the structure sources of a table, the PDF grid moved into crop pixels."""
    own = own_hint(rec, t)
    box, scale = json.loads(t["box"]), t["scale"]
    src = {}
    for name in ("pdfgrid", "gemini", "tsr", "qwen"):
        r = db.get(t["id"], name)
        if r and r["ok"] and r["data"]:
            g = r["data"]["grid"] if "grid" in r["data"] else r["data"]
            rtl = g.get("dir") == "rtl" if own is not None else table_hint(rec, t["k"]) != "ltr"
            src[name] = to_crop_boxes(g, box, scale, t["rotation"] or 0, rtl) if name == "pdfgrid" else g
    return src


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--no-qwen", action="store_true", help="same as --set qwen.enabled=false")
    ap.add_argument("--status", default="", help="only tables in this status")
    ap.add_argument("--only", nargs="*", default=[], help="only these table ids")
    add_cfg_args(ap)
    a = ap.parse_args()
    cfg = load_cfg(a.batch, a.sets)
    global QWEN, QWEN_SCANS, AGREE, APPROX
    QWEN = cfg["qwen"]["enabled"] and not a.no_qwen
    QWEN_SCANS = cfg["qwen"]["scans"]
    AGREE = cfg["structure"]["agree"]
    APPROX = bool(cfg["structure"].get("approx_boxes", False))
    db = DB(batch_dir(a.batch) / "tables.db")
    stats: dict = {}
    for t in db.tables():
        if t["status"] in ("reviewed", "exported", "skipped", "not_table"):
            continue
        if a.status and t["status"] != a.status:
            continue
        if a.only and t["id"] not in a.only:
            continue
        rec = json.loads(db.page(t["page"])["rec"])
        box, scale = json.loads(t["box"]), t["scale"]
        own = own_hint(rec, t)
        src = sources(db, t, rec)
        d = decide(t, rec, src, qwen_tried=db.get(t["id"], "qwen") is not None)
        gr = db.get(t["id"], "gemini")
        d["flags"] = d.get("flags", []) + retry_flags(gr) + band_dir_flags(gr)
        if APPROX and d["status"] == "structured":
            size = json.loads(db.page(t["page"])["size"])
            w, h = (box[2] - box[0]) * scale, (box[3] - box[1]) * scale
            if (t["rotation"] or 0) in (90, 270):
                w, h = h, w
            d["boxes"] = cellboxes.fill(d["grid"], (w, h), cellboxes.table_evidence(db, t, rec, size),
                                        src.get("tsr"), box, scale)
        pr = db.get(t["id"], "pdfgrid")
        if own is not None and d.get("dir") and pr and pr["ok"] and pr["data"] and \
                ("rtl" if pr["data"].get("dir") == "rtl" else "ltr") != d["dir"]:
            db.put(t["id"], "pdfgrid", True, {**grid.mirror(pr["data"]), "dir": d["dir"]}, seconds=pr["seconds"])
        db.put(t["id"], "structure", d["status"] == "structured", d, error=d.get("error", ""))
        db.set_table(t["id"], status=d["status"], flags=d.get("flags", []))
        key = d["status"] + ("/" + "+".join(d.get("support", [])) if d.get("support") else "")
        stats[key] = stats.get(key, 0) + 1
    for k, v in sorted(stats.items(), key=lambda kv: -kv[1]):
        print(f"{v:4d}  {k}")


if __name__ == "__main__":
    main()
