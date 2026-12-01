"""Picks the pages of a batch: the kinds of table page and their counts come from tables.yaml (pick.kinds),
at most pick.max_per_pdf pages from one PDF, plus a reserve that replaces pages that cannot be labelled.

  python -m ocrsaai.tables.pick batch2 --candidates      # step 1: candidate pool, Ovis reads it next
  python -m ocrsaai.tables.pick batch2 --scores <ovis_score.jsonl>   # step 2: the hardest pages of each kind

Pages of earlier batches (pick.exclude, picked and reserve) are never used. Before a page becomes a candidate
the filters run (filters.py): pages whose fonts did not render are left out, and table boxes the layout model
also marks as a chart are dropped (kept in the row as dropped_boxes, so nothing disappears silently). Ovis
output already on disk for a candidate (pick.reuse_ovis_from) is copied, so Ovis only reads new pages.
Kinds are filled rarest first, so a page that fits two kinds counts for the rarer one. A kind with too few
candidates gives its places to the other kinds of the same source. Writes DATA_ROOT/tables/<batch>/
candidates.jsonl, filtered.jsonl (pages left out and why), pages.jsonl and pick_report.md.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from . import filters
from .common import SOURCES, add_cfg_args, batch_dir, load_cfg, load_pages, read_jsonl, write_jsonl

AR = re.compile(r"[؀-ۿ]")
LAT = re.compile(r"[A-Za-z]")
UNITS = ["(بالريال", "بالريال)", "(ريال", "ريال)", "(%)", "(بالألف", "بالألف)", "(بالمليون", "بالمليون)",
         "(مليون", "مليون)", "(ألف", "ألف)"]


def table_share(p) -> float:
    t = p.tables
    return sum((b[2] - b[0]) * (b[3] - b[1]) for b in t) / (p.lw * p.lh)


def direction_signal(p) -> str | None:
    """'ltr' when the table text is mostly Latin letters, 'bi' when both scripts are large, else None.
    Read from the PDF text layer inside the table boxes."""
    import pdfplumber
    try:
        with pdfplumber.open(p.pdf, pages=[p.page]) as pdf:
            pg = pdf.pages[0]
            sx, sy = float(pg.width) / p.lw, float(pg.height) / p.lh
            ar = lat = 0
            for b in p.tables:
                crop = pg.crop((b[0] * sx, b[1] * sy, min(pg.width, b[2] * sx), min(pg.height, b[3] * sy)))
                txt = crop.extract_text() or ""
                ar += len(AR.findall(txt))
                lat += len(LAT.findall(txt))
    except Exception:
        return None
    if lat >= 40 and lat > 2 * ar:
        return "ltr"
    if lat >= 60 and ar >= 60:
        return "bi"
    return None


def fits(kind: str, p) -> bool:
    t = p.tables
    if not t:
        return False
    pt = p.rec.get("page_type", "")
    scan = bool(p.rec.get("scan")) or p.text_chars == 0
    if kind in ("g_scan", "u_scan"):
        return scan
    if kind == "g_sideways":
        return p.rotation in (90, 180, 270) or p.lw > p.lh
    if kind == "g_ltr":
        return not scan and p.rotation == 0 and pt.startswith("table")
    if kind == "g_chart_table":
        return pt.startswith("chart_table") and not scan
    if kind in ("g_table_text", "u_text"):
        return pt == "table_part"
    if kind == "g_full":
        return pt == "table_full"
    if kind == "u_units":
        return not scan and any(u in (p.rec.get("text_layer") or "") for u in UNITS)
    if kind == "u_busiest":
        return len(p.boxes) >= 71
    if kind == "u_many":
        return len(t) >= 3
    if kind == "u_dense":
        return table_share(p) >= 0.7
    return False


def ordered(kind: str, src: str, rng: random.Random, used: set) -> list:
    """Candidates of a kind, PDFs taking turns, so one long bulletin does not fill the kind."""
    cand = [p for p in load_pages(src).values() if p.id not in used and fits(kind, p)]
    rng.shuffle(cand)
    by_pdf = defaultdict(list)
    for p in cand:
        by_pdf[p.pdf].append(p)
    order = []
    while any(by_pdf.values()):
        for k in list(by_pdf):
            if by_pdf[k]:
                order.append(by_pdf[k].pop(0))
    return order


def row_for(p, kind: str, why: str, direction: str | None, tables: list, dropped: list) -> dict:
    return {"id": p.id, "source": p.source, "pdf": p.pdf, "page": p.page, "kind": kind, "reason": why,
            "n_tables": len(tables), "rotation": p.rotation, "scan": bool(p.rec.get("scan")) or p.text_chars == 0,
            "direction_hint": direction, "layout_wh": [p.lw, p.lh],
            "tables_layout": [[round(v, 1) for v in b] for b in tables], "dropped_boxes": dropped,
            "src": {k: p.rec.get(k) for k in ("usage", "official", "notice", "notice_ar", "page_url", "source_url",
                                                "title", "issue", "date", "source_name") if p.rec.get(k) is not None}}


def earlier_pages(batches: list[str]) -> set:
    return {r["id"] for b in batches for r in read_jsonl(batch_dir(b) / "pages.jsonl")}


def reuse_ovis(out_dir: Path, rows: list[dict], pools: list[str]) -> int:
    """Copy Ovis output an earlier candidate pool already has, so Ovis skips those pages."""
    have = {}
    for b in pools:
        cd = batch_dir(b) / "cands"
        for r in read_jsonl(cd / "ovis.jsonl"):
            if (cd / "ovis" / f"{r['id']}.md").exists():
                have[r["id"]] = (r, cd / "ovis" / f"{r['id']}.md")
    cd = out_dir / "cands"
    (cd / "ovis").mkdir(parents=True, exist_ok=True)
    known = {r["id"] for r in read_jsonl(cd / "ovis.jsonl")}
    n = 0
    with open(cd / "ovis.jsonl", "a", encoding="utf-8") as f:
        for r in rows:
            if r["id"] in have and r["id"] not in known:
                rec, md = have[r["id"]]
                shutil.copyfile(md, cd / "ovis" / md.name)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
    return n


def build_candidates(batch: str, cfg: dict) -> None:
    pc, fc = cfg["pick"], cfg["filters"]
    out_dir = batch_dir(batch)
    rng = random.Random(pc["seed"])
    used = earlier_pages(pc["exclude"])
    reused_ids = set()
    for b in pc.get("reuse_ovis_from") or []:
        reused_ids |= {r["id"] for r in read_jsonl(batch_dir(b) / "cands" / "ovis.jsonl")}
    rows, seen, left_out = [], set(used), []
    checked: dict[str, str | None] = {}
    for kind, src, n, why in sorted(pc["kinds"], key=lambda k: k[2]):
        order = ordered(kind, src, rng, seen)
        # pages Ovis already read come first: they cost nothing
        order.sort(key=lambda p: p.id not in reused_ids)
        take, per_pdf = [], Counter()
        for p in order:
            if len(take) >= pc["candidates_per_kind"]:
                break
            if p.id in seen or per_pdf[p.pdf] >= 3:
                continue
            if p.id not in checked:
                checked[p.id] = filters.render_problem(p, fc["render"])
                if checked[p.id]:
                    left_out.append({"id": p.id, "kind": kind, "why": checked[p.id]})
            if checked[p.id]:
                continue
            tables, dropped = filters.chart_boxes(p, fc["chart"])
            if not tables:
                left_out.append({"id": p.id, "kind": kind, "why": "every table box is a chart", "dropped": dropped})
                continue
            direction = None
            if kind == "g_ltr":
                direction = direction_signal(p)
                if not direction:
                    continue
            take.append(row_for(p, kind, why, direction, tables, dropped))
            seen.add(p.id)
            per_pdf[p.pdf] += 1
        rows += take
        print(f"{kind}: {len(take)} candidates ({sum(r['id'] in reused_ids for r in take)} already read by Ovis)")
    write_jsonl(out_dir / "candidates.jsonl", rows)
    write_jsonl(out_dir / "filtered.jsonl", left_out)
    img = out_dir / "cands" / "images"
    img.mkdir(parents=True, exist_ok=True)
    for r in rows:
        dst = img / f"{r['id']}.png"
        if not dst.exists():
            dst.symlink_to(SOURCES[r["source"]] / "images" / f"{r['id']}.png")
    n = reuse_ovis(out_dir, rows, pc.get("reuse_ovis_from") or [])
    print(f"{len(rows)} candidates, {n} Ovis readings reused, {len(left_out)} pages left out by the filters "
          f"(filtered.jsonl), images linked in {img}")


def pick(batch: str, cfg: dict, scores_path: Path) -> None:
    pc = cfg["pick"]
    out_dir = batch_dir(batch)
    used = earlier_pages(pc["exclude"])
    score = {r["id"]: r["score"] for r in read_jsonl(scores_path)}
    cands = [r for r in read_jsonl(out_dir / "candidates.jsonl") if r["id"] not in used and r["id"] in score]
    kinds = sorted(pc["kinds"], key=lambda k: k[2])
    pool = {k[0]: sorted([r for r in cands if r["kind"] == k[0]], key=lambda r: -score[r["id"]]) for k in kinds}
    # places of a kind with too few candidates go to the other kinds of the same source, most candidates first
    target = {k[0]: k[2] for k in kinds}
    for kind, src, n, _ in kinds:
        short = n - len(pool[kind])
        while short > 0:
            others = sorted([k for k in kinds if k[1] == src and k[0] != kind and len(pool[k[0]]) > target[k[0]]],
                            key=lambda k: target[k[0]] - len(pool[k[0]]))
            if not others:
                break
            target[others[0][0]] += 1
            target[kind] -= 1
            short -= 1
    per_pdf: Counter = Counter()
    picked, reserve = [], []
    for kind, src, n, why in kinds:
        n = target[kind]
        take = []
        for r in pool[kind]:
            if len(take) >= n + max(1, round(pc["reserve"] * n / 100)):
                break
            if r["id"] in used or per_pdf[r["pdf"]] >= pc["max_per_pdf"]:
                continue
            take.append(r)
            used.add(r["id"])
            per_pdf[r["pdf"]] += 1
        for i, r in enumerate(take):
            r["ovis_score"] = score.get(r["id"])
            (picked if i < n else reserve).append(r)
    reserve = reserve[: pc["reserve"]]
    for r in reserve:
        r["reserve"] = True
    write_jsonl(out_dir / "pages.jsonl", picked + reserve)
    c = Counter(r["kind"] for r in picked)
    lines = [f"# Batch {batch}: page pick (seed {pc['seed']}, by Ovis failure score)", "",
             "| Kind | Source | Picked | Planned | Candidates | Why |", "|---|---|---|---|---|---|"]
    for kind, src, n, why in pc["kinds"]:
        lines.append(f"| {kind} | {src} | {c[kind]} | {n} | {len(pool.get(kind, []))} | {why} |")
    left = read_jsonl(out_dir / "filtered.jsonl")
    dropped = sum(len(r.get("dropped_boxes") or []) for r in picked + reserve)
    lines += ["", f"Picked {len(picked)}, reserve {len(reserve)}, tables in picked pages "
              f"{sum(r['n_tables'] for r in picked)}, PDFs {len({r['pdf'] for r in picked})}. "
              f"Pages of {', '.join(pc['exclude']) or 'no earlier batch'} excluded.",
              f"Filters: {len(left)} candidate pages left out (font not rendered or only charts), "
              f"{dropped} chart boxes dropped from picked pages. Details in filtered.jsonl and dropped_boxes."]
    (out_dir / "pick_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--candidates", action="store_true", help="write the candidate pool and stop")
    ap.add_argument("--scores", default="", help="ovis_score.jsonl (default: cands/ovis_score.jsonl)")
    add_cfg_args(ap)
    a = ap.parse_args()
    cfg = load_cfg(a.batch, a.sets)
    if a.candidates:
        build_candidates(a.batch, cfg)
    else:
        pick(a.batch, cfg, Path(a.scores) if a.scores else batch_dir(a.batch) / "cands" / "ovis_score.jsonl")


if __name__ == "__main__":
    main()
