"""Picks the pages of a batch for variety: 12 kinds of table page, 50 GASTAT + 50 Umm Al-Qura, at most
2 pages from one PDF (bulletin or gazette issue), plus a reserve that replaces pages that cannot be labelled.

  uv run --with pdfplumber python -m ocrsaai.tables.pick batch1 [--seed 1] [--reserve 20] [--exclude other_batch]

Kinds are filled rarest first, so a page that fits two kinds counts for the rarer one. Each picked page
gets `kind` and `reason` tags. Writes DATA_ROOT/tables/<batch>/pages.jsonl and pick_report.md.
"""
from __future__ import annotations

import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .common import batch_dir, load_pages, read_jsonl, write_jsonl

AR = re.compile(r"[؀-ۿ]")
LAT = re.compile(r"[A-Za-z]")
UNITS = ["(بالريال", "بالريال)", "(ريال", "ريال)", "(%)", "(بالألف", "بالألف)", "(بالمليون", "بالمليون)",
         "(مليون", "مليون)", "(ألف", "ألف)"]

# kind, source, target count, why
KINDS = [
    ("g_scan", "gastat", 3, "Scanned page: no text layer, so no PDF check (only 3 scanned GASTAT pages have tables)"),
    ("g_sideways", "gastat", 8, "Printed sideways: rotation check"),
    ("g_ltr", "gastat", 8, "Left-to-right or bilingual table: the mirrored-column failure"),
    ("g_chart_table", "gastat", 8, "Chart and table on one page: only the table is labelled"),
    ("g_table_text", "gastat", 8, "Table inside running text"),
    ("g_full", "gastat", 15, "Full-page statistical table"),
    ("u_scan", "ummalqura", 8, "Scanned or no text layer"),
    ("u_units", "ummalqura", 6, "Budget or financial table with units in brackets"),
    ("u_busiest", "ummalqura", 6, "Busiest pages: hardest reading order"),
    ("u_many", "ummalqura", 10, "Three or more tables on one page"),
    ("u_dense", "ummalqura", 12, "Dense full-page table (tables cover 70% or more of the page)"),
    ("u_text", "ummalqura", 8, "Table inside legal text"),
]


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


def candidates(kind: str, pages: dict) -> list:
    out = []
    for p in pages.values():
        t = p.tables
        if not t:
            continue
        pt = p.rec.get("page_type", "")
        scan = bool(p.rec.get("scan")) or p.text_chars == 0
        n_blocks = len(p.boxes)
        if kind in ("g_scan", "u_scan"):
            ok = scan
        elif kind == "g_sideways":
            ok = p.rotation in (90, 180, 270) or p.lw > p.lh
        elif kind == "g_ltr":
            ok = not scan and p.rotation == 0 and pt.startswith("table")
        elif kind == "g_chart_table":
            ok = pt.startswith("chart_table") and not scan
        elif kind in ("g_table_text", "u_text"):
            ok = pt == "table_part"
        elif kind == "g_full":
            ok = pt == "table_full"
        elif kind == "u_units":
            ok = not scan and any(u in (p.rec.get("text_layer") or "") for u in UNITS)
        elif kind == "u_busiest":
            ok = n_blocks >= 71
        elif kind == "u_many":
            ok = len(t) >= 3
        elif kind == "u_dense":
            ok = table_share(p) >= 0.7
        else:
            ok = False
        if ok:
            out.append(p)
    return out


def ordered_candidates(kind: str, src: str, n: int, rng: random.Random, used: set) -> tuple[list, dict]:
    pages = load_pages(src)
    cand = [p for p in candidates(kind, pages) if p.id not in used]
    rng.shuffle(cand)
    dirs = {}
    if kind == "g_ltr":  # expensive check, so only until enough are found
        found = []
        for p in cand:
            d = direction_signal(p)
            if d:
                found.append((0 if d == "ltr" else 1, p, d))
            if len([f for f in found if f[0] == 0]) >= 3 * n or len(found) >= 6 * n:
                break
        found.sort(key=lambda f: f[0])
        return [f[1] for f in found], {f[1].id: f[2] for f in found}
    by_pdf = defaultdict(list)
    for p in cand:
        by_pdf[p.pdf].append(p)
    order = []
    while any(by_pdf.values()):
        for k in list(by_pdf):
            if by_pdf[k]:
                order.append(by_pdf[k].pop(0))
    return order, dirs


def row_for(p, kind: str, why: str, dirs: dict) -> dict:
    return {"id": p.id, "source": p.source, "pdf": p.pdf, "page": p.page, "kind": kind, "reason": why,
            "n_tables": len(p.tables), "rotation": p.rotation, "scan": bool(p.rec.get("scan")) or p.text_chars == 0,
            "direction_hint": dirs.get(p.id), "layout_wh": [p.lw, p.lh],
            "tables_layout": [[round(v, 1) for v in b] for b in p.tables],
            "src": {k: p.rec.get(k) for k in ("usage", "official", "notice", "notice_ar", "page_url", "source_url",
                                                "title", "issue", "date", "source_name") if p.rec.get(k) is not None}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--reserve", type=int, default=20)
    ap.add_argument("--exclude", nargs="*", default=[], help="earlier batches whose pages are not reused")
    ap.add_argument("--candidates", type=int, default=0,
                    help="write up to N candidates per kind to candidates.jsonl (for the Ovis failure score) and stop")
    ap.add_argument("--scores", default="", help="ovis_score.jsonl: pick the highest-scoring pages of each kind")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out_dir = batch_dir(a.batch)
    used = {r["id"] for b in a.exclude for r in read_jsonl(batch_dir(b) / "pages.jsonl")}

    if a.candidates:
        rows, seen = [], set(used)
        for kind, src, n, why in KINDS:
            order, dirs = ordered_candidates(kind, src, n, rng, seen)
            take = []
            per_pdf = Counter()
            for p in order:
                if len(take) >= a.candidates:
                    break
                if p.id in seen or per_pdf[p.pdf] >= 3:
                    continue
                take.append(p)
                seen.add(p.id)
                per_pdf[p.pdf] += 1
            rows += [row_for(p, kind, why, dirs) for p in take]
            print(f"{kind}: {len(take)} candidates")
        write_jsonl(out_dir / "candidates.jsonl", rows)
        img = out_dir / "cands" / "images"
        img.mkdir(parents=True, exist_ok=True)
        from .common import SOURCES
        for r in rows:
            dst = img / f"{r['id']}.png"
            if not dst.exists():
                dst.symlink_to(SOURCES[r["source"]] / "images" / f"{r['id']}.png")
        print(f"{len(rows)} candidates, images linked in {img}")
        return

    score = {}
    if a.scores:
        for r in read_jsonl(Path(a.scores)):
            score[r["id"]] = r["score"]
    per_pdf: Counter = Counter()
    picked, reserve = [], []
    pools = {}
    cands = read_jsonl(out_dir / "candidates.jsonl") if score else []
    for kind, src, n, why in KINDS:
        if score:
            rows = [r for r in cands if r["kind"] == kind and r["id"] not in used]
            rows.sort(key=lambda r: -score.get(r["id"], -1))
        else:
            order, dirs = ordered_candidates(kind, src, n, rng, used)
            rows = [row_for(p, kind, why, dirs) for p in order]
        pools[kind] = len(rows)
        take = []
        for r in rows:
            if len(take) >= n + max(1, round(a.reserve * n / 100)):
                break
            if r["id"] in used or per_pdf[r["pdf"]] >= 2:
                continue
            take.append(r)
            used.add(r["id"])
            per_pdf[r["pdf"]] += 1
        for i, r in enumerate(take):
            if score:
                r["ovis_score"] = score.get(r["id"])
            (picked if i < n else reserve).append(r)
    reserve = reserve[: a.reserve]
    for r in reserve:
        r["reserve"] = True
    write_jsonl(out_dir / "pages.jsonl", picked + reserve)
    c = Counter(r["kind"] for r in picked)
    lines = [f"# Batch {a.batch}: page pick (seed {a.seed}{', by Ovis failure score' if score else ''})", "",
             "| Kind | Source | Picked | Target | Candidates | Why |", "|---|---|---|---|---|---|"]
    for kind, src, n, why in KINDS:
        lines.append(f"| {kind} | {src} | {c[kind]} | {n} | {pools[kind]} | {why} |")
    lines += ["", f"Picked {len(picked)}, reserve {len(reserve)}, tables in picked pages "
              f"{sum(r['n_tables'] for r in picked)}, PDFs {len({r['pdf'] for r in picked})}."]
    (out_dir / "pick_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
