"""T's 30 pages across all R3 data (T, 10 December 2026: "The total I review myself is 30 pages only, no more. You
order them for me by priority, from every type and every case. The rest I want approved automatically or
corrected."), and what happens to every other table.

  ./tables_r3.sh all queue [--batches b1 b2 ...] [--budget N] [--write]
  python -m ocrsaai.tables.r3_queue [same options] [--db batch=path ...] [--list path]

The batches are r3_collect.batches of tables.yaml unless --batches is given; the cap, the reserved slots and the
review page ports are review.budget_pages, review.reserved and review.ports. Without --write the databases are
opened read-only and the plan is only printed; with --write each batch database gets the queue (below) and the
ordered list is written to --list (default DATA_ROOT/tables/r3/t_pages.md).

Unit: a page. The cap is hard and covers all R3 data: pages where a person already saved a table count first, then
the slots reserved for data not labelled yet (review.reserved: a batch name such as r3c1, or photos and pagetext for
the phone-photo rows and the full-page text drafts, which have no batch database here). A reserved batch that is
loaded gets its slots filled from its own pages; the others stay listed as reserved. The rest is chosen by
coverage: every page is described by its cases (tags):
  source (gastat, ummalqura, sama, ...), direction (rtl, ltr), "direction turned to the page's" (Gemini's direction
  differed from the page evidence), medium (digital, or scan / no text layer), shape (merged cells, several header
  rows, a totals row, large: 150 cells or more, or a plain grid), and on the machine side how each table ends: the
  check that confirmed it ("confirmed by page check", "PDF grid", "PaddleOCR-VL", "repair: column order", "repair:
  rows", "repair: direction from the page") or the reason it is not confirmed ("not confirmed: <reason>").
Pages are taken in rounds: in round 1 the page that covers the most cases not yet covered by any chosen (or already
reviewed) page, until every case is covered once; then round 2 for cases covered once, and so on. Ties go to the
most informative page (the most cells, a merged cell counting ten), then eval before train, then batch and page id.
Each chosen page has one line saying why it is there (the cases it is the first, or the second, ... page for).
A page whose tables are all machine-confirmed is an audit (T checks them as if new); a page with a table the
machines did not confirm is a review (T labels it).

Error rate per case: for each case, the machine-confirmed tables a person has saved (a decided result whose machine
entry was confirmed, then saved by a person) are compared with the machine label (r3_review.check_edits): unchanged
or changed, with a 95% upper bound of the changed share (Clopper-Pearson; 0 of n gives about 3/n). A case with a
changed table is named "not trustworthy yet"; a confirming check with no saved table is "not measured".

Everything outside T's pages: nothing waits for a person. A table ends as one of: machine-confirmed (the rule r3v2
and no red flag), machine-confirmed after a free repair (r3_repair.py), marked for a Gemini re-read with a hint
(r3_reread.py: the plan is ready, no paid call is made here), or left out of the delivery with its reason (also a
table re-read once and still not confirmed). The report counts these per batch.

Written with --write (per batch database; earlier "queue" results are replaced, except those of tables a person
has saved since, so an audit stays an audit): result source "queue" per table on a chosen page, {rank (the page's
place, 1 = first), kind "audit" (a machine-confirmed table) or "review", why, tags, built}, and one row with table id
"*" holding {built, budget, pages}. The review page (r3_review.py) then shows only queued tables as first checks and
the other waiting tables as drafts; ?page=<page id> opens a page directly, which the list uses.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from . import common, r3_export, r3_format, r3_reread
from .r3_collect import confirmed
from .r3_review import check_edits, person_done, shown_grid, snapshot

WAITING = ("structured", "needs_review", "auto_ok", "needs_qwen", "new", "read", "failed")
LARGE = 150
ON_T = "on T's pages"


def settings() -> dict:
    y = yaml.safe_load(open(common.REPO / "tables.yaml")) or {}
    return {"batches": (y.get("r3_collect") or {}).get("batches") or [], **(y.get("review") or {})}


def check_kind(machine: dict | None) -> str:
    checks = (machine or {}).get("checks") or []
    rep = next((c for c in checks if c.startswith("repaired: ")), None)
    if rep:
        return "repair: " + rep[len("repaired: "):].split(",")[0].split(" (")[0].replace("re-read", "Gemini re-read")
    c = " ".join(checks)
    return "page check" if c.startswith("page check") else "PDF grid" if c.startswith("PDF grid") else \
        "PaddleOCR-VL" if c.startswith("PaddleOCR-VL") else "other"


def load(batch: str, path: Path, people: dict) -> list[dict]:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    res = defaultdict(dict)
    for r in db.execute("SELECT tbl, source, data, usd FROM results WHERE source IN ('decided', 'inventory', "
                        "'queue', 'gemini', 'gemini_charloop', 'gemini_reread', 'pagecheck')"):
        res[r["tbl"]][r["source"]] = (json.loads(r["data"]) if r["data"] else {}, r["usd"] or 0.0)
    pages = {p["id"]: json.loads(p["rec"]) for p in db.execute("SELECT id, rec FROM pages")}
    out = []
    for t in db.execute("SELECT * FROM tables ORDER BY id"):
        rec = pages[t["page"]]
        final = json.loads(t["final"]) if t["final"] else None
        dec = res[t["id"]].get("decided", ({}, 0))[0]
        g = shown_grid(None, dec, res[t["id"]].get("inventory", ({}, 0))[0])
        cells = (g or {}).get("cells") or []
        meta = r3_format.table_meta(g) if cells else {}
        page = res[t["id"]].get("pagecheck", ({}, 0))[0]
        notes = [f.get("note", "") for f in dec.get("flags", []) if isinstance(f, dict)]
        out.append({"batch": batch, "id": t["id"], "page": t["page"], "status": t["status"], "final": final,
                    "person": person_done(t["status"], final, people), "source": rec.get("source"),
                    "split": r3_export.split_of(r3_export.group_of(rec)[0], record=False),
                    "dir": (g or {}).get("dir"), "machine": dec.get("machine"), "decided": dec,
                    "inventory": res[t["id"]].get("inventory", ({}, 0))[0],
                    "spans": bool(meta.get("has_spans")), "header_rows": meta.get("header_rows", 0),
                    "totals": bool(meta.get("totals_row")), "cells": len(cells),
                    "merged": sum(1 for c in cells if c.get("rs", 1) > 1 or c.get("cs", 1) > 1),
                    "to_look": sum(1 for c in cells if not confirmed(c)),
                    "scan": bool(page) and page.get("order") is None and "scan" in (page.get("why") or ""),
                    "turned": any(n.startswith("direction: Gemini") for n in notes),
                    "reread": "gemini_reread" in res[t["id"]],
                    "queue": res[t["id"]].get("queue", (None, 0))[0],
                    "usd": sum(v[1] for k, v in res[t["id"]].items() if k.startswith("gemini"))})
    db.close()
    return out


def blocked_by(t: dict) -> str:
    """The one thing that keeps a table from machine_confirmed: the structure rule's reason, else the first red flag."""
    m = t["machine"] or {}
    return (m.get("why") or "") if not m.get("structure_confirmed") else ((m.get("blockers") or ["?"])[0])


def reason(t: dict) -> str:
    m = t["machine"] or {}
    if not m:
        return "structure rule not run"
    why = re.sub(r"^\d+ ", "", blocked_by(t).split(":")[0].split(" (")[0])
    return ("structure: " if not m.get("structure_confirmed") else "red flag: ") + why


def machine_ok(t: dict) -> bool:
    return bool((t["machine"] or {}).get("confirmed"))


def tags(t: dict) -> list[str]:
    out = [f"source {t['source']}", f"direction {t['dir'] or 'unknown'}",
           "medium scan / no text layer" if t["scan"] else "medium digital"]
    if t["turned"]:
        out.append("direction turned to the page's")
    shape = [s for s, on in (("merged cells", t["spans"]), ("several header rows", t["header_rows"] >= 2),
                             ("totals row", t["totals"]), (f"large ({LARGE}+ cells)", t["cells"] >= LARGE)) if on]
    out += [f"shape {s}" for s in shape or ["plain grid"]]
    if machine_ok(t):
        out.append("confirmed by " + check_kind(t["machine"]))
    else:
        out.append("not confirmed: " + reason(t))
    return out


def informative(ts: list[dict]) -> int:
    return sum(t["cells"] + 10 * t["merged"] for t in ts)


def cover(pages: dict, counts: Counter, n: int, taken: set) -> list[tuple]:
    """Up to n pages chosen in coverage rounds (see the module doc): [(page key, why)]. counts and taken change."""
    out: list[tuple] = []
    level = 1
    while len(out) < n and any(p not in taken for p in pages):
        best, best_key = None, None
        for p in sorted(pages):
            if p in taken:
                continue
            ts = pages[p]
            new = sorted({x for t in ts for x in tags(t)} - {x for x, k in counts.items() if k >= level})
            if not new:
                continue
            key = (len(new), informative(ts), any(t["split"] == "eval" for t in ts))
            if best_key is None or key > best_key:
                best, best_key = (p, new), key
        if best is None:
            level += 1
            continue
        p, new = best
        taken.add(p)
        counts.update({x for t in pages[p] for x in tags(t)})
        out.append((p, ("first" if level == 1 else f"page {level}") + " for: " + ", ".join(new)))
    return out


def plan(tables: list[dict], budget: int, reserved: dict | None = None) -> dict:
    """T's pages: queue [(page key or None for a reserved slot, kind, why)] in order, the pages already reviewed,
    and the open tables of each page."""
    by_page = defaultdict(list)
    for t in tables:
        by_page[(t["batch"], t["page"])].append(t)
    done = sorted({(t["batch"], t["page"]) for t in tables if t["person"]})
    counts = Counter(x for p in done for t in by_page[p] if t["status"] not in ("skipped", "not_table")
                     for x in tags(t))
    taken = set(done)
    left = max(0, budget - len(done))
    loaded = {t["batch"] for t in tables}
    open_ = {}
    for p, ts in by_page.items():
        ts = [t for t in ts if not t["person"] and (t["status"] in WAITING or t["status"] == "machine_confirmed")]
        if ts:
            open_[p] = ts
    picked: list[tuple] = []
    for name, n in (reserved or {}).items():
        n = min(int(n), left - len(picked))
        if n <= 0:
            continue
        if name in loaded:
            got = cover({p: ts for p, ts in open_.items() if p[0] == name}, counts, n, taken)
            picked += got + [(None, f"reserved for {name}, no page of it left")] * (n - len(got))
        else:
            picked += [(None, f"reserved for {name} (not labelled yet)")] * n
    picked += cover(open_, counts, left - len(picked), taken)
    queue = [(p, None if p is None else ("audit" if all(machine_ok(t) for t in open_[p]) else "review"), why)
             for p, why in picked]
    return {"queue": queue, "done": done, "by_page": by_page, "open": open_, "budget": budget}


def outcome(t: dict, on_t_pages: bool) -> str:
    """How a table ends (see the module doc)."""
    if t["status"] in ("skipped", "not_table"):
        return "skipped"
    if t["person"]:
        return "checked by a person"
    if on_t_pages:
        return ON_T
    if t["status"] == "machine_confirmed":
        return "machine-confirmed after a free repair" if (t["machine"] or {}).get("repaired") else \
            "machine-confirmed"
    if t["reread"]:
        return "left out: re-read, still not confirmed"
    why = r3_reread.wanted({"status": t["status"]}, t["decided"], False)
    return "marked for a Gemini re-read" if why is None else "left out: " + reason(t)


def audit_result(tables: list[dict]) -> dict:
    """Machine-confirmed tables a person saved: unchanged or changed against the machine label, overall and per
    case."""
    per: dict = defaultdict(lambda: {"saved": 0, "changed": 0})
    n, unchanged, changed, fields = 0, 0, 0, Counter()
    for t in tables:
        if not machine_ok(t):
            continue
        n += (t["queue"] or {}).get("kind") == "audit"
        if not t["person"]:
            continue
        machine = shown_grid(None, t["decided"], t["inventory"])
        edits = check_edits(snapshot(machine), t["final"]) if machine and machine.get("cells") else [{"field": "?"}]
        if edits:
            changed += 1
            fields.update({e["field"] for e in edits})
        else:
            unchanged += 1
        for x in tags(t):
            per[x]["saved"] += 1
            per[x]["changed"] += bool(edits)
    saved = unchanged + changed
    return {"audit_tables": n, "saved": saved, "unchanged": unchanged, "changed": changed,
            "fields_changed": dict(fields), "changed_upper_95": upper(changed, saved),
            "per_case": {k: {**v, "upper_95": upper(v["changed"], v["saved"]),
                             "trust": "not trustworthy yet" if v["changed"] else "no change found"}
                         for k, v in sorted(per.items())}}


def upper(k: int, n: int) -> float | None:
    """One-sided 95% Clopper-Pearson upper bound of a share k / n (bisection on the binomial tail)."""
    if not n:
        return None
    if k >= n:
        return 1.0
    from math import comb
    lo, hi = k / n, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        tail = sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
        lo, hi = (p, hi) if tail > 0.05 else (lo, p)
    return round(hi, 3)


def link(p: tuple, ports: dict) -> str:
    port = (ports or {}).get(p[0])
    return f"http://127.0.0.1:{port}/?page={p[1]}" if port else f"{p[0]} review page, ?page={p[1]}"


def report(tables: list[dict], pl: dict, ports: dict | None = None) -> str:
    chosen = [p for p, _, _ in pl["queue"] if p]
    on_t = set(chosen) | set(pl["done"])
    out = [f"# T's pages: at most {pl['budget']} across all R3 data", "",
           f"Already reviewed by a person: {len(pl['done'])} pages. Chosen now: {len(chosen)} pages (audit "
           f"{sum(1 for _, k, _ in pl['queue'] if k == 'audit')}, review "
           f"{sum(1 for _, k, _ in pl['queue'] if k == 'review')}); reserved for data not labelled yet: "
           f"{sum(1 for p, _, _ in pl['queue'] if p is None)}.", "",
           "| # | Kind | Batch | Page | Tables | Split | Open | Why |", "|---:|---|---|---|---:|---|---|---|"]
    for i, (p, kind, why) in enumerate(pl["queue"], 1):
        if p is None:
            out.append(f"| {i} | reserved |  |  |  |  |  | {why} |")
            continue
        ts = pl["open"][p]
        out.append(f"| {i} | {kind} | {p[0]} | {p[1]} | {len(ts)} | {ts[0]['split']} | {link(p, ports)} | {why} |")
    cases = Counter(x for ts in pl["open"].values() for t in ts for x in tags(t))
    covered = {x for p in on_t for t in pl["by_page"][p] if t["status"] not in ("skipped", "not_table")
               for x in tags(t)}
    missing = sorted(x for x in cases if x not in covered)
    out += ["", f"Cases: {len(cases)}; covered by T's pages: {len(cases) - len(missing)}" +
            (f"; not covered (no slot left): {', '.join(missing)}" if missing else "") + "."]
    out += ["", "## How every table ends, per batch", "",
            "| Batch | Tables | Checked by a person | On T's pages | Machine-confirmed | Machine-confirmed after a "
            "free repair | Marked for a Gemini re-read | Left out |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    left_by: dict = {}
    reread: dict = {}
    for b in dict.fromkeys(t["batch"] for t in tables):
        ts = [t for t in tables if t["batch"] == b and t["status"] not in ("skipped", "not_table")]
        oc = Counter(outcome(t, (t["batch"], t["page"]) in on_t) for t in ts)
        left_by[b] = Counter({k[len("left out: "):]: v for k, v in oc.items() if k.startswith("left out: ")})
        usd = [t["usd"] for t in tables if t["batch"] == b and t["usd"]]
        reread[b] = (oc["marked for a Gemini re-read"], sum(usd) / len(usd) if usd else 0.0)
        out.append(f"| {b} | {len(ts)} | {oc['checked by a person']} | {oc[ON_T]} | {oc['machine-confirmed']} | "
                   f"{oc['machine-confirmed after a free repair']} | {oc['marked for a Gemini re-read']} | "
                   f"{sum(left_by[b].values())} |")
    for b, c in left_by.items():
        if c:
            out += ["", f"Left out of {b}: " + "; ".join(f"{k} {v}" for k, v in c.most_common()) + "."]
    if any(n for n, _ in reread.values()):
        out += ["", "Gemini re-read cost estimate (the batch's Gemini cost per table so far; no call made): " +
                "; ".join(f"{b} {n} tables, about ${n * per:.2f}" for b, (n, per) in reread.items() if n) + "."]
    a = audit_result(tables)
    out += ["", "## Error rate per case (machine-confirmed tables a person saved)", ""]
    if not a["saved"]:
        out.append("No machine-confirmed table has been saved by a person yet: no case is measured.")
    else:
        out += [f"Overall: {a['saved']} saved, {a['changed']} changed (at most {a['changed_upper_95']:.0%} changed, "
                "95% upper bound).", "", "| Case | Saved | Changed | Upper bound | |", "|---|---:|---:|---:|---|"]
        for k, v in a["per_case"].items():
            out.append(f"| {k} | {v['saved']} | {v['changed']} | {v['upper_95']:.0%} | {v['trust']} |")
        unmeasured = sorted(x for x in cases if x.startswith("confirmed by") and x not in a["per_case"])
        if unmeasured:
            out += ["", "Not measured: " + ", ".join(unmeasured) + "."]
    return "\n".join(out) + "\n"


def write(batch: str, path: Path, pl: dict, built: float, tables: list[dict]) -> int:
    from .db import DB
    keep = [t["id"] for t in tables if t["batch"] == batch and t["person"]]
    db = DB(path)
    db.c.execute(f"DELETE FROM results WHERE source='queue' AND tbl NOT IN ({','.join('?' * len(keep))})", keep)
    db.c.commit()
    n = 0
    for i, (p, _, why) in enumerate(pl["queue"], 1):
        if p is None or p[0] != batch:
            continue
        for t in pl["open"][p]:
            k = "audit" if t["status"] == "machine_confirmed" else "review"
            db.put(t["id"], "queue", True, {"rank": i, "kind": k, "why": why, "tags": tags(t), "built": built})
            n += 1
    db.put("*", "queue", True, {"built": built, "budget": pl["budget"],
                                "pages": sum(1 for p, _, _ in pl["queue"] if p and p[0] == batch)})
    db.c.close()
    return n


def main(argv: list[str] | None = None) -> dict:
    st = settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", nargs="+", default=None)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--people", default=None)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--list", default=None, help="the ordered list for T (default DATA_ROOT/tables/r3/t_pages.md)")
    ap.add_argument("--db", nargs="*", default=[], metavar="BATCH=PATH",
                    help="read (and with --write change) this database in place of DATA_ROOT/tables/<batch>")
    a = ap.parse_args(argv)
    batches = list(dict.fromkeys(a.batches or st["batches"]))
    paths = {b: common.DATA / "tables" / b / "tables.db" for b in batches}
    paths.update({k: Path(v) for k, v in (x.split("=", 1) for x in a.db)})
    people = r3_export.read_people(a.people or r3_export.PEOPLE)
    budget = a.budget if a.budget is not None else int(st.get("budget_pages", 30))
    tables = [t for b in batches for t in load(b, paths[b], people)]
    pl = plan(tables, budget, st.get("reserved") or {})
    rep = report(tables, pl, st.get("ports") or {})
    print(rep)
    if a.write:
        built = time.time()
        for b in batches:
            print(f"{b}: {write(b, paths[b], pl, built, tables)} tables queued")
        lst = Path(a.list) if a.list else common.DATA / "tables" / "r3" / "t_pages.md"
        lst.parent.mkdir(parents=True, exist_ok=True)
        lst.write_text(rep, encoding="utf-8")
        print(f"list: {lst}")
    return {"plan": pl, "report": rep}


if __name__ == "__main__":
    main()
