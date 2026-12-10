"""One review site for T's pages across every R3 batch (T, 10 December 2026: all pages in one place, each page shown
fully labelled, text and tables together).

  ./tables_r3.sh all review [--port 7880] [--list <json>] [--reviewer T]
  python -m ocrsaai.tables.r3_hub [same options]

The site listens on 127.0.0.1 only (reached through an SSH tunnel) and has no login; --reviewer is the name saved
with every label. The list is a JSON file (default DATA_ROOT/tables/r3/t_pages.json): [{"batch", "page", "kind":
"review" or "audit", "why"}], in T's order. The batches served are those named in the list.

  /                       the list on the left, the chosen page on the right: its image beside its whole label
  /api/list               the list with the state of each page
  /api/full/<batch>/<pid> the whole label of a page as HTML blocks, and what is missing
  /b/<batch>/             the review page of that batch (r3_review.make_app), unchanged, for editing and saving;
                          r3_review_ui.html reads its address prefix from the path

The whole label of a page is built as the page row of the export builds it (r3_pagetext.join), but nothing is left
out: the page text a person saved, else the latest good Gemini draft, with each [[TABLE n]] mark replaced by the
grid the review page shows for that table (r3_review.shown_grid: the saved final, else the decided grid), written
with r3_format.to_html(r3_format.delivered(grid)). Each table block carries its state: saved by a person,
machine-confirmed, or not confirmed. A page is "complete" when it has a page text, every table mark has a grid and
no grid is without text; what is missing is listed in "problems" and shown in red. Nothing is written by this
module; saving goes through the batch review page.
"""
from __future__ import annotations

import argparse
import html as htmllib
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from . import r3_export, r3_format, r3_pagetext, r3_review
from .common import batch_dir, load_cfg
from .db import DB

UI = Path(__file__).with_name("r3_hub_ui.html")
LIST = r3_export.R3 / "t_pages.json"


def empty(g: dict | None) -> bool:
    return not g or not any((c.get("text") or "").strip() for c in g.get("cells", []))


def table_state(t, final: dict | None, decided: dict) -> str:
    if final and final.get("by"):
        return f"saved by {final['by']}"
    if t["status"] == "machine_confirmed":
        return "machine-confirmed: " + str((decided.get("machine") or {}).get("why") or "")
    return "not confirmed: " + str((decided.get("machine") or {}).get("why") or t["status"])


def full_page(db: DB, batch: str, pid: str) -> dict:
    if not db.page(pid):
        raise HTTPException(404)
    prompt = (load_cfg(batch, save=False).get("pagetext") or {}).get("prompt_version") or "p1"
    tabs = {t["id"]: t for t in db.c.execute("SELECT * FROM tables WHERE page=? ORDER BY k", (pid,))}
    grids, states = {}, {}
    for tid, t in tabs.items():
        d = (db.get(tid, "decided") or {}).get("data") or {}
        final = json.loads(t["final"]) if t["final"] else None
        grids[tid] = r3_review.shown_grid(final, d, (db.get(tid, "inventory") or {}).get("data") or {})
        states[tid] = table_state(t, final, d)
    problems, blocks, placed = [], [], set()
    draft = r3_pagetext.draft(db, pid, prompt) if r3_pagetext.has_table(db) else None
    saved = r3_pagetext.saved_text(db, pid)

    def table_block(tid: str) -> dict:
        g = grids.get(tid)
        placed.add(tid)
        if empty(g):
            problems.append(f"table {tabs[tid]['k'] + 1} has no text")
            return {"kind": "missing", "table": tid, "text": f"table {tabs[tid]['k'] + 1}: no label text"}
        try:
            body = r3_format.to_html(r3_format.delivered(g))
        except Exception as e:
            problems.append(f"table {tabs[tid]['k'] + 1} cannot be written: {e}")
            return {"kind": "missing", "table": tid, "text": f"table {tabs[tid]['k'] + 1}: {e}"}
        return {"kind": "table", "table": tid, "n": tabs[tid]["k"] + 1, "html": body, "state": states[tid],
                "ok": states[tid].startswith(("saved", "machine-confirmed"))}

    if not draft:
        problems.append("no page text")
    else:
        para: list[str] = []

        def flush():
            if para:
                blocks.append({"kind": "text", "html": "<br>".join(htmllib.escape(s) for s in para)})
                para.clear()

        for line in (saved["markdown"] if saved else draft["markdown"]).splitlines():
            s = line.strip()
            m = r3_pagetext.MARK.fullmatch(s)
            if m:
                flush()
                name = f"{m.group(1)} {m.group(2)}"
                tid = (draft["marks"].get(name) or {}).get("table")
                if m.group(1) == "TABLE" and tid in tabs:
                    blocks.append(table_block(tid))
                else:
                    blocks.append({"kind": "figure", "text": name.lower()})
            elif not s:
                flush()
            elif s.startswith("<img"):
                flush()
                blocks.append({"kind": "figure", "text": "figure"})
            else:
                para.append(r3_format.deliver_text(line.rstrip()))
        flush()
    for tid, t in tabs.items():
        if tid not in placed and t["status"] not in ("not_table", "skipped"):
            if draft:
                problems.append(f"table {t['k'] + 1} has no place in the page text")
            blocks.append(table_block(tid))
    return {"batch": batch, "page": pid, "blocks": blocks, "problems": problems,
            "page_text": "saved by " + saved["by"] if saved else "Gemini draft" if draft else None,
            "tables": len(tabs), "tables_ok": sum(1 for b in blocks if b["kind"] == "table" and b["ok"]),
            "tables_person": sum(1 for b in blocks if b["kind"] == "table" and b["state"].startswith("saved"))}


def make_hub(entries: list[dict], reviewer: str = "T", people: Path | str | None = None) -> FastAPI:
    app = FastAPI()
    batches = sorted({e["batch"] for e in entries})
    dbs = {b: DB(batch_dir(b) / "tables.db") for b in batches}
    for b in batches:
        app.mount(f"/b/{b}", r3_review.make_app(b, True, reviewer, people))

    @app.get("/", response_class=HTMLResponse)
    def index():
        return UI.read_text()

    @app.get("/api/list")
    def listing():
        out = []
        for n, e in enumerate(entries, 1):
            f = full_page(dbs[e["batch"]], e["batch"], e["page"])
            out.append({"n": n, **e, "problems": f["problems"], "tables": f["tables"], "tables_ok": f["tables_ok"],
                        "tables_person": f["tables_person"], "page_text": f["page_text"]})
        return out

    @app.get("/api/full/{batch}/{pid}")
    def full(batch: str, pid: str):
        if batch not in dbs:
            raise HTTPException(404)
        return full_page(dbs[batch], batch, pid)

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7880)
    ap.add_argument("--list", default=str(LIST))
    ap.add_argument("--reviewer", default="T")
    ap.add_argument("--people", default=str(r3_export.PEOPLE))
    a = ap.parse_args()
    import uvicorn
    uvicorn.run(make_hub(json.loads(Path(a.list).read_text()), a.reviewer, a.people), host="127.0.0.1", port=a.port,
                log_level="warning")


if __name__ == "__main__":
    main()
