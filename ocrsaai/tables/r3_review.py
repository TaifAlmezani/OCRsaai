"""R3 review page: the review page of review.py plus what the R3 delivery needs (DATA_REQUEST v6.2, 1.2, 1.5-1.7
and R3). One screen per page, the scan with its table boxes on the left, the table on the right.

  ./tables_r3.sh <batch> review [--port 7871] [--no-login --reviewer <name>] [--people <yaml>]

From the MacBook:  ssh -L 7871:127.0.0.1:7871 wakeb   then open http://127.0.0.1:7871
Login: REVIEW_USERS in .env ("name:password,..."), or --no-login on 127.0.0.1 only; every save records who made it.
A person is a name in the people file (r3_export.read_people, default DATA_ROOT/tables/r3/people.yaml, the file the
export reads); the file is read again on every request, so a person added to it counts without a restart. Accept
and Confirm by a signed-in name that is not in the people file are refused (403), since the export would not
deliver that table.

Two jobs, chosen per table from its state and the signed-in person:
  first check   every table that is not reviewed by a person, skipped or not_table. A table with status auto_ok,
                or reviewed with a final.by that is not in the people file (a rule or a model), is not checked:
                in R3 a rule never finishes a table. Accept sets status reviewed, final.by and final.ts.
  second check  a table a different person accepted, on a page whose group is eval (r3_export.split_of of
                r3_export.group_of), with no final.checked_by. Confirm sets final.checked_by and final.checked_ts
                and never changes final.by. A second check by the person who is final.by is refused (409).
                What the checker changed is kept in final.check_edits, a list of {r, c, field, old, new}: per cell
                text (lines joined by a newline) and th; per table (r and c null) dir, caption, row_header,
                totals_row, styled, mirror, and "structure" (old and new HTML) when the cell layout itself changed, in
                which case cells are not compared one by one. A change of direction alone is compared with the
                columns turned back, so it counts once. While a second check is open, the grid as it was
                accepted is kept in final.check_base; Confirm removes it.
The split is read from the registry without adding to it (record=False); the draw gives the same side the export
will record.

Machine-confirmed tables and T's review queue (structure rule r3v2, T's decisions of 10 Dec 2026; nothing changes
for a batch without them): a table with status machine_confirmed (decide.py) has the job "machine": it needs no
person and is not in the queue, but the filter ?machine lists the pages that hold one, and Accept still works on it
(it then becomes a person-checked table). When ./tables_r3.sh all queue --write has built T's queue (r3_queue.py:
result "queue" per queued table, and a row of source "queue" with table id "*" for the batch), a table that is in it
is a first check (an audit of a machine-confirmed table among them), and a table that waits for a first check but is
not in it is a "draft": not on T's pages, delivered only when a free repair or a Gemini re-read confirms it, listed
under ?draft. The queue lists the pages in the order of their best queue rank, then as before; the first-check line
shows the page's place in T's list and why it is there; ?page=<page id> opens that page. A batch whose database has
no "queue" row behaves exactly as before.

Autosave keeps the grid in tables.final with final.edited_by and final.edited_ts; only Accept sets final.by.
Accept or Confirm also needs the direction confirmed by the person (dir_confirmed in the request; the page asks
for it on every table, both jobs) and r3_format.from_html(r3_format.to_html(grid)) with no problems, else 422
with the problems. A new Accept removes an earlier second check (checked_by, checked_ts, check_edits), because
the checked version is no longer the one that will be delivered.

Saved on the grid: dir "rtl" or "ltr" (never null), dir_confirmed_by (the person who accepted), caption,
row_header and totals_row (booleans, pre-filled by r3_format.table_meta), styled (list of STYLES, pre-filled from
an "inventory" result's styled, whose pipeline names column_fill, cell_highlight and zebra become coloured_column,
highlighted_cell and zebra_rows), mirror (boolean: label columns on both sides, the bilingual mirror layout whose
counting the requester has not ruled on yet; pre-filled from the inventory result's stub_both and bilingual,
exported as mirror_layout), and per cell lines (only when more than one line; empty lines dropped) with text
the lines joined by one space. The direction box also shows the table's own layout hint and its reasons from the
page row (table_dirs, table_dir_why of r3_pick.py). Page notes and page skips go to pages.review and pages.status as in review.py.

Page text (full-page rows, r3_pagerow.py): GET /api/pagetext/<page> gives the page's text outside the tables, the
latest good Gemini draft of the batch's pagetext.prompt_version (r3_pagetext.draft) or the text a person saved
(r3_pagetext.saved_text), with the table id of each [[TABLE n]] mark; {"draft": null} when the page has no draft or
the database has no pagetext table. POST /api/pagetext/<page> {"markdown"} saves it by r3_pagetext.save_text (table
pagetext_final, made on the first save; the pagetext rows are not changed): 403 for a name not in the people file,
422 with the problems when a check fails (a mark missing or doubled, a table written, ...). The export then uses the
saved text, and the page text counts as checked by that person. The page shows the text under the table for any page
with a draft; the review list (r3_queue.py) says which pages are T's.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import time
from pathlib import Path

import cv2
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from . import r3_export, r3_format
from .common import batch_dir, local
from .db import DB
from .grid import norm_space
from .review import norm_flags

UI = Path(__file__).with_name("r3_review_ui.html")
STYLES = ["highlighted_cell", "coloured_column", "coloured_cell", "header_fill", "zebra_rows"]
INVENTORY_STYLES = {"cell_highlight": "highlighted_cell", "column_fill": "coloured_column", "zebra": "zebra_rows"}
KEPT = ("by", "ts", "checked_by", "checked_ts", "check_edits", "check_base", "dir_confirmed_by", "edited_by",
        "edited_ts")
security = HTTPBasic(auto_error=False)


def person_done(status: str, final: dict | None, people: dict) -> bool:
    return status == "reviewed" and bool(final) and str(final.get("by") or "") in people


def job_of(status: str, final: dict | None, split: str, user: str, people: dict, queued: bool | None = None) -> str:
    """first, second, wait (eval, accepted by this person, waits for someone else), done, machine (machine-confirmed,
    not queued) or draft (not in T's queue). queued: None when the batch has no review queue, else whether this table
    is in it."""
    if status in ("skipped", "not_table"):
        return "done"
    if not person_done(status, final, people):
        if status == "machine_confirmed" and not queued:
            return "machine"
        return "draft" if queued is False else "first"
    if final.get("checked_by") or split != "eval":
        return "done"
    return "wait" if final["by"] == user else "second"


def clean_cells(g: dict) -> None:
    for c in g.get("cells") or []:
        raw = c.get("lines") or [c.get("text") or ""]
        lines = [s for s in (norm_space(str(x)) for x in raw) if s]
        if len(lines) > 1:
            c["lines"] = lines
        else:
            c.pop("lines", None)
        c["text"] = " ".join(lines)


def styled_of(raw) -> list[str]:
    if isinstance(raw, dict):
        raw = [k for k, v in raw.items() if v]
    out = []
    for s in raw or []:
        s = INVENTORY_STYLES.get(str(s), str(s))
        if s in STYLES and s not in out:
            out.append(s)
    return out


def snapshot(g: dict) -> dict:
    keep = ("r", "c", "rs", "cs", "th", "text", "lines")
    out = {k: g.get(k) for k in ("dir", "caption", "row_header", "totals_row", "styled", "mirror")}
    out["cells"] = [{k: c[k] for k in keep if k in c} for c in g.get("cells") or []]
    return out


def mirrored(g: dict) -> dict:
    n = max([c["c"] + c.get("cs", 1) for c in g["cells"]], default=0)
    cells = [{**c, "c": n - c["c"] - c.get("cs", 1)} for c in g["cells"]]
    return {**g, "cells": cells, "dir": "ltr" if r3_format.direction(g) == "rtl" else "rtl"}


def check_edits(old: dict, new: dict) -> list[dict]:
    out = []

    def table(field, a, b):
        if a != b:
            out.append({"r": None, "c": None, "field": field, "old": a, "new": b})

    table("dir", r3_format.direction(old), r3_format.direction(new))
    table("caption", norm_space(str(old.get("caption") or "")), norm_space(str(new.get("caption") or "")))
    mo, mn = r3_format.table_meta(old), r3_format.table_meta(new)
    for f in ("row_header", "totals_row"):
        table(f, mo[f], mn[f])
    table("styled", sorted(styled_of(old.get("styled"))), sorted(styled_of(new.get("styled"))))
    table("mirror", bool(old.get("mirror")), bool(new.get("mirror")))
    same_dir = new if r3_format.direction(new) == r3_format.direction(old) else mirrored(new)

    def layout(g):
        return sorted((c["r"], c["c"], c.get("rs", 1), c.get("cs", 1)) for c in g["cells"])

    if layout(old) != layout(same_dir):
        table("structure", r3_format.to_html(old), r3_format.to_html(new))
        return out
    before = {(c["r"], c["c"]): c for c in old["cells"]}
    for c in sorted(same_dir["cells"], key=lambda c: (c["r"], c["c"])):
        b = before[(c["r"], c["c"])]
        ta, tb = "\n".join(r3_format.cell_lines(b)), "\n".join(r3_format.cell_lines(c))
        if ta != tb:
            out.append({"r": c["r"], "c": c["c"], "field": "text", "old": ta, "new": tb})
        if bool(b.get("th")) != bool(c.get("th")):
            out.append({"r": c["r"], "c": c["c"], "field": "th", "old": bool(b.get("th")), "new": bool(c.get("th"))})
    return out


def shown_grid(final: dict | None, decided: dict, inventory: dict) -> dict | None:
    """The grid the page shows for a table: the saved final, else the decided grid, with dir, row_header,
    totals_row, caption, styled and mirror filled in as the page proposes them. decided and inventory are the data
    of the table's "decided" and "inventory" results (empty dict when missing)."""
    grid = final or decided.get("grid")
    if not grid:
        return grid
    grid = dict(grid)
    proposal = final.get("dir") if final else decided.get("dir") or grid.get("dir")
    grid["dir"] = r3_format.direction({"dir": proposal})
    meta = r3_format.table_meta(grid) if grid.get("cells") else {"row_header": False, "totals_row": False}
    grid["row_header"], grid["totals_row"] = meta["row_header"], meta["totals_row"]
    grid["caption"] = norm_space(str(grid.get("caption") or ""))
    grid["styled"] = styled_of(grid["styled"] if "styled" in grid else inventory.get("styled"))
    grid["mirror"] = bool(grid["mirror"] if "mirror" in grid else
                          inventory.get("stub_both") and inventory.get("bilingual"))
    return grid


def problems_of(g: dict, body: dict) -> list[str]:
    out = []
    if not body.get("dir_confirmed") or g.get("dir") not in ("rtl", "ltr"):
        out.append("direction not confirmed: press rtl or ltr after looking at which column is first on the page")
    if not g.get("cells"):
        out.append("the table has no cells")
        return out
    return out + r3_format.from_html(r3_format.to_html(g))["problems"]


def make_app(batch: str, no_login: bool = False, reviewer: str = "local",
             people: Path | str | None = None) -> FastAPI:
    people_file = people or r3_export.PEOPLE
    bd = batch_dir(batch)
    db = DB(bd / "tables.db")
    cache = bd / "review" / "img"
    cache.mkdir(parents=True, exist_ok=True)
    users = {} if no_login else dict(u.split(":", 1) for u in os.environ.get("REVIEW_USERS", "").split(",") if ":" in u)
    groups: dict[str, tuple[str, str, str]] = {}
    app = FastAPI()

    def who(cred: HTTPBasicCredentials | None = Depends(security)) -> str:
        if not users:
            return reviewer
        if cred and cred.username in users and secrets.compare_digest(cred.password, users[cred.username]):
            return cred.username
        raise HTTPException(401, headers={"WWW-Authenticate": "Basic"})

    def group(pid: str, rec: dict) -> tuple[str, str, str]:
        if pid not in groups:
            g, name = r3_export.group_of(rec)
            groups[pid] = (g, name, r3_export.split_of(g, r3_export.SPLITS, record=False))
        return groups[pid]

    def dir_reasons(tid: str) -> list[str]:
        out = []
        for src in ("structure", "decided"):
            for f in norm_flags(json.dumps(((db.get(tid, src) or {}).get("data") or {}).get("flags") or [])):
                note = str(f.get("note") or "")
                if note.lower().startswith("direction") and note not in out:
                    out.append(note)
        return out

    def queue_of() -> dict | None:
        """{table id: queue entry} of T's review queue, or None when this batch has none."""
        rows = list(db.c.execute("SELECT tbl, data FROM results WHERE source='queue'"))
        if not rows:
            return None
        return {r["tbl"]: json.loads(r["data"] or "{}") for r in rows if r["tbl"] != "*"}

    def page_view(pid: str, user: str) -> dict:
        p = db.page(pid)
        if not p:
            raise HTTPException(404)
        rec = json.loads(p["rec"])
        size = json.loads(p["size"] or "null") or [0, 0]
        g_id, g_name, split = group(pid, rec)
        people = r3_export.read_people(people_file)
        q = queue_of()
        tabs = []
        for t in db.c.execute("SELECT * FROM tables WHERE page=? ORDER BY k", (pid,)):
            d = (db.get(t["id"], "decided") or {}).get("data") or {}
            final = json.loads(t["final"]) if t["final"] else None
            grid = shown_grid(final, d, (db.get(t["id"], "inventory") or {}).get("data") or {})
            tabs.append({"id": t["id"], "k": t["k"], "box": json.loads(t["box"]), "scale": t["scale"],
                         "rotation": t["rotation"], "status": t["status"], "grid": grid,
                         "flags": norm_flags(t["flags"]), "clean": d.get("clean", False), "error": t["error"],
                         "dir": (grid or {}).get("dir", "ltr"), "dir_reasons": dir_reasons(t["id"]),
                         "dir_hint": (rec.get("table_dirs") or {}).get(str(t["k"])),
                         "dir_why": (rec.get("table_dir_why") or {}).get(str(t["k"])) or [],
                         "job": job_of(t["status"], final, split, user, people,
                                       None if q is None else t["id"] in q),
                         "queue": (q or {}).get(t["id"]), "machine": d.get("machine"),
                         "labeller": final["by"] if person_done("reviewed", final, people) else None,
                         "accepted_by": (final or {}).get("by"), "edited_by": (final or {}).get("edited_by"),
                         "checked_by": (final or {}).get("checked_by")})
        return {"id": pid, "kind": rec.get("kind"), "reason": rec.get("reason"), "source": rec.get("source"),
                "size": size, "status": p["status"], "review": json.loads(p["review"] or "null"),
                "reserve": bool(rec.get("reserve")), "direction_hint": rec.get("direction_hint"),
                "group": g_id, "group_name": g_name, "split": split, "user": user, "tables": tabs}

    @app.get("/", response_class=HTMLResponse)
    def index(user: str = Depends(who)):
        return UI.read_text()

    @app.get("/api/queue")
    def queue(user: str = Depends(who)):
        pages, first, second, reserve_first, machine, draft = [], 0, 0, 0, 0, 0
        people = r3_export.read_people(people_file)
        q = queue_of()
        for p in db.pages():
            rec = json.loads(p["rec"])
            split = group(p["id"], rec)[2]
            ts = list(db.c.execute("SELECT id, status, flags, final FROM tables WHERE page=?", (p["id"],)))
            jobs = [job_of(t["status"], json.loads(t["final"]) if t["final"] else None, split, user, people,
                           None if q is None else t["id"] in q) for t in ts]
            ranks = [q[t["id"]].get("rank") for t in ts if q and t["id"] in q and q[t["id"]].get("rank") is not None]
            machine += jobs.count("machine")
            draft += jobs.count("draft")
            nf, ns = jobs.count("first"), jobs.count("second")
            n_flags = sum(len([f for f in norm_flags(t["flags"])
                               if f.get("kind") not in ("check", "rule", "gemini_only")])
                          for t, j in zip(ts, jobs) if j == "first")
            reserve = bool(rec.get("reserve"))
            if reserve:
                reserve_first += nf
            else:
                first += nf
            second += ns
            done = p["status"] == "skipped" or not (nf or ns)
            pages.append({"id": p["id"], "kind": rec.get("kind"), "reserve": reserve, "tables": len(ts),
                          "first": nf, "second": ns, "flags": n_flags, "done": done, "status": p["status"],
                          "split": split, "machine": jobs.count("machine"), "draft": jobs.count("draft"),
                          "rank": min(ranks) if ranks else None})
        pages.sort(key=lambda r: (r["done"], not r["second"], r["rank"] is None, r["rank"] or 0, r["reserve"],
                                  r["flags"], r["id"]))
        return {"user": user, "first": first, "second": second, "reserve_first": reserve_first, "pages": pages,
                "machine": machine, "draft": draft, "queue": q is not None}

    @app.get("/api/page/{pid}")
    def page(pid: str, user: str = Depends(who)):
        return page_view(pid, user)

    @app.get("/img/page/{pid}")
    def page_img(pid: str, user: str = Depends(who)):
        out = cache / f"{pid}.jpg"
        if not out.exists():
            p = db.page(pid)
            if not p:
                raise HTTPException(404)
            img = cv2.imread(str(local(p["image"])))
            if img is None:
                raise HTTPException(404)
            s = min(1.0, 1600 / img.shape[1])
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return FileResponse(out)

    @app.get("/img/table/{tid}")
    def table_img(tid: str, user: str = Depends(who)):
        t = db.table(tid)
        if not t:
            raise HTTPException(404)
        return FileResponse(str(local(t["crop"])))

    @app.post("/api/preview")
    async def preview(request: Request, user: str = Depends(who)):
        g = (await request.json()).get("grid") or {}
        clean_cells(g)
        if not g.get("cells"):
            return {"html": "", "problems": ["the table has no cells"]}
        h = r3_format.to_html(g)
        return {"html": h, "problems": r3_format.from_html(h)["problems"]}

    @app.post("/api/table/{tid}")
    async def save_table(tid: str, request: Request, user: str = Depends(who)):
        body = await request.json()
        action = body.get("action", "save")
        t = db.table(tid)
        if not t:
            raise HTTPException(404)
        old = json.loads(t["final"]) if t["final"] else {}
        p = db.page(t["page"])
        split = group(t["page"], json.loads(p["rec"]))[2]
        people = r3_export.read_people(people_file)
        q = queue_of()
        job = job_of(t["status"], old, split, user, people, None if q is None else tid in q)
        g = body.get("grid")
        if g is not None:
            g = {k: v for k, v in g.items() if k not in KEPT}
            g.update({k: old[k] for k in KEPT if k in old})
            g["dir"] = "rtl" if g.get("dir") == "rtl" else "ltr"
            g["caption"] = norm_space(str(g.get("caption") or ""))
            g["row_header"], g["totals_row"] = bool(g.get("row_header")), bool(g.get("totals_row"))
            g["styled"] = styled_of(g.get("styled"))
            g["mirror"] = bool(g.get("mirror"))
            clean_cells(g)
            g["edited_by"], g["edited_ts"] = user, time.time()
        if action in ("accept", "confirm"):
            if g is None:
                raise HTTPException(422, {"problems": ["no grid sent"]})
            if user not in people:
                raise HTTPException(403, {"problems": [f"{user} is not in the people file {people_file}"]})
            if action == "confirm":
                if not person_done(t["status"], old, people):
                    raise HTTPException(409, {"problems": ["this table has not been accepted by a person yet"]})
                if old["by"] == user:
                    raise HTTPException(409, {"problems": [f"{user} accepted this table; the second check must be "
                                                           "done by someone else"]})
            bad = problems_of(g, body)
            if bad:
                raise HTTPException(422, {"problems": bad})
            now = time.time()
            if action == "accept":
                for k in ("checked_by", "checked_ts", "check_edits", "check_base"):
                    g.pop(k, None)
                g["by"], g["ts"], g["dir_confirmed_by"] = user, now, user
            else:
                g["check_edits"] = check_edits(g.pop("check_base", None) or snapshot(old), g)
                g["checked_by"], g["checked_ts"] = user, now
            db.set_table(tid, status="reviewed", final=g)
            return {"ok": True, "status": "reviewed", "job": job_of("reviewed", g, split, user, people)}
        if g is not None and job == "second" and "check_base" not in g:
            g["check_base"] = snapshot(old)
        kw = {"status": "skipped" if action == "skip" else t["status"]}
        if g is not None:
            kw["final"] = g
        if action == "skip":
            kw["error"] = f"skipped by {user}: {body.get('reason', '')}"
        db.set_table(tid, **kw)
        return {"ok": True, "status": kw["status"], "job": job_of(kw["status"], g or old, split, user, people,
                                                                   None if q is None else tid in q)}

    def page_prompt() -> str:
        from .common import load_cfg
        return (load_cfg(batch, save=False).get("pagetext") or {}).get("prompt_version") or "p1"

    @app.get("/api/pagetext/{pid}")
    def get_pagetext(pid: str, user: str = Depends(who)):
        from . import r3_pagetext
        if not db.page(pid):
            raise HTTPException(404)
        d = r3_pagetext.draft(db, pid, page_prompt())
        if not d:
            return {"draft": None}
        s = r3_pagetext.saved_text(db, pid)
        q = queue_of() or {}
        ids = [t["id"] for t in db.c.execute("SELECT id FROM tables WHERE page=?", (pid,))]
        return {"draft": d["markdown"], "saved": s, "text": s["markdown"] if s else d["markdown"],
                "tables": {k: v.get("table") for k, v in d["marks"].items() if k.startswith("TABLE ")},
                "queued": any(i in q for i in ids)}

    @app.post("/api/pagetext/{pid}")
    async def save_pagetext(pid: str, request: Request, user: str = Depends(who)):
        from . import r3_pagetext
        if not db.page(pid):
            raise HTTPException(404)
        if user not in r3_export.read_people(people_file):
            raise HTTPException(403, {"problems": [f"{user} is not in the people file {people_file}"]})
        md = str((await request.json()).get("markdown") or "")
        bad = r3_pagetext.save_text(db, pid, md, user, page_prompt())
        if bad:
            raise HTTPException(422, {"problems": bad})
        return {"ok": True, "saved": r3_pagetext.saved_text(db, pid)}

    @app.post("/api/page/{pid}")
    async def save_page(pid: str, request: Request, user: str = Depends(who)):
        body = await request.json()
        review = {"note": body.get("note", ""), "by": user, "ts": time.time()}
        if body.get("action") == "skip":
            db.set_page(pid, status="skipped", review=review)
            for t in db.c.execute("SELECT id FROM tables WHERE page=?", (pid,)):
                db.set_table(t["id"], status="skipped", error=f"page skipped by {user}: {review['note']}")
        else:
            db.set_page(pid, review=review)
        return {"ok": True}

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7871)
    ap.add_argument("--no-login", action="store_true",
                    help="only with --host 127.0.0.1 (reached through an SSH tunnel)")
    ap.add_argument("--reviewer", default="local", help="name saved with every label when there is no login")
    ap.add_argument("--people", default=str(r3_export.PEOPLE))
    a = ap.parse_args()
    if a.no_login and a.host not in ("127.0.0.1", "localhost"):
        raise SystemExit("--no-login is only allowed on 127.0.0.1")
    import uvicorn
    uvicorn.run(make_app(a.batch, a.no_login, a.reviewer, a.people), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
