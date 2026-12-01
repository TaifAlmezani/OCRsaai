"""Review page for a batch: one screen per page, the scan with its table boxes on the left, the table already
filled in on the right. Only doubtful cells are coloured; a flagged cell offers each reader's version as a
button. Everything is saved on every change.

  ./tables.sh batch2 review --no-login --reviewer T [--port 7870]

From the MacBook:  ssh -L 7870:127.0.0.1:7870 wakeb   then open http://127.0.0.1:7870
Login: REVIEW_USERS in .env ("name:password,..."); every save records who made it.
Saved labels: tables.final (grid JSON) + status reviewed / skipped; pages.review (page-level notes).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import secrets
import time
from pathlib import Path

import cv2
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from .common import batch_dir, local
from .db import DB

UI = Path(__file__).with_name("review_ui.html")
security = HTTPBasic(auto_error=False)


def norm_flags(raw: str | None) -> list[dict]:
    """Flags as objects; the structure step stores plain strings."""
    out = []
    for f in json.loads(raw or "[]"):
        out.append(f if isinstance(f, dict) else {"kind": "structure", "note": str(f)})
    return out


def make_app(batch: str, no_login: bool = False, reviewer: str = "local") -> FastAPI:
    bd = batch_dir(batch)
    db = DB(bd / "tables.db")
    cache = bd / "review" / "img"
    cache.mkdir(parents=True, exist_ok=True)
    users = {} if no_login else dict(u.split(":", 1) for u in os.environ.get("REVIEW_USERS", "").split(",") if ":" in u)
    app = FastAPI()

    def who(cred: HTTPBasicCredentials | None = Depends(security)) -> str:
        if not users:
            return reviewer
        if cred and cred.username in users and secrets.compare_digest(cred.password, users[cred.username]):
            return cred.username
        raise HTTPException(401, headers={"WWW-Authenticate": "Basic"})

    def page_view(pid: str) -> dict:
        p = db.page(pid)
        rec = json.loads(p["rec"])
        size = json.loads(p["size"] or "null") or [0, 0]
        tabs = []
        for t in db.c.execute("SELECT * FROM tables WHERE page=? ORDER BY k", (pid,)):
            d = (db.get(t["id"], "decided") or {}).get("data") or {}
            final = json.loads(t["final"]) if t["final"] else None
            tabs.append({"id": t["id"], "k": t["k"], "box": json.loads(t["box"]), "scale": t["scale"],
                         "rotation": t["rotation"], "status": t["status"], "grid": final or d.get("grid"),
                         "flags": norm_flags(t["flags"]), "clean": d.get("clean", False),
                         "dir": (final or {}).get("dir", d.get("dir")), "error": t["error"]})
        return {"id": pid, "kind": rec.get("kind"), "reason": rec.get("reason"), "source": rec.get("source"),
                "size": size, "status": p["status"], "review": json.loads(p["review"] or "null"),
                "reserve": bool(rec.get("reserve")), "tables": tabs}

    @app.get("/", response_class=HTMLResponse)
    def index(user: str = Depends(who)):
        return UI.read_text()

    @app.get("/api/queue")
    def queue(user: str = Depends(who)):
        out = []
        for p in db.pages():
            rec = json.loads(p["rec"])
            ts = list(db.c.execute("SELECT id, status, flags FROM tables WHERE page=?", (p["id"],)))
            n_flags = sum(len([f for f in norm_flags(t["flags"]) if f.get("kind") not in ("check", "rule", "gemini_only")])
                          for t in ts if t["status"] not in ("auto_ok", "not_table", "skipped"))
            done = all(t["status"] in ("reviewed", "skipped", "auto_ok", "not_table") for t in ts) or p["status"] == "skipped"
            out.append({"id": p["id"], "kind": rec.get("kind"), "reserve": bool(rec.get("reserve")),
                        "tables": len(ts), "flags": n_flags, "done": done, "status": p["status"]})
        out.sort(key=lambda r: (r["reserve"], r["done"], r["flags"], r["id"]))
        return out

    @app.get("/api/page/{pid}")
    def page(pid: str, user: str = Depends(who)):
        return page_view(pid)

    @app.get("/img/page/{pid}")
    def page_img(pid: str, user: str = Depends(who)):
        out = cache / f"{pid}.jpg"
        if not out.exists():
            p = db.page(pid)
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

    @app.post("/api/table/{tid}")
    async def save_table(tid: str, request: Request, user: str = Depends(who)):
        body = await request.json()
        action = body.get("action", "save")
        t = db.table(tid)
        if not t:
            raise HTTPException(404)
        final = body.get("grid")
        if final is not None:
            final["dir"] = body.get("dir")
            final["by"], final["ts"] = user, time.time()
        status = {"accept": "reviewed", "skip": "skipped"}.get(action, t["status"])
        kw = {"status": status}
        if final is not None:
            kw["final"] = final
        if action == "skip":
            kw["error"] = f"skipped by {user}: {body.get('reason', '')}"
        db.set_table(tid, **kw)
        return {"ok": True, "status": status}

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
    ap.add_argument("--port", type=int, default=7870)
    ap.add_argument("--no-login", action="store_true", help="only with --host 127.0.0.1 (reached through an SSH tunnel)")
    ap.add_argument("--reviewer", default="local", help="name saved with every label when there is no login")
    a = ap.parse_args()
    if a.no_login and a.host not in ("127.0.0.1", "localhost"):
        raise SystemExit("--no-login is only allowed on 127.0.0.1")
    import uvicorn
    uvicorn.run(make_app(a.batch, a.no_login, a.reviewer), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
