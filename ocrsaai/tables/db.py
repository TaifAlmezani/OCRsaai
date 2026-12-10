"""State of a batch: one row per page and per table, and one row per source result (a model's reading,
a PDF grid, a check). Every step writes its result here before moving on, so a crash or a re-run carries on
from the last finished table, and a step can be redone alone after a rule changes.

Table status: new -> read -> voted -> (auto_ok | needs_review) -> reviewed -> exported, or failed / skipped.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (id TEXT PRIMARY KEY, rec TEXT, status TEXT, error TEXT, image TEXT, size TEXT,
  review TEXT, updated REAL);
CREATE TABLE IF NOT EXISTS tables (id TEXT PRIMARY KEY, page TEXT, k INTEGER, box TEXT, crop TEXT, scale REAL,
  rotation INTEGER DEFAULT 0, status TEXT DEFAULT 'new', flags TEXT, final TEXT, error TEXT, updated REAL);
CREATE TABLE IF NOT EXISTS results (tbl TEXT, source TEXT, ok INTEGER, data TEXT, error TEXT, usd REAL DEFAULT 0,
  seconds REAL, updated REAL, PRIMARY KEY (tbl, source));
"""


class DB:
    def __init__(self, path: Path):
        self.c = sqlite3.connect(str(path), timeout=60, check_same_thread=False)
        self.c.row_factory = sqlite3.Row
        self.c.execute("PRAGMA journal_mode=WAL")
        self.c.executescript(SCHEMA)

    def add_page(self, rec: dict, status: str, image: str = "", size=None, error: str = "") -> None:
        self.c.execute("INSERT INTO pages (id, rec, status, error, image, size, updated) VALUES (?,?,?,?,?,?,?) "
                       "ON CONFLICT(id) DO UPDATE SET rec=excluded.rec, image=excluded.image, size=excluded.size",
                       (rec["id"], json.dumps(rec, ensure_ascii=False), status, error, image, json.dumps(size),
                        time.time()))
        self.c.commit()

    def add_table(self, tid: str, page: str, k: int, box, crop: str, scale: float) -> None:
        self.c.execute("INSERT INTO tables (id, page, k, box, crop, scale, updated) VALUES (?,?,?,?,?,?,?) "
                       "ON CONFLICT(id) DO UPDATE SET box=excluded.box, crop=excluded.crop, scale=excluded.scale",
                       (tid, page, k, json.dumps(box), crop, scale, time.time()))
        self.c.commit()

    def tables(self, status: str | None = None) -> list[sqlite3.Row]:
        q = "SELECT * FROM tables" + (" WHERE status=?" if status else "") + " ORDER BY id"
        return list(self.c.execute(q, (status,) if status else ()))

    def table(self, tid: str) -> sqlite3.Row:
        return self.c.execute("SELECT * FROM tables WHERE id=?", (tid,)).fetchone()

    def page(self, pid: str) -> sqlite3.Row:
        return self.c.execute("SELECT * FROM pages WHERE id=?", (pid,)).fetchone()

    def pages(self) -> list[sqlite3.Row]:
        return list(self.c.execute("SELECT * FROM pages ORDER BY id"))

    def set_table(self, tid: str, **kw) -> None:
        for k, v in kw.items():
            if isinstance(v, (dict, list)):
                kw[k] = json.dumps(v, ensure_ascii=False)
        cols = ", ".join(f"{k}=?" for k in kw)
        self.c.execute(f"UPDATE tables SET {cols}, updated=? WHERE id=?", (*kw.values(), time.time(), tid))
        self.c.commit()

    def set_page(self, pid: str, **kw) -> None:
        for k, v in kw.items():
            if isinstance(v, (dict, list)):
                kw[k] = json.dumps(v, ensure_ascii=False)
        cols = ", ".join(f"{k}=?" for k in kw)
        self.c.execute(f"UPDATE pages SET {cols}, updated=? WHERE id=?", (*kw.values(), time.time(), pid))
        self.c.commit()

    def put(self, tid: str, source: str, ok: bool, data=None, error: str = "", usd: float = 0.0,
            seconds: float = 0.0) -> None:
        self.c.execute("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?)",
                       (tid, source, int(ok), json.dumps(data, ensure_ascii=False), error, usd, seconds, time.time()))
        self.c.commit()

    def get(self, tid: str, source: str) -> dict | None:
        r = self.c.execute("SELECT * FROM results WHERE tbl=? AND source=?", (tid, source)).fetchone()
        if not r:
            return None
        return {"ok": bool(r["ok"]), "data": json.loads(r["data"]) if r["data"] else None, "error": r["error"],
                "usd": r["usd"], "seconds": r["seconds"]}

    def move(self, tid: str, source: str, to: str) -> None:
        self.c.execute("UPDATE results SET source=? WHERE tbl=? AND source=?", (to, tid, source))
        self.c.commit()

    def done(self, tid: str, source: str) -> bool:
        r = self.get(tid, source)
        return bool(r and r["ok"])

    def cost(self, prefix: str = "") -> float:
        return self.c.execute("SELECT COALESCE(SUM(usd),0) FROM results WHERE source LIKE ?",
                              (prefix + "%",)).fetchone()[0]
