"""SQLite state for every page:

INGESTED -> DETECTED -> A_DONE -> B_DONE -> ACCEPTED -> WRITTEN -> UPLOADED
A page can move to DROPPED (with a reason) from any processing stage.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

INGESTED, DETECTED, A_DONE, B_DONE, ACCEPTED, WRITTEN, UPLOADED, DROPPED = (
    "INGESTED", "DETECTED", "A_DONE", "B_DONE", "ACCEPTED", "WRITTEN", "UPLOADED", "DROPPED")

SCHEMA = """
CREATE TABLE IF NOT EXISTS pages(
  image_id TEXT PRIMARY KEY, seq INTEGER, source TEXT UNIQUE, path TEXT,
  width INT, height INT, phash TEXT, state TEXT, drop_reason TEXT, drop_detail TEXT,
  n_lines INT, direction TEXT, split TEXT, out_file TEXT, updated_at REAL);
CREATE INDEX IF NOT EXISTS pages_state ON pages(state);
CREATE TABLE IF NOT EXISTS phash_idx(chunk INT, val INT, image_id TEXT);
CREATE INDEX IF NOT EXISTS phash_idx_cv ON phash_idx(chunk, val);
CREATE TABLE IF NOT EXISTS lines(
  image_id TEXT, idx INT, quad TEXT, kind TEXT, para_idx INT, order_idx INT,
  a_text TEXT, b_text TEXT, c_text TEXT, is_text INT, final_text TEXT,
  PRIMARY KEY(image_id, idx));
CREATE TABLE IF NOT EXISTS blocks(
  image_id TEXT, idx INT, bbox TEXT, label TEXT, score REAL, PRIMARY KEY(image_id, idx));
CREATE TABLE IF NOT EXISTS paras(
  image_id TEXT, idx INT, bbox TEXT, label TEXT, PRIMARY KEY(image_id, idx));
CREATE TABLE IF NOT EXISTS files(
  path TEXT PRIMARY KEY, split TEXT, n_pages INT, created REAL, uploaded REAL);
CREATE TABLE IF NOT EXISTS qa(
  image_id TEXT, idx INT, verdict INT, ts REAL, PRIMARY KEY(image_id, idx));
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS duplicates(source TEXT PRIMARY KEY, dup_of TEXT, ts REAL);
"""


class State:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)

    @contextmanager
    def tx(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self.db
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def next_seq(self) -> int:
        r = self.db.execute("SELECT COALESCE(MAX(seq), -1) + 1 FROM pages").fetchone()
        return int(r[0])

    def has_source(self, source: str) -> bool:
        return (self.db.execute("SELECT 1 FROM pages WHERE source=?", (source,)).fetchone() is not None
                or self.db.execute("SELECT 1 FROM duplicates WHERE source=?", (source,)).fetchone() is not None)

    def pages_in(self, state: str, limit: int) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM pages WHERE state=? ORDER BY seq LIMIT ?", (state, limit)).fetchall()

    def set_state(self, image_id: str, state: str, reason: str | None = None,
                  detail: str | None = None, **cols) -> None:
        sets = ["state=?", "drop_reason=?", "drop_detail=?", "updated_at=?"]
        vals: list = [state, reason, detail, time.time()]
        for k, v in cols.items():
            sets.append(f"{k}=?")
            vals.append(v)
        vals.append(image_id)
        self.db.execute(f"UPDATE pages SET {', '.join(sets)} WHERE image_id=?", vals)

    def drop(self, image_id: str, reason: str, detail: str | None = None) -> None:
        self.set_state(image_id, DROPPED, reason, detail)

    def lines(self, image_id: str) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM lines WHERE image_id=? ORDER BY idx", (image_id,)).fetchall()

    def blocks(self, image_id: str) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM blocks WHERE image_id=? ORDER BY idx", (image_id,)).fetchall()

    def paras(self, image_id: str) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM paras WHERE image_id=? ORDER BY idx", (image_id,)).fetchall()

    def counts(self) -> dict:
        out = {r[0]: r[1] for r in self.db.execute(
            "SELECT state, COUNT(*) FROM pages GROUP BY state")}
        out["_drops"] = {r[0]: r[1] for r in self.db.execute(
            "SELECT drop_reason, COUNT(*) FROM pages WHERE state='DROPPED' GROUP BY drop_reason")}
        out["_duplicates"] = self.db.execute("SELECT COUNT(*) FROM duplicates").fetchone()[0]
        return out

    def get_meta(self, key: str):
        r = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(r[0]) if r else None

    def set_meta(self, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, json.dumps(value)))
