"""Draft of the page text outside the tables for R3 full-page rows (DATA_REQUEST v6.2, 1.1): Gemini reads the page
image with every table and figure painted out and writes the rest of the page as Markdown, with one mark per table
and per figure in its place. A person checks the draft later; nothing here is a label on its own.

  python -m ocrsaai.tables.r3_pagetext <batch> [--only <page id> ...] [--limit N] [--max-cost USD]
                                               [--dry-run [--out DIR]] [--set pagetext.max_tokens=8000]

Switch: pagetext.enabled (default false, so batch 1 and 2 never run it). With it off the step stops before it
opens the batch database or writes anything. The settings are DEFAULTS below, overridden by a pagetext section in
tables.yaml or the batch config.yaml; the model and route are the table step's (gemini.model, gemini.effort,
OpenRouter through gemini.Caller with its retries for network errors, 429 and 5xx).

Which pages: a page is drafted when it has at least one table, no table of it is skipped, and every table that is
not a "not_table" has a good Gemini reading or a saved final grid. Other pages are left out and counted by reason
(T, 9 Dec: a page with a table no reader could read is left out). A table Gemini called not a table (a chart the
layout model took for a table) is painted as a figure.

The painted image: the page image (pages.image) with each table's layout box (pages.jsonl tables_layout, in the
order crops.py numbers the tables, so TABLE k+1 is table _t<k>) and each figure box painted light grey with a black
frame and its mark written in the middle: [[TABLE 1]], [[FIGURE 1]]. Boxes grow by pagetext.pad_px. Figures are
the layout boxes of pagetext.figure_classes (chart, image, seal) with score >= 0.5 from
mining/<source>/layout.jsonl, minus boxes that lie mostly (over half their area) inside a table box, plus the
not_table tables; they are numbered top to bottom, then right to left, as tables are. The image is scaled to at
most pagetext.max_side pixels on the long side and sent as PNG.

Answer cap: pagetext.tokens_base + text_chars / pagetext.chars_per_token (text_chars of the layout row: the whole
text layer of the page, tables included, so it is an upper bound), kept between pagetext.min_tokens and
pagetext.max_tokens; a page with no text layer gets max_tokens.

Checks on an answer (validate): a ``` fence around the whole answer is taken off; every mark of the page appears
exactly once, alone on its line, and no other mark; no table (no <table>, <tr>, <td>, <th> tags, no Markdown table
of | lines with a --- line); no HTML tag other than figure tags, and every figure tag matches
<img src="images/bbox_X0_Y0_X1_Y1.jpg" /> with 0 <= X0 < X1 <= 1000 and 0 <= Y0 < Y1 <= 1000 (r3_check.figure_ok);
not cut at the cap (finish "length"); no character loop (gemini.char_loop with pagetext.char_loop_run); no 4 equal
non-empty lines in a row (grid.repeated_rows on the lines); not empty. Table marks in another order than the table
numbers are a warning (table_order), not a failure: the numbers are top to bottom then right to left, which is not
the reading order of a page with columns, and the person sets the order in review.

Retry: an answer that fails a check is read once more with PROMPT_RETRY added (it names what failed). A second
failure is final for that prompt version; a re-run calls no page that has a good draft or two failed answers with
the current prompt. A call that brought no answer (budget stop, cost cap, network) stores nothing and is tried
again by the next run.

Money: every answer stores its cost (usage.cost of OpenRouter, or the token count at pagetext.usd_per_mtok_in and
usd_per_mtok_out when larger). The batch hard stop gemini.budget_usd counts the table calls, the judge and these
calls together (gemini.Budget plus this table; note gemini.Budget alone does not count page-text calls).
--max-cost is a hard stop for this run: a call starts only when the cost of this run so far, plus the worst case of
every call already in flight, plus the worst case of this call (pagetext.prompt_tokens_worst prompt tokens and the
answer cap, at the prices above) stays at or below it. A call that does not fit waits for the calls in flight; one
that does not fit with none in flight stops the run, and no later call starts. A paid run must be given --max-cost.
--limit N takes the first N pages to call (ids in order). pagetext.concurrency pages are worked on at a time.

--dry-run makes no call and writes nothing to the batch database (it opens it read-only): for each page to call it
writes <page>.png (the exact image bytes that would be sent), <page>.json (the exact request body with the image
data URL replaced by a note naming the png, the endpoint, the headers without the key, the marks and the worst-case
cost), and summary.json, in --out (default <batch>/pagetext_dry).

Storage, table pagetext in tables.db (new; the other tables are not changed): one row per answer, primary key
(page, prompt, attempt). Columns: ok, error (the failed checks joined by "; "), markdown (the cleaned answer, also
when it failed), raw (the answer as received), marks (JSON: {"size": [W, H] of the page image, "TABLE 1": {"table":
id, "box": page pixels}, "FIGURE 1": {"box": page pixels, "box1000": [x0, y0, x1, y1], "from": "layout:chart" or
"not_table:<id>"}}), warnings (JSON list), finish, max_tokens, prompt_tokens, completion_tokens, usd, seconds, usage
(JSON), model, effort, updated. draft(db, page) gives the latest good row of the current prompt.

Text a person saved, table pagetext_final in tables.db (new; made by the first save, so a database without it reads
as "nothing saved"; the pagetext rows are never changed): one row per page with markdown (the text outside the
tables, with the same [[TABLE n]] and [[FIGURE n]] marks as the draft it was edited from), prompt and attempt of that
draft, by (the person's name), ts, and history (JSON list of the earlier saves, {markdown, by, ts}). save_text checks
the text with validate (every mark of the draft once and alone on its line, no table, no other HTML, figure tags of
the pattern, no character loop, no 4 equal lines) and stores it only when nothing fails; saved_text gives the row.

join(markdown, marks, grids) writes the page as delivered: each [[TABLE n]] line becomes
r3_format.to_html(r3_format.delivered(grid)), each [[FIGURE n]] line the figure tag of its box1000; every other line
gets r3_format.deliver_text (tatweel next to a letter dropped, percent number first; figure tags kept as they
are); blocks are set apart by one blank line, runs of blank lines become one. A table mark without a grid raises
ValueError. page_markdown(db, page) does this with the text a person saved when there is one, else the draft, and the
final grids the review page saved (tables.final), or with the Gemini grids when drafts=True.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import math
import os
import re
import sqlite3
import time
from pathlib import Path

import cv2

from . import common, gemini, grid, r3_format
from .common import add_cfg_args, batch_dir, load_cfg, local, to_data_rel
from .db import DB
from .r3_check import figure_ok

log = logging.getLogger("pagetext")

DEFAULTS = {"enabled": False, "prompt_version": "p1", "concurrency": 4, "max_side": 2560, "pad_px": 4,
            "figure_classes": ["chart", "image", "seal"], "min_tokens": 2000, "max_tokens": 8000, "tokens_base": 1000,
            "chars_per_token": 2.0, "char_loop_run": 40, "prompt_tokens_worst": 3000, "usd_per_mtok_in": 2.0,
            "usd_per_mtok_out": 12.0}

PROMPT_P1 = """Write all the text printed on this page image as Markdown, for OCR training labels. Output only the Markdown.

Some parts of the page are covered by grey boxes, each marked with a name such as [[TABLE 1]] or [[FIGURE 1]]. They hide tables and figures that are labelled elsewhere.

Rules:
1. Write the name of every grey box exactly once, alone on its own line, at the place of the box in the reading order, as written in the box: [[TABLE 1]], [[FIGURE 2]]. Write nothing that is inside a grey box.
2. Follow the page's own reading order. On an Arabic page with columns, read the right column from top to bottom first, then the next column to its left. A title or line that runs across the columns comes where it stands.
3. Write every printed line on its own line, in printed order, also inside a paragraph. Never join two printed lines into one and never split one printed line. Put one blank line between blocks: a paragraph, a heading, a caption or note, a list, a grey box name.
4. Keep the page header, running title, page number, footnotes and footer in their places: the header first, the footer last. Never add a page number or any text that is not printed.
5. Copy every letter, digit and punctuation mark exactly as printed: the same digits (Arabic-Indic ٠١٢٣ or Latin 0123), the same separators and signs (، ؛ ؟ ٫ ٬ , . % ( ) - /), harakat only where printed, and أ إ آ ا ء ؤ ئ, ى or ي, ة or ه exactly as printed. Do not correct spelling, translate, normalise or complete words. Write text in logical (typed) order, not visual order.
6. A word printed stretched with tatweel (ـ) is written without the tatweel. Dot or dash leaders are written as three characters.
7. A heading may start with # (## for a smaller heading). A list item keeps its printed bullet or number. Do not mark bold or italic. A formula is written in LaTeX: $...$ inside a line, $$...$$ on its own line.
8. A figure without a grey box (a photo, map, chart, diagram, logo or stamp) is written as <img src="images/bbox_X0_Y0_X1_Y1.jpg" /> alone on its own line at its place. X0 Y0 X1 Y1 are whole numbers from 0 to 1000: its left, top, right and bottom edges as thousandths of the page width and height. Never write text that is inside a figure. A caption printed outside a figure is normal text.
9. Text you cannot read is written [غير مقروء]. Never guess. Leave out handwritten signatures and any text of a facing page that shows at the edge.
10. Write no table: no HTML table tags and no Markdown table with | columns. Every table is already a grey box. No other HTML, no code fences, no explanation.
11. If the page has no text outside the grey boxes, output only the box names."""
PROMPT_RETRY = "\n\nAn earlier answer for this page was rejected because: {why}. Write the page again and follow every rule."
PROMPTS = {"p1": PROMPT_P1}

MARK = re.compile(r"\[\[(TABLE|FIGURE) (\d+)\]\]")
TABLE_TAG = re.compile(r"</?(table|thead|tbody|tr|td|th|caption)\b", re.I)
HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
PIPE_ROW = re.compile(r"^\s*\|.*\|\s*$")
PIPE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n(.*?)\n\s*```\s*$", re.S)

SCHEMA = """
CREATE TABLE IF NOT EXISTS pagetext (page TEXT, prompt TEXT, attempt INTEGER, ok INTEGER, error TEXT, markdown TEXT,
  raw TEXT, marks TEXT, warnings TEXT, finish TEXT, max_tokens INTEGER, prompt_tokens INTEGER,
  completion_tokens INTEGER, usd REAL DEFAULT 0, seconds REAL, usage TEXT, model TEXT, effort TEXT, updated REAL,
  PRIMARY KEY (page, prompt, attempt));
"""
FINAL_SCHEMA = """
CREATE TABLE IF NOT EXISTS pagetext_final (page TEXT PRIMARY KEY, markdown TEXT, prompt TEXT, attempt INTEGER,
  by TEXT, ts REAL, history TEXT);
"""


def settings(cfg: dict) -> dict:
    return {**DEFAULTS, **(cfg.get("pagetext") or {})}


def ensure_table(db: DB) -> None:
    db.c.executescript(SCHEMA)


def has_table(db: DB) -> bool:
    return bool(db.c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pagetext'").fetchone())


def rows_of(db: DB, page: str, prompt: str) -> list[sqlite3.Row]:
    if not has_table(db):
        return []
    return list(db.c.execute("SELECT * FROM pagetext WHERE page=? AND prompt=? ORDER BY attempt", (page, prompt)))


def draft(db: DB, page: str, prompt: str = DEFAULTS["prompt_version"]) -> dict | None:
    """The latest good draft of a page: {markdown, marks, warnings, attempt}, else None."""
    good = [r for r in rows_of(db, page, prompt) if r["ok"]]
    if not good:
        return None
    r = good[-1]
    return {"markdown": r["markdown"], "marks": json.loads(r["marks"]), "warnings": json.loads(r["warnings"] or "[]"),
            "attempt": r["attempt"]}


def saved_text(db: DB, page: str) -> dict | None:
    """The text a person saved for a page: {markdown, prompt, attempt, by, ts}, else None."""
    if not db.c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pagetext_final'").fetchone():
        return None
    r = db.c.execute("SELECT * FROM pagetext_final WHERE page=?", (page,)).fetchone()
    return {k: r[k] for k in ("markdown", "prompt", "attempt", "by", "ts")} if r else None


def save_text(db: DB, page: str, markdown: str, by: str, prompt: str = DEFAULTS["prompt_version"],
              char_loop_run: int = DEFAULTS["char_loop_run"]) -> list[str]:
    """Stores a person's page text when it passes the checks; returns the failed checks (empty when saved)."""
    d = draft(db, page, prompt)
    if not d:
        return [f"{page} has no good page-text draft"]
    md, bad, _ = validate(markdown, None, d["marks"], char_loop_run)
    if bad:
        return bad
    old = saved_text(db, page)
    history = []
    if old:
        r = db.c.execute("SELECT history FROM pagetext_final WHERE page=?", (page,)).fetchone()
        history = json.loads(r["history"] or "[]") + [{k: old[k] for k in ("markdown", "by", "ts")}]
    db.c.executescript(FINAL_SCHEMA)
    db.c.execute("INSERT OR REPLACE INTO pagetext_final VALUES (?,?,?,?,?,?,?)",
                 (page, md, prompt, d["attempt"], by, time.time(), json.dumps(history, ensure_ascii=False)))
    db.c.commit()
    return []


def spent(db: DB) -> float:
    if not has_table(db):
        return 0.0
    return db.c.execute("SELECT COALESCE(SUM(usd),0) FROM pagetext").fetchone()[0]


def layout_boxes(tables_layout: list) -> list:
    return sorted(tables_layout, key=lambda b: (round(b[1] / 40), -b[2]))


def reading_key(box) -> tuple:
    return (round(box[1] / 40), -box[2])


def inside_share(a, b) -> float:
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])) / area


def read_layout(recs: list[dict]) -> dict[tuple, dict]:
    """Layout rows of the given pages, by (data-relative pdf, page)."""
    want: dict[str, set] = {}
    for r in recs:
        want.setdefault(r["source"], set()).add((to_data_rel(r["pdf"]), r["page"]))
    out = {}
    for src, keys in want.items():
        p = common.SOURCES[src] / "layout.jsonl"
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            L = json.loads(line)
            k = (to_data_rel(L["pdf"]), L["page"])
            if k in keys:
                out[k] = L
    return out


def to1000(box, W: int, H: int) -> list[int]:
    x0, y0 = max(0, math.floor(box[0] * 1000 / W)), max(0, math.floor(box[1] * 1000 / H))
    x1, y1 = min(1000, math.ceil(box[2] * 1000 / W)), min(1000, math.ceil(box[3] * 1000 / H))
    return [x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)]


def page_plan(db: DB, prow: sqlite3.Row, tabs: list[sqlite3.Row], layout: dict, pc: dict) -> dict:
    """{"page", "image", "size", "marks", "text_chars", "why_out"}: why_out is the reason the page is left out."""
    rec = json.loads(prow["rec"])
    plan = {"page": prow["id"], "image": prow["image"], "why_out": None}
    if not tabs:
        plan["why_out"] = "no table"
        return plan
    for t in tabs:
        if t["status"] == "skipped":
            plan["why_out"] = "a table is skipped"
            return plan
        if t["status"] != "not_table" and not t["final"] and not db.done(t["id"], "gemini"):
            plan["why_out"] = "a table has no reading"
            return plan
    if not prow["image"] or not local(prow["image"]).exists():
        plan["why_out"] = "page image missing"
        return plan
    W, H = json.loads(prow["size"]) if prow["size"] else (None, None)
    if not W:
        img = cv2.imread(str(local(prow["image"])))
        H, W = img.shape[:2]
    lw, lh = rec["layout_wh"]
    sx, sy = W / lw, H / lh
    boxes = layout_boxes(rec.get("tables_layout") or [])
    by_k = {t["k"]: t for t in tabs}
    if len(boxes) != len(tabs) or set(by_k) != set(range(len(boxes))):
        plan["why_out"] = "tables do not match the layout boxes"
        return plan
    pad = pc["pad_px"]

    def scaled(b):
        return [max(0, b[0] * sx - pad), max(0, b[1] * sy - pad), min(W, b[2] * sx + pad), min(H, b[3] * sy + pad)]

    marks: dict = {"size": [W, H]}
    figures = []
    n = 0
    table_boxes = []
    for k, b in enumerate(boxes):
        t = by_k[k]
        box = [round(v, 1) for v in scaled(b)]
        table_boxes.append(box)
        if t["status"] == "not_table":
            figures.append((box, f"not_table:{t['id']}"))
        else:
            n += 1
            marks[f"TABLE {n}"] = {"table": t["id"], "box": box}
    L = layout.get((to_data_rel(rec["pdf"]), rec["page"]))
    warnings = []
    if L is None:
        warnings.append("no layout row: figures not painted")
    else:
        for cls, score, *b in L.get("boxes", []):
            if cls not in pc["figure_classes"] or score < 0.5:
                continue
            box = [round(v, 1) for v in scaled(b)]
            if any(inside_share(box, tb) > 0.5 for tb in table_boxes):
                continue
            if any(inside_share(box, f[0]) > 0.5 for f in figures):
                continue
            figures.append((box, f"layout:{cls}"))
    if not n:
        plan["why_out"] = "no table left (all not_table)"
        return plan
    for j, (box, src) in enumerate(sorted(figures, key=lambda f: reading_key(f[0])), 1):
        marks[f"FIGURE {j}"] = {"box": box, "box1000": to1000(box, W, H), "from": src}
    plan.update(size=[W, H], marks=marks, warnings=warnings, text_chars=(L or {}).get("text_chars", 0) or 0)
    return plan


def answer_cap(plan: dict, pc: dict) -> int:
    if not plan.get("text_chars"):
        return pc["max_tokens"]
    return int(min(pc["max_tokens"], max(pc["min_tokens"], pc["tokens_base"] + plan["text_chars"] / pc["chars_per_token"])))


def worst_usd(cap: int, pc: dict) -> float:
    return (pc["prompt_tokens_worst"] * pc["usd_per_mtok_in"] + cap * pc["usd_per_mtok_out"]) / 1e6


def painted(plan: dict, pc: dict):
    """The page image with every mark's box painted and named, scaled to max_side."""
    img = cv2.imread(str(local(plan["image"])))
    H, W = img.shape[:2]
    for name, m in plan["marks"].items():
        if name == "size":
            continue
        x0, y0, x1, y1 = (int(round(v)) for v in m["box"])
        cv2.rectangle(img, (x0, y0), (x1, y1), (225, 225, 225), -1)
        th = max(2, int(round(max(W, H) / 800)))
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 0), th)
        label = f"[[{name}]]"
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        scale = max(0.6, min(4.0, 0.8 * (x1 - x0) / tw, 0.5 * (y1 - y0) / tht))
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, int(scale * 2)))
        org = (int((x0 + x1 - tw) / 2), int((y0 + y1 + tht) / 2))
        cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), max(1, int(scale * 2)), cv2.LINE_AA)
    s = min(1.0, pc["max_side"] / max(H, W))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def png_bytes(img) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def clean(text: str) -> str:
    t = (text or "").strip()
    m = FENCE.match(t)
    return (m.group(1) if m else t).strip()


def validate(text: str, finish: str | None, marks: dict, char_loop_run: int) -> tuple[str, list[str], list[str]]:
    """(cleaned markdown, failed checks, warnings)."""
    md = clean(text)
    bad, warn = [], []
    if not md:
        return md, ["empty answer"], warn
    want = [k for k in marks if k != "size"]
    seen: dict[str, int] = {}
    order = []
    for line in md.splitlines():
        found = MARK.findall(line)
        for kind, n in found:
            name = f"{kind} {n}"
            seen[name] = seen.get(name, 0) + 1
            if kind == "TABLE":
                order.append(int(n))
        if found and (len(found) > 1 or line.strip() != f"[[{found[0][0]} {found[0][1]}]]"):
            bad.append(f"mark not alone on its line: {line.strip()[:80]}")
    for name in want:
        if seen.get(name, 0) == 0:
            bad.append(f"[[{name}]] missing")
        elif seen[name] > 1:
            bad.append(f"[[{name}]] written {seen[name]} times")
    for name in seen:
        if name not in want:
            bad.append(f"[[{name}]] is not on the page")
    if order != sorted(order) and not any("TABLE" in b for b in bad):
        warn.append("table_order")
    if TABLE_TAG.search(md):
        bad.append("table HTML written")
    lines = md.splitlines()
    if any(PIPE_RULE.match(a) and PIPE_ROW.match(b) for a, b in zip(lines, lines[1:])) or \
            any(PIPE_ROW.match(a) and PIPE_RULE.match(b) for a, b in zip(lines, lines[1:])):
        bad.append("Markdown table written")
    other = [m.group(0) for m in HTML_TAG.finditer(md) if not m.group(0).lower().startswith("<img")
             and not TABLE_TAG.match(m.group(0))]
    if other:
        bad.append(f"HTML tag {other[0][:40]}")
    if "<img" in md and not figure_ok(md):
        bad.append("figure tag does not match the pattern or its box is outside 0-1000")
    if finish == "length":
        bad.append("cut at the token cap")
    run = gemini.char_loop(md, None, char_loop_run)
    if run:
        bad.append(f"character loop: {run['char']!r} x {run['run']}")
    body = [ln.strip() for ln in lines if ln.strip()]
    if grid.repeated_rows({"cells": [{"r": i, "text": ln} for i, ln in enumerate(body)]}):
        bad.append("4 equal lines in a row")
    return md, bad, warn


class CostCap:
    """Hard stop for one run: spent so far plus the worst case of the calls in flight and of the next call. A call
    that does not fit while others are in flight waits for them; one that does not fit with none in flight stops
    the run."""

    def __init__(self, limit: float | None):
        self.limit = math.inf if limit is None else limit
        self.spent = self.reserved = 0.0
        self.stopped = False
        self.cond = asyncio.Condition()

    def fits(self, worst: float) -> bool:
        return self.spent + self.reserved + worst <= self.limit + 1e-12

    async def reserve(self, worst: float) -> bool:
        async with self.cond:
            while not self.stopped and not self.fits(worst) and self.reserved > 1e-12:
                await self.cond.wait()
            if self.stopped or not self.fits(worst):
                self.stopped = True
                return False
            self.reserved += worst
            return True

    async def settle(self, worst: float, usd: float) -> None:
        async with self.cond:
            self.reserved -= worst
            self.spent += usd
            self.cond.notify_all()


class PageBudget(gemini.Budget):
    """The batch hard stop over every OpenRouter call: gemini.Budget plus the page-text calls."""

    def __init__(self, db: DB, limit: float):
        super().__init__(db, limit)
        self.spent += spent(db)


def cost_of(a: dict, pc: dict) -> float:
    u = a.get("usage") or {}
    by_tokens = ((u.get("prompt_tokens") or 0) * pc["usd_per_mtok_in"]
                 + (u.get("completion_tokens") or 0) * pc["usd_per_mtok_out"]) / 1e6
    return max(float(a.get("usd") or 0), by_tokens)


def store(db: DB, plan: dict, pv: str, attempt: int, a: dict, md: str, bad: list, warn: list, cap: int,
          usd: float, seconds: float, caller_cfg: dict) -> None:
    u = a.get("usage") or {}
    db.c.execute("INSERT OR REPLACE INTO pagetext VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                 (plan["page"], pv, attempt, int(not bad), "; ".join(bad), md, a.get("text") or "",
                  json.dumps(plan["marks"], ensure_ascii=False), json.dumps(plan["warnings"] + warn),
                  a.get("finish"), cap, u.get("prompt_tokens"), u.get("completion_tokens"), usd, seconds,
                  json.dumps(u, ensure_ascii=False), caller_cfg["model"], caller_cfg["effort"], time.time()))
    db.c.commit()


async def draft_page(caller, db: DB, plan: dict, pc: dict, pv: str, cap_run: CostCap) -> str:
    """Calls for one page until a good draft or two failed answers. Returns ok, failed, or why no call was made."""
    done = rows_of(db, plan["page"], pv)
    attempt = len(done) + 1
    why = done[-1]["error"] if done else ""
    cap = answer_cap(plan, pc)
    worst = worst_usd(cap, pc)
    url = None
    while attempt <= 2:
        if not await cap_run.reserve(worst):
            return "cost_cap"
        if url is None:
            url = "data:image/png;base64," + base64.b64encode(png_bytes(painted(plan, pc))).decode()
        text = PROMPTS[pv] + (PROMPT_RETRY.format(why=why) if attempt > 1 else "")
        t0 = time.time()
        a = await caller.ask(text, url, max_tokens=cap)
        usd = cost_of(a, pc) if "error" not in a else float(a.get("usd") or 0)
        await cap_run.settle(worst, usd)
        if "error" in a:
            log.warning("%s: no answer (%s)", plan["page"], a["error"])
            return a["error"].split(":")[0]
        md, bad, warn = validate(a["text"], a.get("finish"), plan["marks"], pc["char_loop_run"])
        store(db, plan, pv, attempt, a, md, bad, warn, cap, usd, time.time() - t0, caller.cfg)
        if not bad:
            return "ok"
        log.info("%s attempt %d failed: %s", plan["page"], attempt, "; ".join(bad))
        why = "; ".join(bad)
        attempt += 1
    return "failed"


def to_call(db: DB, plans: list[dict], pv: str) -> list[dict]:
    out = []
    for p in plans:
        rows = rows_of(db, p["page"], pv)
        if any(r["ok"] for r in rows) or len(rows) >= 2:
            continue
        out.append(p)
    return out


def plans_of(db: DB, pc: dict, only: list[str]) -> list[dict]:
    prows = [p for p in db.pages() if not only or p["id"] in only]
    layout = read_layout([json.loads(p["rec"]) for p in prows])
    by_page: dict[str, list] = {}
    for t in db.tables():
        by_page.setdefault(t["page"], []).append(t)
    return [page_plan(db, p, by_page.get(p["id"], []), layout, pc) for p in prows]


def dry_run(plans: list[dict], pc: dict, gcfg: dict, pv: str, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    total = 0.0
    pages = []
    for p in plans:
        data = png_bytes(painted(p, pc))
        (out / f"{p['page']}.png").write_bytes(data)
        cap = answer_cap(p, pc)
        body = gemini.request_body(gcfg, PROMPTS[pv], f"<data:image/png;base64 of {p['page']}.png, {len(data)} bytes>",
                                   cap)
        w = worst_usd(cap, pc)
        total += w
        req = {"url": "https://openrouter.ai/api/v1/chat/completions",
               "headers": {"Authorization": "Bearer <OPENROUTER_API_KEY, not written>", "X-Title": "ocrsaai-pagetext"},
               "body": body, "marks": p["marks"], "warnings": p["warnings"], "worst_usd": round(w, 4)}
        (out / f"{p['page']}.json").write_text(json.dumps(req, ensure_ascii=False, indent=1), encoding="utf-8")
        pages.append({"page": p["page"], "max_tokens": cap, "worst_usd": round(w, 4),
                      "tables": sum(1 for k in p["marks"] if k.startswith("TABLE")),
                      "figures": sum(1 for k in p["marks"] if k.startswith("FIGURE"))})
    s = {"pages": pages, "worst_usd_total": round(total, 4), "prompt": PROMPTS[pv]}
    (out / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    return s


def read_only(path: Path) -> DB:
    db = DB.__new__(DB)
    db.c = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    db.c.row_factory = sqlite3.Row
    return db


async def run(batch: str, cfg: dict, only: list[str], limit: int, max_cost: float | None,
              dry: Path | None = None, caller=None) -> dict:
    pc, gcfg = settings(cfg), cfg["gemini"]
    pv = pc["prompt_version"]
    path = batch_dir(batch) / "tables.db"
    db = read_only(path) if dry else DB(path)
    plans = plans_of(db, pc, only)
    out_why: dict[str, int] = {}
    for p in plans:
        if p["why_out"]:
            out_why[p["why_out"]] = out_why.get(p["why_out"], 0) + 1
    ready = [p for p in plans if not p["why_out"]]
    todo = to_call(db, ready, pv)
    if limit:
        todo = todo[:limit]
    log.info("pagetext: %d pages, %d left out %s, %d with a draft or two failed answers, %d to call",
             len(plans), len(plans) - len(ready), out_why, len(ready) - len(to_call(db, ready, pv)), len(todo))
    if dry:
        s = dry_run(todo, pc, gcfg, pv, dry)
        log.info("dry run: %d pages written to %s, worst case %.4f USD", len(todo), dry, s["worst_usd_total"])
        return {"dry_run": s, "left_out": out_why}
    ensure_table(db)
    cap_run = CostCap(max_cost)
    jobs = asyncio.Semaphore(pc["concurrency"])

    async def go(c):
        res = await asyncio.gather(*(safe(c, p) for p in todo))
        return dict(zip((p["page"] for p in todo), res))

    async def safe(c, p):
        async with jobs:
            try:
                return await draft_page(c, db, p, pc, pv, cap_run)
            except Exception as e:
                log.error("%s: %s", p["page"], str(e)[:300])
                return "error"

    if caller is not None:
        results = await go(caller)
    else:
        import httpx
        budget = PageBudget(db, gcfg["budget_usd"])
        headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "X-Title": "ocrsaai-pagetext"}
        async with httpx.AsyncClient(timeout=600, headers=headers) as client:
            results = await go(gemini.Caller(client, asyncio.Semaphore(pc["concurrency"]), budget, gcfg))
    counts: dict[str, int] = {}
    for r in results.values():
        counts[r] = counts.get(r, 0) + 1
    log.info("pagetext: %s; %.4f USD this run, %.4f USD on page text in the batch", counts, cap_run.spent, spent(db))
    return {"results": results, "left_out": out_why, "spent_run": cap_run.spent}


def join(markdown: str, marks: dict, grids: dict[str, dict]) -> str:
    blocks: list[str] = []
    para: list[str] = []

    def flush():
        if para:
            blocks.append("\n".join(para))
            para.clear()

    for line in markdown.splitlines():
        s = line.strip()
        m = MARK.fullmatch(s)
        if m:
            flush()
            name = f"{m.group(1)} {m.group(2)}"
            if m.group(1) == "TABLE":
                if name not in grids or not grids[name]:
                    raise ValueError(f"no table label for [[{name}]]")
                blocks.append(r3_format.to_html(r3_format.delivered(grids[name])))
            else:
                x0, y0, x1, y1 = marks[name]["box1000"]
                blocks.append(f'<img src="images/bbox_{x0}_{y0}_{x1}_{y1}.jpg" />')
        elif not s:
            flush()
        elif s.startswith("<img"):
            flush()
            blocks.append(s)
        else:
            para.append(r3_format.deliver_text(line.rstrip()))
    flush()
    return "\n\n".join(blocks)


def page_markdown(db: DB, page: str, drafts: bool = False, prompt: str = DEFAULTS["prompt_version"]) -> str:
    """The page as delivered, from its good draft and the final table grids (or the Gemini grids with drafts)."""
    d = draft(db, page, prompt)
    if not d:
        raise ValueError(f"{page} has no good page-text draft")
    s = saved_text(db, page)
    grids = {}
    for name, m in d["marks"].items():
        if not name.startswith("TABLE "):
            continue
        t = db.table(m["table"])
        g = json.loads(t["final"]) if t and t["final"] else None
        if g is None and drafts:
            r = db.get(m["table"], "gemini")
            g = (r["data"] or {}).get("grid") if r and r["ok"] else None
        grids[name] = g
    return join(s["markdown"] if s else d["markdown"], d["marks"], grids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-cost", type=float, default=None, help="hard stop in USD for this run")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=None, help="folder of the dry run (default <batch>/pagetext_dry)")
    add_cfg_args(ap)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = load_cfg(a.batch, a.sets, save=False)
    if not settings(cfg)["enabled"]:
        raise SystemExit(f"pagetext is off for {a.batch}: set pagetext.enabled: true in its config.yaml")
    if not a.dry_run and a.max_cost is None:
        raise SystemExit("a paid run needs --max-cost USD")
    for s in (cfg.get("r3_pick") or {}).get("sources") or []:
        common.SOURCES.setdefault(s, common.DATA / "mining" / s)
    if not a.dry_run:
        cfg = load_cfg(a.batch, a.sets)
    dry = (Path(a.out) if a.out else batch_dir(a.batch) / "pagetext_dry") if a.dry_run else None
    asyncio.run(run(a.batch, cfg, a.only, a.limit, a.max_cost, dry))


if __name__ == "__main__":
    main()
