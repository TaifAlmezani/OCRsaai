"""Gemini (through OpenRouter) reads each table crop and writes it as HTML: structure and cell text in one call.

  python -m ocrsaai.tables.gemini batch2 [--only <table id> ...] [--limit N] [--set gemini.effort=medium]

Spending rules (plan: OpenRouter, spend little): one call per table; the answer is stored in tables.db under
source "gemini" with the model and prompt version, so a re-run only calls for tables whose answer is missing,
failed, or was made with a prompt not listed in gemini.reuse_prompt_versions; retries only for network errors,
429 and 5xx; a hard budget stop (gemini.budget_usd) over every OpenRouter call of the batch.

Not a table: Gemini may answer <not_table/> (a chart, map or diagram the layout model took for a table). The
table gets status "not_table" with that reason; it is listed in the batch report, never dropped silently.

Bands: a table whose answer loops (4+ identical rows) or is cut at max_tokens, or that the PDF grid says has
bands.min_rows rows or more, is read again in bands of bands.rows_per_band rows. Band edges are row
boundaries from the PDF grid or the table model, else white gaps in the image, so no row is cut. Every band
after the first is sent with the table's header rows on top for context, and Gemini writes only the body
rows below them. The bands are joined into one grid; a band whose width differs is listed in the problems.
The first (looping) answer is kept as source "gemini_loop" so its cost still counts.
Band answer cap: the token cap below, sized to the band's share of the table's cells (the band's height over the
crop's height, the header strip above the red line not counted), with the same settings; with min_tokens =
max_tokens (batch 1 and 2) every band call asks for max_tokens as before. With gemini.char_loop_run > 0 a band
answer that is a character loop (see Character loops) stops the table: error "char_loop" under "gemini" with the
band number, the character and its run (raw cut to 4,000 characters); a band is not retried. With char_loop_run 0
such a band stays "band k: no_table" as before.

Answer length cap: a whole-table call asks for at most cells x gemini.tokens_per_cell + gemini.tokens_base
tokens, kept between gemini.min_tokens and gemini.max_tokens; cells is the larger cell count of the PDF grid and
the table model's grid. A table with neither gets gemini.max_tokens. With min_tokens = max_tokens (tables.yaml,
batch 1 and 2) every call asks for max_tokens as before. Band calls use the same cap for their share (see Bands).

Character loops (gemini.char_loop_run > 0; 0 keeps the old handling): an answer in which one character repeats
char_loop_run times in a row (a stretched word written with hundreds of tatweel ـ, dot or dash leaders), or that
stops at the cap with no </table>, is error "char_loop" (raw cut to 4,000 characters, the character and its run
length). It is kept as source "gemini_charloop" so its cost still counts, and the table is read once more, whole,
with the same prompt plus RETRY_LINE and the same cap. That answer stores retry: "char_loop"; the structure step
flags such a table when its text has ـ. A retry that loops again is stored as error "char_loop" under "gemini" and
is never called again; the table goes to review without a Gemini answer. A re-run sends a table whose stored
answer is no_table with finish "length" (made before this check existed) straight to the retry, moving that
answer to "gemini_charloop", and a table with a "gemini_charloop" answer but no good "gemini" one (the retry hit
the budget stop or a network error) to the retry as well. The retry line is only in the retry: it is a labelling
choice (one ـ per stretch, leaders as three characters) not made for the normal prompt.

Prompt r3 (gemini.prompt_version: r3, set only by R3 batches) asks for the format of the data request (DATA_REQUEST
v6.2, 1.2): dir="rtl" or dir="ltr" always, from the layout; row-label cells in the body are <th>; <br> between
the printed lines of a cell; <caption> only for a title printed attached to the table. Its answers are read with
r3_format.from_html, so the grid keeps cell lines, body th and caption; in bands, the header rows of a band are
the rows inside its <thead>, later bands keep their body th and lines, and the joined grid keeps band 1's
caption. Answers of the other prompt versions are read with grid.from_html as before.

Prompt r3d (approved by T on 10 Dec; prompt r3 and the older versions send exactly what they sent before): r3 with
one more sentence in rule 2 (ONE_CELL), and the table's own layout hint (table_dirs of the page row, r3_pick.py)
as one line after the rules (DIR_LINES): rtl or ltr adds its line, unsure or no hint adds nothing. The line is in
every call of the table: the whole read, the character-loop retry (before RETRY_LINE) and every band. Bands: band
1 gets the hint's line; every later band gets the line of the table's direction, which is the hint when it is rtl
or ltr, else the direction band 1 answered. With rtl or ltr, a band that answers the other direction is asked once
more with DIR_AGAIN added (a whole read is not: the structure step flags it); the second answer is used when it is
a table, its cost is added. The result keeps hint, band_dirs (each band's answered dir), want_dir and dir_retry
(the bands asked again). Bands that still disagree are joined in the order Gemini wrote them, never turned round,
and the joined grid gets the problem "bands disagree in direction" naming them; structure.py makes it a flag for
the reviewer. A whole read keeps the hint in its result.
Re-reading some tables of a batch with r3d (--only <ids>, gemini.prompt_version r3d, gemini.reuse_prompt_versions
without the old version): before a table is read again, its stored gemini, gemini_loop and gemini_charloop answers
made with another prompt version outside reuse_prompt_versions are moved to "<source>_was_<version>" (for example
gemini_was_r3), so the old answer and its cost stay in tables.db and still count against the budget. Only r3d does
this; the older versions overwrite as before.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import os
import re
import time

import cv2
import httpx
import numpy as np

from . import grid, r3_format
from .common import add_cfg_args, batch_dir, load_cfg, local
from .db import DB

log = logging.getLogger("gemini")
PROMPT = """Write the table in this image as one HTML table, for OCR training labels. Output only the HTML.

Rules:
1. Header rows go in <thead> as <th> cells. All other rows go in <tbody> as <td> cells. Row labels in the body stay <td>.
2. Write the cells of each row in the table's own reading order. If the table is laid out right to left (Arabic layout, first column on the right), start every row with its rightmost cell and write <table dir="rtl">. If it is laid out left to right, start with the leftmost cell and write <table> with no dir.
3. Merged cells: use rowspan and colspan exactly as printed. Write a merged cell once, in the first row and column it covers.
4. Copy every cell exactly as printed: the same digits (Arabic-Indic ٠١٢٣ or Latin 0123), thousands and decimal separators, brackets, %, dashes, dots, Latin words and units. Write text in logical (typed) order, not visual order. Do not translate, correct, normalise or add diacritics.
5. An empty cell is <td></td>. Never drop a cell.
6. The table title, unit lines above the table, and notes or sources below it are not part of the table. Leave them out.
7. If the image is turned sideways, read the table as if it were upright.
8. Use no CSS and no attributes other than dir, rowspan and colspan. No spaces or new lines between tags. No explanation."""
NOT_TABLE_RULE = """
9. If the image is not a table of rows and columns (for example a bar chart, a line or pie chart, a map, a diagram, an infographic or running text), output only <not_table/>."""
BAND_HEADER = """

This image is a band of rows cut from a longer table. The strip above the red line is the table's header,
repeated only so you know the columns: do not write it. Write only the rows below the red line, all as <td>
rows in <tbody>, with the same columns and direction as the header. Rows cut by the edge do not occur."""
BAND_FIRST = """

This image is the first band of rows of a longer table: write its header rows and the body rows you see."""
PROMPT_R3 = """Write the table in this image as one HTML table, for OCR training labels. Output only the HTML.

Rules:
1. Header rows go in <thead> as <th> cells. All other rows go in <tbody>. In the body, a cell that labels its row (the row-label cell, such as the item, region or year the row is about) is <th>; every other body cell is <td>.
2. Always write <table dir="rtl"> or <table dir="ltr">. The direction follows how the table is laid out on the page, never its language: an Arabic table can be laid out left to right. The first column is the column of row labels or serial numbers (م, No., #, 1 2 3 ...). If it stands on the right, write dir="rtl" and start every row with its rightmost cell. If it stands on the left, write dir="ltr" and start every row with its leftmost cell. If label columns stand on both sides (Arabic labels on the right, English labels on the left), decide by the order of the data columns: years, months or other sequences running from the left mean ltr, running from the right mean rtl. If nothing decides, write dir="rtl".
3. Merged cells: use rowspan and colspan exactly as printed. Write a merged cell once, in the first row and column it covers.
4. Copy every cell exactly as printed: the same digits (Arabic-Indic ٠١٢٣ or Latin 0123), thousands and decimal separators, brackets, %, dashes, dots, Latin words and units. Write text in logical (typed) order, not visual order. Do not translate, correct, normalise or add diacritics.
5. A cell printed on more than one line: write its lines top to bottom with <br> between them. A cell printed on one line has no <br>.
6. An empty cell is <td></td>. Never drop a cell.
7. If a title is printed attached to the table and is fully visible in the image, write it as <caption> right after the <table> tag. Otherwise write no caption. Unit lines above the table and notes or sources below it are not part of the table. Leave them out.
8. If the image is turned sideways, read the table as if it were upright.
9. Use no CSS and no attributes other than dir, rowspan and colspan. No spaces or new lines between tags. No explanation.
10. If the image is not a table of rows and columns (for example a bar chart, a line or pie chart, a map, a diagram, an infographic or running text), output only <not_table/>."""
BAND_HEADER_R3 = """

This image is a band of rows cut from a longer table. The strip above the red line is the table's header,
repeated only so you know the columns: do not write it. Write only the rows below the red line, in <tbody>,
with the same columns and direction as the header. Write no caption. Rows cut by the edge do not occur."""
BAND_PLAIN = "\n\nThis image is a band of rows cut from a longer table. Write only the rows you see, all as <td> rows in <tbody>."
BAND_PLAIN_R3 = "\n\nThis image is a band of rows cut from a longer table. Write only the rows you see, in <tbody>. Write no caption."
ONE_CELL = " A header cell with Arabic above English is one cell; it does not mean label columns on both sides."
PROMPT_R3D = PROMPT_R3.replace('If nothing decides, write dir="rtl".',
                               'If nothing decides, write dir="rtl".' + ONE_CELL)
DIR_LINES = {
    "ltr": ('\n\nThis table is laid out left to right: its first column is the column on the left. Write '
            '<table dir="ltr"> and start every row, header rows included, with its leftmost cell.'),
    "rtl": ('\n\nThis table is laid out right to left: its first column is the column on the right. Write '
            '<table dir="rtl"> and start every row, header rows included, with its rightmost cell.'),
}
DIR_AGAIN = ('\n\nAn earlier answer for this image wrote dir="{was}", but this table is laid out {how}. Write '
             '<table dir="{want}"> and start every row, header rows included, with its {edge} cell.')
PROMPTS = {"t1": PROMPT, "t2": PROMPT + NOT_TABLE_RULE, "r3": PROMPT_R3, "r3d": PROMPT_R3D}
R3_PROMPTS = {"r3", "r3d"}
HINT_PROMPTS = {"r3d"}
RETRY_LINE = ("\nA word printed stretched (tatweel ـ) is written with one ـ at the place of the stretch, never more. "
              "Dot or dash leaders are written as three characters.")


def table_dir(db: DB, t, prompt_version: str) -> str | None:
    """The table's own layout hint (table_dirs of its page row: rtl, ltr or unsure), only for HINT_PROMPTS."""
    if prompt_version not in HINT_PROMPTS:
        return None
    from .structure import own_hint
    p = db.page(t["page"])
    return own_hint(json.loads(p["rec"]), t) if p else None


def prompt_text(prompt_version: str, direction: str | None) -> str:
    """The prompt, with the direction line of HINT_PROMPTS when the direction is rtl or ltr."""
    line = DIR_LINES.get(direction, "") if prompt_version in HINT_PROMPTS else ""
    return PROMPTS[prompt_version] + line


def again_line(was: str, want: str) -> str:
    how, edge = ("right to left", "rightmost") if want == "rtl" else ("left to right", "leftmost")
    return DIR_AGAIN.format(was=was, how=how, want=want, edge=edge)


def answer_dir(g: dict) -> str:
    return "rtl" if g.get("dir") == "rtl" else "ltr"


def parse(h: str, prompt_version: str) -> dict:
    return r3_format.from_html(h) if prompt_version in R3_PROMPTS else grid.from_html(h)


def head_count(h: str, g: dict, prompt_version: str) -> int:
    """Header rows of an answer: the rows inside <thead> for r3 (a body row of row labels is all <th> too),
    else the leading run of all-th rows."""
    if prompt_version not in R3_PROMPTS:
        return grid.header_rows(g)
    m = re.search(r"<thead\b[^>]*>(.*?)</thead>", h, re.S | re.I)
    return len(re.findall(r"<tr\b", m.group(1), re.I)) if m else 0


def b64png(img) -> str:
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def data_url(path: str) -> str:
    return "data:image/png;base64," + base64.b64encode(local(path).read_bytes()).decode()


class Budget:
    """Every OpenRouter cost already stored for the batch counts (gemini, its bands and loops, judge)."""

    def __init__(self, db: DB, limit: float):
        self.db, self.limit = db, limit
        self.spent = db.cost("gemini") + db.cost("judge")

    def ok(self) -> bool:
        return self.spent < self.limit


def request_body(cfg: dict, text: str, image_url: str, max_tokens: int) -> dict:
    return {"model": cfg["model"], "temperature": 0, "max_tokens": max_tokens,
            "reasoning": {"effort": cfg["effort"]}, "usage": {"include": True},
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": image_url}}]}]}


class Caller:
    def __init__(self, client: httpx.AsyncClient, sem: asyncio.Semaphore, budget: Budget, gcfg: dict):
        self.client, self.sem, self.budget, self.cfg = client, sem, budget, gcfg

    async def ask(self, text: str, image_url: str, max_tokens: int = 16000) -> dict:
        """One call. Returns {text, finish, usd, usage} or {error}."""
        body = request_body(self.cfg, text, image_url, max_tokens)
        async with self.sem:
            if not self.budget.ok():
                return {"error": "budget_stop", "usd": 0.0}
            err = ""
            for attempt in range(4):
                try:
                    r = await self.client.post("https://openrouter.ai/api/v1/chat/completions", json=body)
                    if r.status_code == 429 or r.status_code >= 500:
                        raise httpx.HTTPStatusError(f"status {r.status_code}", request=r.request, response=r)
                    r.raise_for_status()
                    j = r.json()
                    usd = float((j.get("usage") or {}).get("cost") or 0)
                    self.budget.spent += usd
                    ch = j["choices"][0]
                    return {"text": ch["message"].get("content") or "", "usd": usd, "usage": j.get("usage"),
                            "finish": ch.get("finish_reason") or ch.get("native_finish_reason")}
                except (httpx.HTTPError, KeyError, ValueError) as e:
                    err = str(e)[:300]
                    wait = (20 if "429" in err else 3) * 2 ** attempt
                    log.warning("attempt %d failed: %s, waiting %ss", attempt + 1, err, wait)
                    await asyncio.sleep(wait)
            return {"error": f"call_failed: {err}", "usd": 0.0}


def is_not_table(text: str) -> bool:
    return "<not_table" in (text or "") and not grid.extract_table(text)


def grid_cells(db: DB, tid: str, source: str) -> int:
    r = db.get(tid, source)
    if not (r and r["ok"] and r["data"]):
        return 0
    return len((r["data"]["grid"] if "grid" in r["data"] else r["data"])["cells"])


def token_cap(db: DB, t, gcfg: dict, share: float = 1.0) -> int:
    n = max(grid_cells(db, t["id"], s) for s in ("pdfgrid", "tsr"))
    if not n:
        return gcfg["max_tokens"]
    return int(min(gcfg["max_tokens"],
                   max(gcfg["min_tokens"], n * share * gcfg["tokens_per_cell"] + gcfg["tokens_base"])))


def char_run(text: str) -> tuple[str, int]:
    """The longest run of one repeated character: (character, length)."""
    best = ("", 0)
    for m in re.finditer(r"(.)\1*", text or "", re.S):
        if len(m.group(0)) > best[1]:
            best = (m.group(1), len(m.group(0)))
    return best


def char_loop(text: str, finish: str | None, run_len: int) -> dict | None:
    """{"char", "run"} when the answer is a character loop, else None (always None when run_len is 0)."""
    if run_len <= 0:
        return None
    ch, n = char_run(text)
    if n >= run_len or (finish == "length" and not re.search(r"</table\s*>", text or "", re.I)):
        return {"char": ch, "run": n}
    return None


async def read_whole(caller: Caller, db: DB, t, prompt_version: str, retry: bool = False) -> None:
    t0 = time.time()
    cap = token_cap(db, t, caller.cfg)
    hint = table_dir(db, t, prompt_version)
    a = await caller.ask(prompt_text(prompt_version, hint) + (RETRY_LINE if retry else ""), data_url(t["crop"]),
                         max_tokens=cap)
    tag = {"retry": "char_loop"} if retry else {}
    if prompt_version in HINT_PROMPTS:
        tag["hint"] = hint
    if "error" in a:
        db.put(t["id"], "gemini", False, tag or None, error=a["error"], usd=a["usd"], seconds=time.time() - t0)
        return
    meta = {"finish": a["finish"], "model": caller.cfg["model"], "prompt": prompt_version,
            "effort": caller.cfg["effort"], "usage": a["usage"], "max_tokens": cap, **tag}
    if is_not_table(a["text"]):
        db.put(t["id"], "gemini", False, {"raw": a["text"][:200], **meta}, error="not_table", usd=a["usd"],
               seconds=time.time() - t0)
        return
    run = char_loop(a["text"], a["finish"], caller.cfg["char_loop_run"])
    if run:
        db.put(t["id"], "gemini" if retry else "gemini_charloop", False, {"raw": a["text"][:4000], **meta, **run},
               error="char_loop", usd=a["usd"], seconds=time.time() - t0)
        if not retry:
            await read_whole(caller, db, t, prompt_version, retry=True)
        return
    h = grid.extract_table(a["text"])
    if not h:
        db.put(t["id"], "gemini", False, {"raw": a["text"][:4000], **meta}, error="no_table", usd=a["usd"],
               seconds=time.time() - t0)
        return
    g = parse(h, prompt_version)
    loop = a["finish"] == "length" or grid.repeated_rows(g)
    db.put(t["id"], "gemini", not loop, {"html": h, "grid": g, **meta}, error="loop" if loop else "",
           usd=a["usd"], seconds=time.time() - t0)


def cut_no_table(r: dict | None) -> bool:
    """A stored no_table answer that stopped at the cap: a character loop stored before char_loop existed."""
    return bool(r and r["error"] == "no_table" and (r["data"] or {}).get("finish") == "length")


async def read_retry(caller: Caller, db: DB, t, prompt_version: str) -> None:
    r = db.get(t["id"], "gemini")
    if cut_no_table(r):
        ch, n = char_run(r["data"].get("raw", ""))
        db.put(t["id"], "gemini_charloop", False, {**r["data"], "char": ch, "run": n}, error="char_loop",
               usd=r["usd"], seconds=r["seconds"])
    await read_whole(caller, db, t, prompt_version, retry=True)


def row_edges(db: DB, t, img_h: int) -> list[float]:
    """Row top edges in crop pixels: from the table model (upright crop pixels), else the PDF grid."""
    for src in ("tsr", "pdfgrid"):
        r = db.get(t["id"], src)
        if not (r and r["ok"] and r["data"]):
            continue
        g = r["data"]["grid"] if "grid" in r["data"] else r["data"]
        if src == "pdfgrid":
            from .structure import to_crop_boxes
            g = to_crop_boxes(g, json.loads(t["box"]), t["scale"], t["rotation"] or 0)
        # one top per grid row: the median top of the row's single-row cells
        by_row: dict[int, list[float]] = {}
        for c in g["cells"]:
            if c.get("box") and c["rs"] == 1:
                by_row.setdefault(c["r"], []).append(c["box"][1])
        tops = sorted(float(np.median(v)) for v in by_row.values())
        if len(tops) >= 4:
            return [y for y in tops if 0 <= y < img_h]
    return []


def gap_edges(img, n_bands: int) -> list[float]:
    """Fallback band edges: the whitest image row near each 1/n of the height."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = (gray < 128).sum(axis=1).astype(float)
    H = len(ink)
    cuts = []
    for k in range(1, n_bands):
        y = int(H * k / n_bands)
        lo, hi = max(0, y - H // (3 * n_bands)), min(H, y + H // (3 * n_bands))
        cuts.append(lo + int(np.argmin(ink[lo:hi])))
    return cuts


def band_plan(db: DB, t, img, rows_per_band: int) -> list[tuple[int, int]]:
    H = img.shape[0]
    tops = row_edges(db, t, H)
    if len(tops) > rows_per_band:
        cuts = [int(tops[i]) for i in range(rows_per_band, len(tops), rows_per_band)]
    else:
        n = max(2, round(H / 900))
        cuts = gap_edges(img, n)
    ys = [0] + [c for c in cuts if 0 < c < H] + [H]
    return [(a, b) for a, b in zip(ys, ys[1:]) if b - a > 20]


async def read_banded(caller: Caller, db: DB, t, prompt_version: str, rows_per_band: int) -> None:
    t0 = time.time()
    old = db.get(t["id"], "gemini")
    if old and old["error"] == "loop":
        db.put(t["id"], "gemini_loop", False, old["data"], error="loop", usd=old["usd"], seconds=old["seconds"])
    img = cv2.imread(str(local(t["crop"])))
    bands = band_plan(db, t, img, rows_per_band)
    usd, parts = 0.0, []
    H = img.shape[0]
    meta = {"model": caller.cfg["model"], "prompt": prompt_version, "effort": caller.cfg["effort"],
            "bands": [list(b) for b in bands], "banded": True}
    hinted = prompt_version in HINT_PROMPTS
    hint = table_dir(db, t, prompt_version)
    fixed = hint if hint in DIR_LINES else None
    if hinted:
        meta["hint"] = hint

    def cap(a, b):
        return token_cap(db, t, caller.cfg, (b - a) / H)

    def looped(k, r):
        run = char_loop(r.get("text", ""), r.get("finish"), caller.cfg["char_loop_run"]) if "error" not in r else None
        if run:
            db.put(t["id"], "gemini", False, {"raw": r["text"][:4000], **meta, "band": k, **run}, usd=usd,
                   error="char_loop", seconds=time.time() - t0)
        return bool(run)

    async def again(text, image, max_tokens, r):
        """With a hint, a band that answers the other direction is asked once more with the direction stated
        again; the new answer is used when it is a table, else the first one stays."""
        h = grid.extract_table(r["text"])
        was = answer_dir(parse(h, prompt_version))
        if not fixed or was == fixed:
            return r, False, 0.0
        r2 = await caller.ask(text + again_line(was, fixed), image, max_tokens=max_tokens)
        ok = "error" not in r2 and grid.extract_table(r2["text"]) and \
            not char_loop(r2["text"], r2.get("finish"), caller.cfg["char_loop_run"])
        return (r2 if ok else r), True, r2.get("usd", 0.0)

    text1, img1 = prompt_text(prompt_version, hint) + BAND_FIRST, b64png(img[bands[0][0]:bands[0][1]])
    first = await caller.ask(text1, img1, max_tokens=cap(*bands[0]))
    usd += first.get("usd", 0.0)
    if looped(1, first):
        return
    if "error" in first or not grid.extract_table(first["text"]):
        db.put(t["id"], "gemini", False, {"bands": [list(b) for b in bands]}, usd=usd,
               error=f"band 1: {first.get('error') or 'no_table'}", seconds=time.time() - t0)
        return
    retried = []
    if hinted:
        first, asked, more = await again(text1, img1, cap(*bands[0]), first)
        usd += more
        retried += [1] if asked else []
    h1 = grid.extract_table(first["text"])
    g1 = parse(h1, prompt_version)
    want = fixed or answer_dir(g1)
    base = prompt_text(prompt_version, want) if hinted else PROMPTS[prompt_version]
    parts.append(g1)
    n_head = head_count(h1, g1, prompt_version)
    # header strip: the first band down to the bottom of its header rows (row edges when known)
    tops = row_edges(db, t, img.shape[0])
    head_bottom = int(tops[n_head]) if n_head and len(tops) > n_head else 0
    head = img[0:head_bottom] if head_bottom > 10 else None

    r3 = prompt_version in R3_PROMPTS

    async def one(a, b):
        body = img[a:b]
        if head is not None:
            line = np.zeros((4, img.shape[1], 3), np.uint8)
            line[:] = (0, 0, 255)
            body = np.vstack([head, line, body])
            text = base + (BAND_HEADER_R3 if r3 else BAND_HEADER)
        else:
            text = base + (BAND_PLAIN_R3 if r3 else BAND_PLAIN)
        image = b64png(body)
        return text, image, cap(a, b), await caller.ask(text, image, max_tokens=cap(a, b))

    rest = await asyncio.gather(*(one(a, b) for a, b in bands[1:]))
    problems, heads = [], []
    for k, (_, _, _, r) in enumerate(rest, 2):
        usd += r.get("usd", 0.0)
        if looped(k, r):
            return
        h = grid.extract_table(r.get("text", "")) if "error" not in r else None
        if not h:
            db.put(t["id"], "gemini", False, {"bands": [list(b) for b in bands]}, usd=usd,
                   error=f"band {k}: {r.get('error') or 'no_table'}", seconds=time.time() - t0)
            return
    answers = [r for _, _, _, r in rest]
    if hinted:
        redone = await asyncio.gather(*(again(text, image, mt, r) for text, image, mt, r in rest))
        for k, (r, asked, more) in enumerate(redone, 2):
            answers[k - 2] = r
            usd += more
            retried += [k] if asked else []
    for r in answers:
        h = grid.extract_table(r["text"])
        parts.append(parse(h, prompt_version))
        heads.append(head_count(h, parts[-1], prompt_version))
    if hinted:
        dirs = [answer_dir(g) for g in parts]
        meta.update(band_dirs=dirs, want_dir=want, dir_retry=retried)
        odd = [k for k, d in enumerate(dirs, 1) if d != want]
        if odd:
            problems.append(f"bands disagree in direction: the table is {want}, band "
                            f"{', '.join(map(str, odd))} wrote {'/'.join(sorted({dirs[k - 1] for k in odd}))}")
    # join: band 1 as is, later bands' body rows appended below
    cells = [dict(c) for c in g1["cells"]]
    r0 = g1["n_rows"]
    for k, (g, hk) in enumerate(zip(parts[1:], heads), 2):
        if g["n_cols"] != g1["n_cols"]:
            problems.append(f"band {k} has {g['n_cols']} columns, band 1 has {g1['n_cols']}")
        for c in g["cells"]:
            if c["r"] < hk:
                continue  # Gemini wrote the context header again
            cells.append({**c, "r": c["r"] - hk + r0, "th": bool(r3 and c["th"])})
        r0 += g["n_rows"] - hk
    joined = grid.from_cells({"dir": want if hinted else g1.get("dir"), "cells": cells,
                              **({"caption": g1["caption"]} if r3 and g1.get("caption") else {})})
    joined["problems"] = problems + joined["problems"]
    loop = grid.repeated_rows(joined)
    html = r3_format.to_html(joined) if r3 else grid.to_html(joined)
    db.put(t["id"], "gemini", not loop, {"html": html, "grid": joined, **meta},
           error="loop" if loop else "", usd=usd, seconds=time.time() - t0)


def keep_old(db: DB, tid: str, keep: set) -> list[str]:
    """Moves the stored answers of a prompt version outside keep to "<source>_was_<version>" before a re-read."""
    moved = []
    for src in ("gemini", "gemini_loop", "gemini_charloop"):
        p = ((db.get(tid, src) or {}).get("data") or {}).get("prompt")
        if not p or p in keep:
            continue
        to, n = f"{src}_was_{p}", 1
        while db.get(tid, to):
            n += 1
            to = f"{src}_was_{p}_{n}"
        db.move(tid, src, to)
        moved.append(to)
    return moved


def pdf_rows(db: DB, tid: str) -> int:
    r = db.get(tid, "pdfgrid")
    return r["data"]["n_rows"] if r and r["ok"] and r["data"] else 0


async def run(batch: str, cfg: dict, only: list[str], limit: int) -> None:
    gcfg, bcfg = cfg["gemini"], cfg["bands"]
    db = DB(batch_dir(batch) / "tables.db")
    keep = {gcfg["prompt_version"], *gcfg.get("reuse_prompt_versions", [])}
    rows = [t for t in db.tables() if (not only or t["id"] in only) and t["status"] not in ("skipped", "not_table")]
    chars = gcfg["char_loop_run"] > 0
    whole, retry, banded = [], [], []
    for t in rows:
        r = db.get(t["id"], "gemini")
        d = (r or {}).get("data") or {}
        if r and d.get("prompt") in keep and (r["ok"] or r["error"] in ("not_table",)):
            continue
        first = db.get(t["id"], "gemini_charloop") if chars else None
        if r and r["error"] == "char_loop" and d.get("prompt") in keep:
            continue  # the retry looped too: goes to review without a Gemini answer
        if r and r["error"] == "loop" and not d.get("banded"):
            banded.append(t)
        elif r and r["error"] == "loop":
            continue  # banded read loops too: goes to review flagged
        elif chars and cut_no_table(r) and d.get("prompt") in keep:
            retry.append(t)
        elif pdf_rows(db, t["id"]) >= bcfg["min_rows"]:
            banded.append(t)
        elif first and (first["data"] or {}).get("prompt") in keep:
            retry.append(t)
        else:
            whole.append(t)
    if limit:
        whole = whole[:limit]
        retry = retry[:max(0, limit - len(whole))]
        banded = banded[:max(0, limit - len(whole) - len(retry))]
    if gcfg["prompt_version"] in HINT_PROMPTS:
        for t in whole + retry + banded:
            moved = keep_old(db, t["id"], keep)
            if moved:
                log.info("%s: earlier answers kept as %s", t["id"], ", ".join(moved))
    budget = Budget(db, gcfg["budget_usd"])
    log.info("gemini: %d tables to read whole, %d character-loop retries, %d in bands, %.2f USD spent so far, "
             "budget %.2f", len(whole), len(retry), len(banded), budget.spent, gcfg["budget_usd"])
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "X-Title": "ocrsaai-tables"}
    sem = asyncio.Semaphore(gcfg["concurrency"])
    pv = gcfg["prompt_version"]

    async def safe(coro, t):
        try:
            await coro
        except Exception as e:  # one broken table must never stop the others
            db.put(t["id"], "gemini", False, None, error=f"error: {str(e)[:300]}")

    async with httpx.AsyncClient(timeout=600, headers=headers) as client:
        caller = Caller(client, sem, budget, gcfg)
        await asyncio.gather(*(safe(read_whole(caller, db, t, pv), t) for t in whole),
                             *(safe(read_retry(caller, db, t, pv), t) for t in retry))
        # tables that looped just now get their banded read in the same run
        banded += [t for t in whole + retry if (db.get(t["id"], "gemini") or {}).get("error") == "loop"]
        await asyncio.gather(*(safe(read_banded(caller, db, t, pv, bcfg["rows_per_band"]), t) for t in banded))
    n_not = 0
    for t in rows:
        r = db.get(t["id"], "gemini")
        if r and r["error"] == "not_table":
            n_not += 1
            if t["status"] not in ("reviewed", "auto_ok"):
                db.set_table(t["id"], status="not_table", error="Gemini: not a table (chart, map or diagram)")
    n_ok = sum(1 for t in rows if db.done(t["id"], "gemini"))
    n_char = sum(1 for t in rows if (db.get(t["id"], "gemini") or {}).get("error") == "char_loop")
    log.info("gemini: %d of %d tables read, %d not tables, %d character loops after the retry, %.2f USD spent in "
             "total", n_ok, len(rows), n_not, n_char, budget.spent)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=0)
    add_cfg_args(ap)
    a = ap.parse_args()
    cfg = load_cfg(a.batch, a.sets)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    asyncio.run(run(a.batch, cfg, a.only, a.limit))


if __name__ == "__main__":
    main()
