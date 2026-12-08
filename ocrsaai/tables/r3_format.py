"""The R3 table label: the saved grid written as HTML the way the data request (DATA_REQUEST v6.2, 1.2) asks, read
back from that HTML, and the per-table facts the JSONL row carries.

The grid stays the source of truth. On top of the grid of grid.py it may carry, all optional, so every saved grid
of earlier batches still loads:
  table  dir ("rtl" or "ltr"; old grids have "rtl" or null, and null means ltr), caption (a title printed
         attached to the table), row_header and totals_row (saved by the review page; derived when missing)
  cell   lines: the printed lines of the cell, top to bottom. Without lines the cell is one line, text.
         th on a body cell means a row header.

HTML rules (to_html): <table dir="rtl"> or <table dir="ltr"> always; <caption> only when the grid has one; <thead>
holds the leading run of rows whose cells are all headers, cut back so that no header cell spans into the body
(a rowspan cannot cross from thead into tbody); the other rows go in <tbody>; a header cell is <th>, also in the
body, every other cell <td>; rowspan and colspan only when above 1; <br> between the lines of a cell; text
escaped, whitespace inside a line collapsed, empty lines dropped; no other attributes and no whitespace between
tags. A row whose slots are all covered by rowspans from above is written as <tr></tr> so the row count holds.
Cells are written in the grid's own order: c = 0 is the first cell in the table's direction.

from_html reads that HTML back into the same grid and lists problems: rows whose width does not add up, cells
that overlap, a missing or bad dir, tags or attributes outside the rules above, <td> in <thead>, nested or extra
tables, text outside cells and caption.

table_meta gives the JSONL `tables` entry (dir, row_header, totals_row) plus has_spans and header_rows for the
quota counts. row_header, when not saved: at least half of the body rows start (the cell covering column 0) with
a header cell. totals_row, when not saved: a body row whose label (its cells that are not numbers) matches the
total words of decide.TOTAL.
"""
from __future__ import annotations

import html as htmllib
from html.parser import HTMLParser

from .decide import TOTAL, as_number
from .grid import norm_space

TAGS = {"table", "caption", "thead", "tbody", "tr", "th", "td", "br"}
ATTRS = {"table": {"dir"}, "th": {"rowspan", "colspan"}, "td": {"rowspan", "colspan"}}


def direction(g: dict) -> str:
    return "rtl" if g.get("dir") == "rtl" else "ltr"


def cell_lines(c: dict) -> list[str]:
    raw = c.get("lines") if c.get("lines") else [c.get("text") or ""]
    return [s for s in (norm_space(str(x)) for x in raw) if s]


def by_row(g: dict) -> tuple[dict[int, list[dict]], int]:
    rows: dict[int, list[dict]] = {}
    n = 0
    for c in sorted(g["cells"], key=lambda c: (c["r"], c["c"])):
        rows.setdefault(c["r"], []).append(c)
        n = max(n, c["r"] + c.get("rs", 1))
    return rows, n


def head_rows(g: dict) -> int:
    """Rows written in <thead>: the leading run of all-header rows (a row covered only by spans from the run
    continues it), cut back until no header cell spans past the run."""
    rows, n = by_row(g)
    run = 0
    for r in range(n):
        cs = rows.get(r, [])
        if cs and all(c.get("th") for c in cs):
            run = r + 1
        elif cs or run < r:
            break
        else:
            run = r + 1
    while run and any(c["r"] + c.get("rs", 1) > run for r in range(run) for c in rows.get(r, [])):
        run -= 1
    return run


def to_html(g: dict) -> str:
    rows, n = by_row(g)
    nh = head_rows(g)

    def tr(r: int) -> str:
        out = []
        for c in rows.get(r, []):
            tag = "th" if c.get("th") else "td"
            rs, cs = c.get("rs", 1), c.get("cs", 1)
            span = (f' rowspan="{rs}"' if rs > 1 else "") + (f' colspan="{cs}"' if cs > 1 else "")
            body = "<br>".join(htmllib.escape(s, quote=False) for s in cell_lines(c))
            out.append(f"<{tag}{span}>{body}</{tag}>")
        return "<tr>" + "".join(out) + "</tr>"

    cap = norm_space(str(g.get("caption") or ""))
    out = f'<table dir="{direction(g)}">'
    if cap:
        out += f"<caption>{htmllib.escape(cap, quote=False)}</caption>"
    if nh:
        out += "<thead>" + "".join(tr(r) for r in range(nh)) + "</thead>"
    return out + "<tbody>" + "".join(tr(r) for r in range(nh, n)) + "</tbody></table>"


class _P(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows: list[list[dict]] = []
        self.cur: dict | None = None
        self.caption: list[str] | None = None
        self.cap_text = ""
        self.dir = None
        self.tables = 0
        self.depth = 0
        self.in_head = False
        self.seen_rows = False
        self.problems: list[str] = []

    def problem(self, p: str) -> None:
        if p not in self.problems:
            self.problems.append(p)

    def handle_starttag(self, tag, attrs):
        if tag not in TAGS:
            self.problem(f"tag <{tag}> is not allowed")
            return
        for k, _ in attrs:
            if k not in ATTRS.get(tag, set()):
                self.problem(f"attribute {k} on <{tag}> is not allowed")
        a = dict(attrs)
        if tag == "table":
            self.depth += 1
            self.tables += 1
            if self.depth > 1:
                self.problem("nested table")
            elif self.tables > 1:
                self.problem("more than one table")
            else:
                self.dir = a.get("dir")
                if self.dir is None:
                    self.problem("table has no dir")
                elif self.dir not in ("rtl", "ltr"):
                    self.problem(f'dir="{self.dir}" is not rtl or ltr')
            return
        if self.depth != 1 or self.tables > 1:
            if self.depth == 0:
                self.problem(f"<{tag}> outside the table")
            return
        if tag == "caption":
            if self.seen_rows or self.caption is not None:
                self.problem("caption is not the first thing in the table")
            self.caption = []
        elif tag == "thead":
            if self.seen_rows:
                self.problem("thead after body rows")
            self.in_head = True
        elif tag == "tbody":
            self.in_head = False
        elif tag == "tr":
            self.close_cell()
            self.rows.append([])
            self.seen_rows = True
        elif tag in ("td", "th"):
            self.close_cell()
            if not self.rows:
                self.problem(f"<{tag}> outside a row")
                self.rows.append([])
            if self.in_head and tag == "td":
                self.problem("<td> in thead")

            def num(k):
                v = a.get(k)
                if v is None:
                    return 1
                try:
                    n = int(str(v).strip())
                except ValueError:
                    n = 0
                if n < 1:
                    self.problem(f'{k}="{v}" is not a whole number of 1 or more')
                    return 1
                return n
            self.cur = {"th": tag == "th", "rs": num("rowspan"), "cs": num("colspan"), "lines": [""]}
        elif tag == "br":
            if self.cur is not None:
                self.cur["lines"].append("")
            elif self.caption is not None:
                self.caption.append(" ")
            else:
                self.problem("<br> outside a cell")

    def close_cell(self) -> None:
        if self.cur is not None:
            self.problem("a cell is not closed")
            self.rows[-1].append(self.cur)
            self.cur = None

    def handle_comment(self, data):
        self.problem("comment in the HTML")

    def handle_endtag(self, tag):
        if tag == "table":
            self.depth -= 1
        elif self.depth != 1 or self.tables > 1:
            return
        elif tag in ("td", "th") and self.cur is not None:
            self.rows[-1].append(self.cur)
            self.cur = None
        elif tag == "caption" and self.caption is not None:
            self.cap_text = "".join(self.caption)
            self.caption = None
        elif tag == "thead":
            self.in_head = False

    def handle_data(self, data):
        if self.depth == 1 and self.tables == 1 and self.cur is not None:
            self.cur["lines"][-1] += data
        elif self.depth == 1 and self.tables == 1 and self.caption is not None:
            self.caption.append(data)
        elif data.strip():
            self.problem("text outside the cells")


def from_html(h: str) -> dict:
    """{"dir", "cells", "n_rows", "n_cols", "problems"} like grid.from_html, plus "caption" when there is one and
    "lines" on cells of more than one line."""
    p = _P()
    p.feed(h or "")
    p.close()
    if not p.tables:
        p.problem("no table")
    if p.cur is not None or p.depth:
        p.problem("a tag is not closed")
    cells, occ = [], set()
    for r, row in enumerate(p.rows):
        c = 0
        for cell in row:
            while (r, c) in occ:
                c += 1
            lines = [s for s in (norm_space(x) for x in cell["lines"]) if s]
            out = {"r": r, "c": c, "rs": cell["rs"], "cs": cell["cs"], "th": cell["th"], "text": " ".join(lines)}
            if len(lines) > 1:
                out["lines"] = lines
            cells.append(out)
            for dr in range(cell["rs"]):
                for dc in range(cell["cs"]):
                    if (r + dr, c + dc) in occ:
                        p.problem(f"cells overlap at row {r + dr + 1}, column {c + dc + 1}")
                    occ.add((r + dr, c + dc))
            c += cell["cs"]
    n_rows = max([k[0] for k in occ] + [len(p.rows) - 1]) + 1 if occ or p.rows else 0
    widths = [sum(1 for k in occ if k[0] == r) for r in range(n_rows)]
    n_cols = max(widths, default=0)
    for r, w in enumerate(widths):
        if w != n_cols:
            p.problem(f"row {r + 1} has {w} of {n_cols} columns")
    out = {"dir": p.dir, "cells": cells, "n_rows": n_rows, "n_cols": n_cols, "problems": p.problems}
    cap = norm_space(p.cap_text)
    if cap:
        out["caption"] = cap
    return out


def body_rows(g: dict) -> list[int]:
    _, n = by_row(g)
    return list(range(head_rows(g), n))


def starts_with_header(g: dict, r: int) -> bool:
    for c in g["cells"]:
        if c["c"] == 0 and c["r"] <= r < c["r"] + c.get("rs", 1):
            return bool(c.get("th"))
    return False


def is_totals_row(g: dict, r: int) -> bool:
    label = " ".join(c.get("text") or "" for c in g["cells"] if c["r"] == r and as_number(c.get("text") or "") is None)
    return bool(TOTAL.search(label))


def table_meta(g: dict) -> dict:
    body = body_rows(g)
    rh = g.get("row_header")
    if not isinstance(rh, bool):
        rh = bool(body) and sum(starts_with_header(g, r) for r in body) * 2 >= len(body)
    tot = g.get("totals_row")
    if not isinstance(tot, bool):
        tot = any(is_totals_row(g, r) for r in body)
    return {"dir": direction(g), "row_header": rh, "totals_row": tot,
            "has_spans": any(c.get("rs", 1) > 1 or c.get("cs", 1) > 1 for c in g["cells"]),
            "header_rows": head_rows(g)}
