"""A table as a grid of cells, to and from HTML, plus the checks and comparisons the vote needs.

A cell is {"r", "c", "rs", "cs", "th", "text"} with r, c the top-left slot it covers in logical order
(c = 0 is the first cell of the row in the table's own direction). The grid is the source of truth;
HTML is generated from it with one converter (to_html), so every batch uses the same convention.
"""
from __future__ import annotations

import html as htmllib
import re
from html.parser import HTMLParser


class _P(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows: list[list[dict]] = []
        self.cur: dict | None = None
        self.in_head = False
        self.dir = None
        self.depth = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table":
            self.depth += 1
            if self.depth == 1:
                self.dir = (a.get("dir") or "").lower() or None
        elif self.depth > 1:
            return
        elif tag == "thead":
            self.in_head = True
        elif tag in ("tbody", "tfoot"):
            self.in_head = False
        elif tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            if not self.rows:
                self.rows.append([])
            def num(v):
                try:
                    return max(1, int(str(v).strip()))
                except (TypeError, ValueError):
                    return 1
            self.cur = {"th": tag == "th" or self.in_head, "rs": num(a.get("rowspan")), "cs": num(a.get("colspan")),
                        "text": ""}
        elif tag == "br" and self.cur is not None:
            self.cur["text"] += " "

    def handle_endtag(self, tag):
        if tag == "table":
            self.depth -= 1
        elif self.depth > 1:
            return
        elif tag in ("td", "th") and self.cur is not None:
            self.rows[-1].append(self.cur)
            self.cur = None
        elif tag == "thead":
            self.in_head = False

    def handle_data(self, data):
        if self.cur is not None:
            self.cur["text"] += data


def norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def extract_table(text: str) -> str | None:
    m = re.search(r"<table\b.*?</table>", text or "", re.S | re.I)
    return m.group(0) if m else None


def from_html(h: str) -> dict:
    """{"dir", "cells", "n_rows", "n_cols", "problems"}; problems lists rows whose width does not add up."""
    p = _P()
    p.feed(h)
    cells, occ, problems = [], {}, []
    for r, row in enumerate(p.rows):
        c = 0
        for cell in row:
            while (r, c) in occ:
                c += 1
            cells.append({"r": r, "c": c, "rs": cell["rs"], "cs": cell["cs"], "th": cell["th"],
                          "text": norm_space(cell["text"])})
            for dr in range(cell["rs"]):
                for dc in range(cell["cs"]):
                    occ[(r + dr, c + dc)] = True
            c += cell["cs"]
    n_rows = max([k[0] for k in occ] + [len(p.rows) - 1]) + 1 if occ else 0
    widths = [sum(1 for k in occ if k[0] == r) for r in range(n_rows)]
    n_cols = max(widths) if widths else 0
    for r, w in enumerate(widths):
        if w != n_cols:
            problems.append(f"row {r + 1} has {w} of {n_cols} columns")
    return {"dir": p.dir, "cells": cells, "n_rows": n_rows, "n_cols": n_cols, "problems": problems}


def to_html(g: dict) -> str:
    """The one converter: thead for header rows, th only there, spans, empty td, dir="rtl" only on RTL."""
    rows: dict[int, list[dict]] = {}
    for c in sorted(g["cells"], key=lambda c: (c["r"], c["c"])):
        rows.setdefault(c["r"], []).append(c)
    head_rows = {r for r, cs in rows.items() if cs and all(c["th"] for c in cs)}
    # header rows are the leading run of all-th rows
    lead = set()
    for r in sorted(rows):
        if r in head_rows:
            lead.add(r)
        else:
            break

    def tr(cs, head):
        out = []
        for c in cs:
            tag = "th" if head else "td"
            span = (f' rowspan="{c["rs"]}"' if c["rs"] > 1 else "") + (f' colspan="{c["cs"]}"' if c["cs"] > 1 else "")
            out.append(f"<{tag}{span}>{htmllib.escape(c['text'], quote=False)}</{tag}>")
        return "<tr>" + "".join(out) + "</tr>"

    d = ' dir="rtl"' if g.get("dir") == "rtl" else ""
    head = "".join(tr(rows[r], True) for r in sorted(lead))
    body = "".join(tr(rows[r], False) for r in sorted(rows) if r not in lead)
    return f"<table{d}>" + (f"<thead>{head}</thead>" if head else "") + f"<tbody>{body}</tbody></table>"


def repeated_rows(g: dict, run: int = 4) -> bool:
    """True when `run` or more rows in a row have the same cell texts: the sign of a model loop."""
    rows: dict[int, list[str]] = {}
    for c in g["cells"]:
        rows.setdefault(c["r"], []).append(c["text"])
    seq = [tuple(rows[r]) for r in sorted(rows)]
    same = 1
    for a, b in zip(seq, seq[1:]):
        same = same + 1 if a == b and any(a) else 1
        if same >= run:
            return True
    return False


def shape(g: dict) -> list[tuple]:
    """Structure only: (r, c, rs, cs, th) per cell, for comparing two grids."""
    return sorted((c["r"], c["c"], c["rs"], c["cs"], bool(c["th"])) for c in g["cells"])


def structure_agree(a: dict, b: dict) -> float:
    """Share of cell slots (r, c, rs, cs) the two grids have in common, over the larger grid. 1.0 = same grid.
    Header flags are compared separately (header_agree)."""
    sa = {s[:4] for s in shape(a)}
    sb = {s[:4] for s in shape(b)}
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(len(sa), len(sb))


def header_rows(g: dict) -> int:
    rows: dict[int, list[bool]] = {}
    for c in g["cells"]:
        rows.setdefault(c["r"], []).append(bool(c["th"]))
    n = 0
    for r in sorted(rows):
        if all(rows[r]):
            n += 1
        else:
            break
    return n


def mirror(g: dict) -> dict:
    """The same table written from the other end (for direction checks)."""
    out = dict(g)
    out["cells"] = [{**c, "c": g["n_cols"] - c["c"] - c["cs"]} for c in g["cells"]]
    return out


def from_cells(g: dict) -> dict:
    """Recount rows, columns and width problems for a grid whose cells were edited or merged."""
    occ = {}
    for c in g["cells"]:
        for dr in range(c["rs"]):
            for dc in range(c["cs"]):
                occ[(c["r"] + dr, c["c"] + dc)] = True
    n_rows = max([k[0] for k in occ], default=-1) + 1
    widths = [sum(1 for k in occ if k[0] == r) for r in range(n_rows)]
    n_cols = max(widths, default=0)
    out = dict(g)
    out.update(n_rows=n_rows, n_cols=n_cols,
               problems=[f"row {r + 1} has {w} of {n_cols} columns" for r, w in enumerate(widths) if w != n_cols])
    return out
