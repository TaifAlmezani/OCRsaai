"""Picks the pages of an R3 batch (DATA_REQUEST v6.2, R3) from the R3 inventory (r3_inventory.py), by kinds of
table and counts set in the batch config (r3_pick section), and writes the batch's pages.jsonl.

  python -m ocrsaai.tables.r3_pick <batch>            # pages.jsonl and pick_report.md
  python -m ocrsaai.tables.r3_pick <batch> --sheets   # contact sheets of every picked table, 20 per sheet

Settings (r3_pick): seed; kinds, each [name, source, tables wanted, filter] or [name, source, tables wanted, filter,
{options of this kind}]; max_per_pdf (default 2); max_tables_per_page (default 3); max_rows and max_cols (size caps
of the kind's own table, default 45 and 14); max_cells (cap on the kind's own table's cells, default none);
prefer_cells [lo, hi] (pages whose own tables all have lo to hi cells are taken first, the others after them;
default none); serial_ltr_sources (sources whose serial or index column may give an ltr hint; default all);
exclude_batches (pages of these batches are never picked; batch1 always); skip_pages (page ids left out by hand,
e.g. after the eye check of the contact sheets); fallback {kind: kind} (who gets the places of a kind that cannot
be filled; default the nearest kind in the list with the same source); near_share (near repeats across the split,
default 0.4, null for off; see Near repeats below); sources (more page pools for this batch, each a folder
DATA_ROOT/mining/<name> with layout.jsonl, pages.jsonl and images/ and an inventory file
DATA_ROOT/tables/r3/inventory/<name>.jsonl; default none, so the pool is GASTAT and Umm Al-Qura only). A pool
folder without pages.jsonl (the layout scans of the journals and the Algerian gazette) has its pages rendered like
GASTAT pages, and their source tags come from the source's own file list (TAG_FILES: per article for the journals,
with journal, authors, title and CC BY licence for the credit; per issue for the gazette) plus the source's fixed
tags (SOURCE_TAGS).
Options of a kind override max_per_pdf, max_tables_per_page, max_rows, max_cols, max_cells and prefer_cells for that
kind only (null turns a cap off). A kind with the filter listed takes exactly the tables named in its option
tables (inventory table ids <page id>_t<k>, e.g. kept by a person from contact sheets); every other check of a page
still applies. Its option dir (ltr or rtl, only with listed; default none) sets the direction hint of those tables,
for a direction a person saw on the page (tables the layout boxed but no direction filter took, e.g. SAMA tables
whose period column has no year signal); without it they get the hint below. max_per_pdf counts the batch's pages
of a PDF, so a kind with a higher cap may take more pages of a PDF than the others, never fewer. Cells of a
table: rows x columns, rows being the larger of the inventory grid's rows and its text lines (as for max_rows),
columns the grid's; a table without an inventory grid has no known cell count and fails max_cells and prefer_cells.

Direction hint per table, from the inventory's dir_guess (a person confirms every direction later): rtl when the
guess is rtl (right 20 of 20 in the eye check); ltr only when the guess is ltr and a year column, a serial column
(from 1, or headed م / No.) or an index column on the left voted for it (right 5 of 5 for years; the serial and
index signals only for the sources in serial_ltr_sources); everything else is unsure (a label column on the left
alone was right 0 of 11; unsure tables were right to left 18 of 20). A number sequence that does not start at 1 is
not counted as a serial column. The reasons go in table_dir_why.
Eye check of the r3p1 picks (four contact-sheet rounds): every year-column table was ltr; a serial or index column
on the left fired mostly on GASTAT tables of contents (the page-number column on the left; 11 of 11 were really
right to left), so GASTAT ltr_serial picks need the contact sheet before they are kept, and a batch may leave GASTAT
out of serial_ltr_sources (r3b1).

Filters (a page is picked for the kind of one of its tables, the kind's own table): ltr_years and ltr_serial (the
ltr hint and its signal), mirror (label columns on both sides and bilingual), rtl_styled (rtl hint, column_fill
or cell_highlight), rtl_spans (rtl hint, has_spans or multi_header), rtl_totals (rtl hint, totals_row),
rtl_rowheader_plain (rtl hint, a label column on the right and none on the left, no spans and no multi_header),
rtl_arabic_digits (rtl hint, 5 or more Arabic-Indic digits, the inventory's own count), scan (no text layer under
the box). The kind's own table must
have no inventory error, under half of its box marked chart or image by the layout model, upright glyphs (orient
"0", or none known), and at most max_rows rows (grid rows or text lines), max_cols columns and max_cells cells.
A page is never picked when it is in batch1, an excluded batch or skip_pages, has more than max_tables_per_page
table boxes (of the kind it is picked for), has a table with an inventory error or sideways glyphs, has a PDF
/Rotate (no PDF grid, no glyph direction), its boxes are not in crops.py's order, or filters.render_problem fires
on its image. Inside a kind, pages whose own tables fit prefer_cells come first, each group shuffled as below.
All deduped table boxes of a picked page are kept in crops.py's order, so table k is the inventory's k (chart
boxes too: Gemini's not-a-table answer handles them). Kinds are filled in list order; inside a kind the pages are
shuffled (random.Random(f"{seed}:{kind name}")) and the PDFs take turns; pages in skip_pages are passed over
in that order, so a re-pick with more skipped pages replaces only those (and what they displace). At most
max_per_pdf pages per PDF over the whole batch. A page counts its tables that fit the kind towards the kind's
wanted number.

GASTAT pages that are not rendered yet are rendered as the pool was (pypdfium2, scale 200/72, no extra rotation;
data_sources/pick_by_layout.py) to DATA_ROOT/tables/r3/pages/<page id>.png, and their source tags come from
DATA_ROOT/doc9_gastat/manifest.jsonl (matched by PDF stem). A render whose aspect differs from the layout
scan's is refused. Nothing is written into DATA_ROOT/mining/.

Duplicate guard: GASTAT prints the same table in several bulletins and a gazette notice can be repeated in the next
issue, and a group must stay on one side of train/eval. Every table gets a content key from the PDF text layer inside
its box (pdfnumbers.read_words: duplicate bold characters dropped, upright words): the number tokens
(pdfnumbers.tokens_of) reduced to their digits, each written the smaller way of forwards and backwards (some text
layers store numbers back to front), sorted; key "n<count>:" + the first 16 hex digits of the SHA-1 of the list. A
table with fewer than 8 number tokens also needs its Arabic and Latin letter counts (letters of the text layer:
broken in order, stable in count for the same typesetting) and gets the key "n<count>a<arabic>l<latin>:" + the hash
of tokens and counts, but only with at least 40 letters; with fewer, or with no usable text layer (scan, glyph codes,
rotated page), it has no key and is exempt (too little to tell two tables apart; the checker's image hash covers
scans). The grid size is not in the key: the same table printed in another bulletin may be ruled differently; the
token count stands for its size. Keys are cached in DATA_ROOT/tables/r3/inventory/content_keys.jsonl (one row per
table: source, pdf, page, k, box, key, n_tokens, ar, lat, why; appended, the inventory files are never rewritten).
While picking, a page is refused when one of its tables has the key of a table already picked in this batch, or of a
table on a page of exclude_batches or dedupe_batches (default: every DATA_ROOT/tables/r3*/ folder with pages.jsonl
and tables.db, except this batch and folders whose name ends with _copy, _boxes, uitest or phototest); the report
lists every refused page with the table it repeats.

Near repeats: GASTAT prints the same table again in the next edition with a month added or a year dropped, or with
the page break in another place, so the numbers are mostly but not all the same. Each table also gets its number
rows (pdfnumbers.token_rows on the number tokens, each token reduced as for the key) and from them its number pairs:
every two numbers that stand next to each other in a printed row, unordered (so direction and back-to-front text
layers do not matter), distinct. Two tables are a near repeat when both have at least NEAR_MIN_PAIRS (20) pairs and
the pairs they share are at least near_share of the pairs of the larger one. Single numbers are not enough: price
tables hold values from a narrow range, and two different tables of one bulletin shared up to 61% of their distinct
numbers, while their pairs share at most 0.15. Measured on the 308 tables of r3p1 and r3b1 (127 with 20 or more
pairs, 8,001 pairs of tables): 13 pairs share 0.67 to 0.97 (the same price table one edition later, the same time
series with overlapping years, in two series groups for 5 of them), 3 share 0.42 to 0.50 (the same time series
with the page break elsewhere, half the rows the same), the next share 0.34 or less, and no two pages of one PDF
reach 0.2. The default near_share 0.4 sits in that gap. A page is refused when one of its tables is a near repeat of
a table on the other side of the split (picked or seen as above); near repeats on the same side are kept and
listed in the report. near_share null turns the rule off. The number rows are kept in the cache rows ("rows");
a cached row without them is read again from the PDF and appended.

Row of pages.jsonl: the fields of pick.row_for without direction_hint (id, source, pdf, page, kind, reason,
n_tables, rotation, scan, layout_wh, tables_layout, dropped_boxes [], src) plus image, table_dirs {"<k>": "rtl" |
"ltr" | "unsure"}, table_dir_why {"<k>": [reasons]}, table_inventory {"<k>": inventory row with styled = its
style list}, group, group_name and split (r3_export.group_of, split_of with record=False).
pick_report.md counts pages and tables per kind, every table on the picked pages by what the inventory says, and
their cells (median, 90th percentile, max, total).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from . import filters, pdfnumbers, r3_export
from .common import DATA, SOURCES, add_cfg_args, batch_dir, load_cfg, load_pages, read_jsonl, to_data_rel, write_jsonl
from .r3_inventory import OUT, crop_order, page_id

PAGES = DATA / "tables" / "r3" / "pages"
DPI = 200
SRC_KEYS = ("usage", "official", "notice", "notice_ar", "page_url", "source_url", "title", "issue", "date",
            "source_name", "journal", "authors", "licence")
TAG_FILES = {"journals": DATA / "doc7_journals" / "manifest.jsonl", "joradp": DATA / "doc5_joradp" / "manifest.json"}
SOURCE_TAGS = {
    "journals": {"usage": "attribution", "official": False,
                 "source_name": "Arabic open-access journals, CC BY (via DOAJ)"},
    "joradp": {"usage": "open", "official": False, "licence": "Algerian Ordinance 03-05 art. 11: laws, regulations "
               "and decisions are not protected",
               "source_name": "Official Journal of the Algerian Republic (joradp.dz)",
               "notice": "Source: Official Journal of the Algerian Republic (joradp.dz). Pages were re-rendered and "
                         "labelled for OCR training. This is not the official text, and the labels may contain "
                         "errors."},
}
LTR_YEARS = {"year column on the left -> ltr"}
LTR_SERIAL = {"serial column on the left -> ltr", "serial column (header م/No.) on the left -> ltr",
              "index column (numbers or codes going up) on the left -> ltr"}
DROP = ("tid", "pid", "source", "pdf", "page", "page_id", "group", "sample", "weight", "layout_wh", "seconds",
        "page_seconds", "in_batch1", "in_batch2", "rotation")
DEFAULTS = {"max_per_pdf": 2, "max_tables_per_page": 3, "max_rows": 45, "max_cols": 14, "max_cells": None,
            "prefer_cells": None, "serial_ltr_sources": None, "exclude_batches": [], "skip_pages": [], "fallback": {},
            "dedupe_batches": None, "near_share": 0.4, "sources": [], "tables": None, "dir": None}
NOT_DEDUPE = ("_copy", "_boxes", "uitest", "phototest")
MIN_TOKENS = 8
MIN_LETTERS = 40
NEAR_MIN_PAIRS = 20
ARABIC = re.compile(r"[\u0621-\u064a\u0671-\u06d3\ufb50-\ufdff\ufe70-\ufefc]")
LATIN = re.compile(r"[A-Za-z]")
KIND_KEYS = ("max_per_pdf", "max_tables_per_page", "max_rows", "max_cols", "max_cells", "prefer_cells", "tables",
             "dir")


def hint(r: dict, serial_sources: list[str] | None = None) -> tuple[str, list[str], str | None]:
    """(direction hint, reasons, ltr signal "years" or "serial"); the serial signal only counts for a source in
    serial_sources (None = every source)."""
    ev = list(r.get("dir_evidence") or [])
    g = r.get("dir_guess")
    if g == "rtl":
        return "rtl", [f"inventory guess rtl: {e}" for e in ev], None
    if g == "ltr":
        if LTR_YEARS & set(ev):
            return "ltr", [f"inventory guess ltr: {e}" for e in ev], "years"
        if LTR_SERIAL & set(ev) and (serial_sources is None or r.get("source") in serial_sources):
            return "ltr", [f"inventory guess ltr: {e}" for e in ev], "serial"
        if LTR_SERIAL & set(ev):
            return "unsure", ["inventory guessed ltr from a serial or index column on the left, not used for this "
                              "source (tables of contents)"] + ev, None
        return "unsure", ["inventory guessed ltr without a year, serial or index column on the left (a label column "
                          "alone was right 0 of 11)"] + ev, None
    return "unsure", [f"inventory: {e}" for e in ev] or ["inventory: no signal"], None


def is_mirror(r: dict) -> bool:
    return bool(r.get("stub_both") and r.get("bilingual"))


def styled_new(r: dict) -> bool:
    return bool({"column_fill", "cell_highlight"} & set(r.get("style") or []))


def spans(r: dict) -> bool:
    return bool(r.get("has_spans") or r.get("multi_header"))


def ar_digits(r: dict) -> bool:
    return (r.get("ar_digits") or 0) >= 5


def rowheader_plain(r: dict) -> bool:
    return bool(r.get("stub_right") and not r.get("stub_left") and not spans(r))


FILTERS = {
    "ltr_years": lambda r, h: h[0] == "ltr" and h[2] == "years",
    "ltr_serial": lambda r, h: h[0] == "ltr" and h[2] == "serial",
    "mirror": lambda r, h: is_mirror(r),
    "rtl_styled": lambda r, h: h[0] == "rtl" and styled_new(r),
    "rtl_spans": lambda r, h: h[0] == "rtl" and spans(r),
    "rtl_totals": lambda r, h: h[0] == "rtl" and r.get("totals_row") is True,
    "rtl_rowheader_plain": lambda r, h: h[0] == "rtl" and rowheader_plain(r),
    "rtl_arabic_digits": lambda r, h: h[0] == "rtl" and ar_digits(r),
    "scan": lambda r, h: r.get("scan") is True,
}


def size(r: dict) -> tuple[int, int]:
    g = r.get("grid") or {}
    rows = max(g.get("n_rows") or 0, (r.get("n_body_lines") or 0) + (r.get("n_header_lines") or 0))
    return rows, g.get("n_cols") or 0


def cells(r: dict) -> int | None:
    rows, cols = size(r)
    return rows * cols if r.get("grid") and cols else None


def sideways(r: dict) -> bool:
    return r.get("orient") not in ("0", None)


def own_ok(r: dict, kc: dict) -> bool:
    rows, cols = size(r)
    n = cells(r)
    return not r.get("error") and (r.get("chart_overlap") or 0) <= 0.5 and not sideways(r) \
        and (kc["max_rows"] is None or rows <= kc["max_rows"]) and (kc["max_cols"] is None or cols <= kc["max_cols"]) \
        and (kc["max_cells"] is None or (n is not None and n <= kc["max_cells"]))


def preferred(rows: list[dict], ks: list[int], kc: dict) -> bool:
    if not kc["prefer_cells"]:
        return True
    lo, hi = kc["prefer_cells"]
    return all(cells(r) is not None and lo <= cells(r) <= hi for r in rows if r["k"] in ks)


def kind_cfg(kind: list, pc: dict) -> dict:
    extra = kind[4] if len(kind) > 4 else {}
    unknown = set(extra) - set(KIND_KEYS)
    if unknown:
        raise SystemExit(f"kind {kind[0]}: unknown options {', '.join(sorted(unknown))} "
                         f"(known: {', '.join(KIND_KEYS)})")
    return {**{k: pc[k] for k in KIND_KEYS}, **extra}


def page_static_problem(rows: list[dict], pc: dict) -> str | None:
    if len(rows) > pc["max_tables_per_page"]:
        return "more than max_tables_per_page table boxes"
    if any(r.get("error") for r in rows):
        return "a table has an inventory error"
    if any(sideways(r) for r in rows):
        return "a table has sideways glyphs"
    if rows[0].get("rotation"):
        return "PDF /Rotate"
    boxes = [r["box"] for r in rows]
    if crop_order(boxes) != boxes:
        return "boxes are not in crops.py order"
    return None


def manifest_tags() -> dict[str, dict]:
    out = {}
    for r in read_jsonl(r3_export.MANIFEST):
        if r.get("file"):
            out[Path(r["file"]).stem] = r
    return out


def file_tags(source: str) -> dict[str, dict]:
    """PDF stem -> source tags of a pool without pages.jsonl, from TAG_FILES and SOURCE_TAGS."""
    base = SOURCE_TAGS.get(source, {})
    path = TAG_FILES.get(source)
    out: dict[str, dict] = {}
    if path is None or not path.exists():
        return out
    if source == "joradp":
        for stem, r in json.load(open(path))["issues"].items():
            out[stem] = {**base, "source_url": r.get("url"), "issue": r.get("issue"), "date": r.get("year")}
        return out
    for r in read_jsonl(path):
        if r.get("file"):
            authors = ", ".join(r.get("authors") or [])
            out[Path(r["file"]).stem] = {
                **base, "journal": r.get("journal"), "authors": authors, "title": r.get("title"),
                "date": r.get("year"), "licence": r.get("license"), "page_url": r.get("article_url"),
                "source_url": r.get("pdf_url"),
                "notice": f"Source: {authors}, \"{r.get('title')}\", {r.get('journal')} ({r.get('year')}), "
                          f"{r.get('license')}. Pages were re-rendered and labelled for OCR training; the labels may "
                          f"contain errors."}
    return out


class Pool:
    """Pages of the inventory with what is needed to write their rows, rendering GASTAT pages on demand."""

    def __init__(self, render_cfg: dict):
        self.render_cfg = render_cfg
        self.mined = {s: load_pages(s) if (SOURCES[s] / "pages.jsonl").exists() else {} for s in SOURCES}
        self.layout: dict[tuple, dict] = {}
        for s in SOURCES:
            for line in open(SOURCES[s] / "layout.jsonl"):
                L = json.loads(line)
                self.layout[(s, L["pdf"], L["page"])] = L
        self._tags: dict[str, dict] | None = None
        self._file_tags: dict[str, dict] = {}
        self.problems: dict[str, str | None] = {}

    def tags(self, source: str = "gastat") -> dict[str, dict]:
        if source in TAG_FILES:
            if source not in self._file_tags:
                self._file_tags[source] = file_tags(source)
            return self._file_tags[source]
        if self._tags is None:
            self._tags = manifest_tags()
        return self._tags

    def page(self, r: dict) -> SimpleNamespace:
        """What filters.render_problem and the row need: rec (source tags, scan), text_chars, image_path, pdf, page."""
        src, pid = r["source"], r["pid"]
        L = self.layout[(src, r["pdf"], r["page"])]
        p = self.mined[src].get(pid)
        if p:
            return SimpleNamespace(id=pid, source=src, pdf=p.pdf, page=p.page, rec=p.rec, text_chars=p.text_chars,
                                   image_path=p.image_path, rotation=L.get("rotation", 0), lw=L["w"], lh=L["h"])
        tags = self.tags(src).get(Path(r["pdf"]).stem, {})
        rec = {**{k: tags[k] for k in SRC_KEYS if tags.get(k) is not None}, "scan": L.get("text_chars", 0) == 0}
        return SimpleNamespace(id=pid, source=src, pdf=str(DATA / r["pdf"]), page=r["page"], rec=rec,
                               text_chars=L.get("text_chars", 0), image_path=PAGES / f"{pid}.png",
                               rotation=L.get("rotation", 0), lw=L["w"], lh=L["h"])

    def problem(self, r: dict) -> str | None:
        """Renders the page when needed, then checks its size and filters.render_problem (once per page)."""
        pid = r["pid"]
        if pid in self.problems:
            return self.problems[pid]
        p = self.page(r)
        out = None
        if not p.image_path.exists():
            out = render(p)
        if out is None:
            import cv2
            im = cv2.imread(str(p.image_path), cv2.IMREAD_GRAYSCALE)
            if im is None:
                out = "page image does not open"
            elif abs(im.shape[1] / im.shape[0] - p.lw / p.lh) > 0.01:
                out = f"page image {im.shape[1]}x{im.shape[0]} does not match the layout {p.lw}x{p.lh}"
            else:
                out = filters.render_problem(p, self.render_cfg)
        self.problems[pid] = out
        return out


def render(p) -> str | None:
    import pypdfium2 as pdfium
    PAGES.mkdir(parents=True, exist_ok=True)
    pdf = pdfium.PdfDocument(str(p.pdf))
    try:
        tmp = p.image_path.with_suffix(".tmp.png")
        pdf[p.page - 1].render(scale=DPI / 72).to_pil().convert("RGB").save(tmp)
        tmp.replace(p.image_path)
    except Exception as e:
        return f"render failed: {str(e)[:120]}"
    finally:
        pdf.close()
    return None


def content_key(words: list[dict]) -> dict:
    """The content key of a table from the words of its text layer (see the module doc)."""
    toks = sorted(min(k, k[::-1]) for k in (pdfnumbers.key_of(w["text"]) for w in pdfnumbers.tokens_of(words)) if k)
    text = "".join(w["text"] for w in words)
    ar, lat = len(ARABIC.findall(text)), len(LATIN.findall(text))
    out = {"n_tokens": len(toks), "ar": ar, "lat": lat, "key": None, "why": ""}
    if len(toks) >= MIN_TOKENS:
        out["key"] = f"n{len(toks)}:" + hashlib.sha1("|".join(toks).encode()).hexdigest()[:16]
    elif ar + lat >= MIN_LETTERS:
        out["key"] = f"n{len(toks)}a{ar}l{lat}:" + hashlib.sha1(f"{'|'.join(toks)}|{ar}|{lat}".encode()).hexdigest()[:16]
    else:
        out["why"] = f"fewer than {MIN_TOKENS} numbers and {MIN_LETTERS} letters"
    return out


def number_rows(rows: list[list[str]]) -> list[list[str]]:
    """Rows of number tokens reduced to their digits, each the smaller way of forwards and backwards."""
    return [[min(k, k[::-1]) for k in (pdfnumbers.key_of(t) for t in r) if k] for r in rows]


def number_pairs(rows: list[list[str]]) -> set[str]:
    """Distinct unordered pairs of numbers next to each other in a row."""
    return {"|".join(sorted(p)) for r in rows for p in zip(r, r[1:])}


def rows_of(words: list[dict]) -> list[list[str]]:
    """Number rows of a table from the positioned words of its text layer."""
    return number_rows([[t["text"] for t in r] for r in pdfnumbers.token_rows(pdfnumbers.tokens_of(words))])


class Near:
    """Tables seen so far by their number pairs, to find near repeats of a new one (see the module doc)."""

    def __init__(self, share: float):
        self.share, self.seen, self.index = share, [], defaultdict(list)

    def add(self, pairs: set[str], name: str, side) -> None:
        if len(pairs) < NEAR_MIN_PAIRS:
            return
        for p in pairs:
            self.index[p].append(len(self.seen))
        self.seen.append((len(pairs), name, side))

    def match(self, pairs: set[str]) -> list[tuple[float, str, object]]:
        """[(share, name, side)] of the seen tables this one nearly repeats, highest share first."""
        if len(pairs) < NEAR_MIN_PAIRS:
            return []
        common: Counter = Counter(i for p in pairs for i in self.index.get(p, ()))
        out = [(n / max(len(pairs), self.seen[i][0]), self.seen[i][1], self.seen[i][2]) for i, n in common.items()]
        return sorted((m for m in out if m[0] >= self.share), key=lambda m: -m[0])


class Keys:
    """Content keys of tables, read from the cache file and computed from the PDF when missing (then appended)."""

    def __init__(self, path: Path | None = None):
        self.path = path or OUT / "content_keys.jsonl"
        self.rows = {self.ident(r["pdf"], r["page"], r["box"]): r for r in read_jsonl(self.path)}

    @staticmethod
    def ident(pdf: str, page: int, box) -> tuple:
        return to_data_rel(pdf), page, tuple(round(v, 1) for v in box)

    def of(self, source: str, pdf: str, page: int, k: int, box, layout_wh, scan: bool) -> dict:
        i = self.ident(pdf, page, box)
        if i in self.rows and "rows" in self.rows[i]:
            return self.rows[i]
        if scan:
            words, why = [], "scan"
        else:
            try:
                words, why = pdfnumbers.read_words(str(DATA / i[0]), page, box, layout_wh)
            except Exception as e:
                words, why = [], f"error: {str(e)[:80]}"
        rec = {"source": source, "pdf": i[0], "page": page, "k": k, "box": list(i[2]),
               **(content_key(words) if not why else {"n_tokens": 0, "ar": 0, "lat": 0, "key": None, "why": why}),
               "rows": rows_of(words) if not why else []}
        self.rows[i] = rec
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def page(self, row: dict) -> list[dict]:
        """Keys of every table of a pages.jsonl row."""
        return [self.of(row["source"], row["pdf"], row["page"], k, b, row["layout_wh"], bool(row.get("scan")))
                for k, b in enumerate(row["tables_layout"])]


def dedupe_batches(batch: str, names: list[str] | None) -> list[str]:
    """The batches whose tables a new pick must not repeat: the setting, or every R3 batch folder (see the doc)."""
    if names is not None:
        return [n for n in names if n != batch]
    return sorted(d.name for d in (DATA / "tables").glob("r3*") if d.is_dir() and d.name != batch and
                  (d / "pages.jsonl").exists() and (d / "tables.db").exists() and not d.name.endswith(NOT_DEDUPE))


def earlier_pages(batch: str, names: list[str]) -> set:
    return {r["id"] for b in {"batch1", *names} - {batch} for r in read_jsonl(DATA / "tables" / b / "pages.jsonl")}


def inventory() -> dict[str, list[dict]]:
    """Inventory rows by page id (the inventory's page_id field is set only for pages rendered in the mining pool)."""
    pages: dict[str, list[dict]] = defaultdict(list)
    for s in SOURCES:
        for r in read_jsonl(OUT / f"{s}.jsonl"):
            r["pid"] = page_id(r["source"], r["pdf"], r["page"])
            pages[r["pid"]].append(r)
    for rows in pages.values():
        rows.sort(key=lambda r: r["k"])
    return pages


def turns(cands: list, rng: random.Random) -> list:
    """Shuffled, then the PDFs take turns."""
    cands = sorted(cands, key=lambda c: c[0])
    rng.shuffle(cands)
    by_pdf: dict[str, list] = defaultdict(list)
    for c in cands:
        by_pdf[c[1]].append(c)
    out = []
    while any(by_pdf.values()):
        for k in list(by_pdf):
            if by_pdf[k]:
                out.append(by_pdf[k].pop(0))
    return out


def row_for(pool: Pool, rows: list[dict], kind: str, filt: str, ks: list[int], serial_sources=None,
            set_dir: str | None = None) -> dict:
    p = pool.page(rows[0])
    dirs, why, inv = {}, {}, {}
    for r in rows:
        h = hint(r, serial_sources)
        if set_dir and r["k"] in ks:
            h = (set_dir, [f"set by a person for the listed table (kind option dir): {set_dir}"] +
                 [f"inventory: {e}" for e in r.get("dir_evidence") or []])
        dirs[str(r["k"])], why[str(r["k"])] = h[0], h[1]
        inv[str(r["k"])] = {**{k: v for k, v in r.items() if k not in DROP}, "styled": r.get("style") or []}
    row = {"id": p.id, "source": p.source, "pdf": p.pdf, "page": p.page, "kind": kind,
           "reason": f"{filt}: table {', '.join(str(k) for k in ks)}", "n_tables": len(rows), "rotation": p.rotation,
           "scan": bool(p.rec.get("scan")) or p.text_chars == 0, "layout_wh": [p.lw, p.lh],
           "tables_layout": [[round(v, 1) for v in r["box"]] for r in rows], "dropped_boxes": [],
           "src": {k: p.rec.get(k) for k in SRC_KEYS if p.rec.get(k) is not None}, "image": str(p.image_path),
           "table_dirs": dirs, "table_dir_why": why, "table_inventory": inv}
    g, name = r3_export.group_of(row)
    row.update(group=g, group_name=name, split=r3_export.split_of(g, r3_export.SPLITS, record=False))
    return row


def pick(batch: str, cfg: dict) -> list[dict]:
    pc = {**DEFAULTS, **(cfg.get("r3_pick") or {})}
    for s in pc["sources"]:
        SOURCES.setdefault(s, DATA / "mining" / s)
    kinds = [list(k) for k in pc["kinds"]]
    for k in kinds:
        if k[3] not in FILTERS and k[3] != "listed":
            raise SystemExit(f"unknown filter {k[3]!r} (known: {', '.join(FILTERS)}, listed)")
    kcs = [kind_cfg(k, pc) for k in kinds]
    for k, kc in zip(kinds, kcs):
        if k[3] == "listed" and not kc["tables"]:
            raise SystemExit(f"kind {k[0]}: the filter listed needs the option tables")
        if kc["dir"] not in (None, "ltr", "rtl") or (kc["dir"] and k[3] != "listed"):
            raise SystemExit(f"kind {k[0]}: the option dir is ltr or rtl, and only with the filter listed")
        kc["tables"] = set(kc["tables"] or ())
    ser = pc["serial_ltr_sources"]
    inv = inventory()
    excluded = earlier_pages(batch, pc["exclude_batches"])
    skip = set(pc["skip_pages"])
    pool = Pool(cfg["filters"]["render"])
    left: Counter = Counter()
    static = {}
    most = {**pc, "max_tables_per_page": max(kc["max_tables_per_page"] for kc in kcs)}
    for pid, rows in inv.items():
        why = "page of an excluded batch" if pid in excluded else page_static_problem(rows, most)
        static[pid] = why
        if why:
            left[why] += 1
    keys = Keys()
    seen: dict[str, str] = {}
    near = Near(pc["near_share"]) if pc["near_share"] else None
    for b in sorted(set(pc["exclude_batches"]) | set(dedupe_batches(batch, pc["dedupe_batches"])) - {batch}):
        for row in read_jsonl(DATA / "tables" / b / "pages.jsonl"):
            if not row.get("tables_layout") or not row.get("layout_wh"):
                continue
            for k, kr in enumerate(keys.page(row)):
                if kr["key"]:
                    seen.setdefault(kr["key"], f"{b}: {row['id']}_t{k}")
                if near:
                    near.add(number_pairs(kr["rows"]), f"{b}: {row['id']}_t{k}", row.get("split"))
    refused: list[tuple[str, str]] = []
    near_kept: list[tuple[str, str]] = []
    taken: dict[str, dict] = {}
    per_pdf: Counter = Counter()
    got: Counter = Counter()
    queue: dict[str, list] = {}
    for (name, source, _, filt, *_), kc in zip(kinds, kcs):
        cands, later = [], []
        for pid, rows in inv.items():
            if rows[0]["source"] != source or static[pid] or len(rows) > kc["max_tables_per_page"]:
                continue
            ks = [r["k"] for r in rows if (r["tid"] in kc["tables"] if filt == "listed" else
                                           FILTERS[filt](r, hint(r, ser))) and own_ok(r, kc)]
            if ks:
                (cands if preferred(rows, ks, kc) else later).append((pid, rows[0]["pdf"], ks))
        rng = random.Random(f"{pc['seed']}:{name}")
        queue[name] = turns(cands, rng) + turns(later, rng)
    found = Counter({name: len(q) for name, q in queue.items()})

    def fill(i: int, n: int) -> int:
        name, _, _, filt, *_ = kinds[i]
        start = got[name]
        while got[name] - start < n and queue[name]:
            pid, pdf, ks = queue[name].pop(0)
            if pid in taken or per_pdf[pdf] >= kcs[i]["max_per_pdf"]:
                continue
            why = "skip_pages" if pid in skip else pool.problem(inv[pid][0])
            if why:
                left[why.split(":")[0]] += 1
                continue
            row = row_for(pool, inv[pid], name, filt, ks, ser, kcs[i]["dir"])
            krs = keys.page(row)
            mine = [(k, kr["key"]) for k, kr in enumerate(krs) if kr["key"]]
            twin = next(((k, seen[key]) for k, key in mine if key in seen), None)
            if twin:
                left["a table repeats one already picked"] += 1
                refused.append((f"{pid}_t{twin[0]}", twin[1]))
                continue
            pairs = [number_pairs(kr["rows"]) for kr in krs]
            close = [(k, m) for k, p in enumerate(pairs) for m in (near.match(p) if near else [])]
            across = next(((k, m) for k, m in close if m[2] != row["split"]), None)
            if across:
                left["a table nearly repeats one on the other side of the split"] += 1
                refused.append((f"{pid}_t{across[0]}", f"{across[1][1]} ({across[1][0]:.0%} of the number pairs, "
                                                       f"{across[1][2]} against {row['split']})"))
                continue
            near_kept.extend((f"{pid}_t{k}", f"{m[1]} ({m[0]:.0%} of the number pairs, both {m[2]})") for k, m in close)
            for k, key in mine:
                seen.setdefault(key, f"{batch}: {pid}_t{k}")
            if near:
                for k, p in enumerate(pairs):
                    near.add(p, f"{batch}: {pid}_t{k}", row["split"])
            taken[pid] = row
            per_pdf[pdf] += 1
            got[name] += len(ks)
        return got[name] - start

    moved = []
    for i, (name, _, n, *_) in enumerate(kinds):
        fill(i, n)
    for i, (name, source, n, *_) in enumerate(kinds):
        short = n - got[name]
        if short <= 0:
            continue
        to = pc["fallback"].get(name)
        order = [j for j in sorted(range(len(kinds)), key=lambda j: abs(j - i)) if j != i and
                 (kinds[j][0] == to if to else kinds[j][1] == source)]
        for j in order:
            n_got = fill(j, short)
            if n_got:
                moved.append((name, kinds[j][0], n_got))
                short -= n_got
            if short <= 0:
                break
    rows = sorted(taken.values(), key=lambda r: ([k[0] for k in kinds].index(r["kind"]), r["id"]))
    report(batch, pc, kinds, rows, got, found, moved, left, inv, refused, near_kept)
    return rows


def spread(values: list[int]) -> str:
    if not values:
        return "none"
    v = sorted(values)
    mid = v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2
    return f"median {mid:g}, 90th percentile {v[min(len(v) - 1, int(0.9 * len(v)))]}, max {v[-1]}, total {sum(v)}"


def report(batch, pc, kinds, rows, got, found, moved, left, inv, refused=(), near_kept=()) -> None:
    by_kind = Counter(r["kind"] for r in rows)
    tables = [(r, t) for r in rows for t in inv[r["id"]]]
    n_kind_tables = Counter(r["kind"] for r, _ in tables)
    lines = [f"# {batch}: R3 page pick (seed {pc['seed']}, from the R3 inventory)", "",
             "| Kind | Source | Filter | Tables wanted | Kind tables got | Pages | All tables on the pages | "
             "Candidate pages |", "|---|---|---|---|---|---|---|---|"]
    for name, source, n, filt, *_ in kinds:
        lines.append(f"| {name} | {source} | {filt} | {n} | {got[name]} | {by_kind[name]} | {n_kind_tables[name]} | "
                     f"{found[name]} |")
    groups = {r["group"]: r["split"] for r in rows}
    ev = sum(1 for s in groups.values() if s == "eval")
    lines += ["", f"Pages {len(rows)}, tables {len(tables)}, PDFs {len({r['pdf'] for r in rows})}, groups "
              f"{len(groups)} ({ev} eval, {len(groups) - ev} train; split read from the registry or drawn, not "
              f"recorded). Eval pages {sum(r['split'] == 'eval' for r in rows)}, eval tables "
              f"{sum(len(inv[r['id']]) for r in rows if r['split'] == 'eval')}.",
              f"Pages rendered for this pick (not in the mining pool): "
              f"{sum(1 for r in rows if str(PAGES) in r['image'])}. Excluded batches: "
              f"{', '.join(sorted({'batch1', *pc['exclude_batches']}))}; skip_pages: {len(pc['skip_pages'])}."]
    if moved:
        lines += [""] + [f"Kind {a} could not be filled: {n} of its places went to {b}." for a, b, n in moved]
    short = [(k[0], k[2] - got[k[0]]) for k in kinds if got[k[0]] < k[2]]
    for name, n in short:
        if not any(a == name for a, _, _ in moved):
            lines.append(f"Kind {name} is {n} tables short and no other kind could take its places.")
    known = [cells(t) for _, t in tables if cells(t) is not None]
    own = [cells(t) for r, t in tables if cells(t) is not None and t["k"] in kind_tables(r)]
    lines += ["", f"Cells per table (inventory rows x columns): all tables on the pages {spread(known)} "
              f"({len(tables) - len(known)} without a known size); the kinds' own tables {spread(own)}."]
    count = Counter()
    for r, t in tables:
        h = r["table_dirs"][str(t["k"])]
        count[f"hint {h}"] += 1
        for label, ok in (("mirror (label columns both sides, bilingual)", is_mirror(t)),
                          ("label columns both sides (any)", t.get("stub_both")), ("bilingual", t.get("bilingual")),
                          ("styled, kinds R3 lacks (column_fill or cell_highlight)", styled_new(t)),
                          ("spans or multi_header", spans(t)), ("Arabic-Indic digits (5+)", ar_digits(t)),
                          ("scan (no text layer)", t.get("scan")), ("row_header", t.get("row_header")),
                          ("totals_row", t.get("totals_row")), ("٬ or ٫", t.get("has_ar_thousands") or
                                                                t.get("has_ar_decimal")),
                          ("% sign", t.get("has_percent")), ("chart or image over 50% (not the kind's table)",
                                                             (t.get("chart_overlap") or 0) > 0.5),
                          ("long (30+ rows)", t.get("long"))):
            if ok:
                count[label] += 1
    lines += ["", "Every table on the picked pages, by what the inventory says (a table counts in every line it "
              "fits):", "", "| | tables |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in sorted(count.items(), key=lambda kv: (not kv[0].startswith("hint"), kv[0]))]
    lines += ["", "Sources: " + ", ".join(f"{s} {n} pages" for s, n in Counter(r["source"] for r in rows).items()),
              "", "Pages left out while picking (counted once per check that refused them):", "",
              "| Why | Pages |", "|---|---|"] + [f"| {k} | {v} |" for k, v in left.most_common()]
    lines += ["", f"Duplicate guard (content keys, batches {', '.join(dedupe_batches(batch, pc['dedupe_batches'])) or 'none'}"
              f" and exclude_batches): {len(refused)} pages refused."]
    lines += [f"- {a} repeats {b}" for a, b in refused]
    if pc["near_share"]:
        lines += ["", f"Near repeats on the same side of the split (at least {pc['near_share']:.0%} of the number pairs"
                      f" shared, kept): {len(near_kept)}."] + [f"- {a} nearly repeats {b}" for a, b in near_kept]
    (batch_dir(batch) / "pick_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def kind_tables(row: dict) -> set[int]:
    """The kind's own tables of a pages.jsonl row (its reason "<filter>: table 0, 2")."""
    return {int(k) for k in row["reason"].split(": table ")[1].split(", ")}


def sheets(batch: str, cfg: dict) -> list[Path]:
    """Contact sheets of every table on the picked pages, cut with crops.py's margin, 20 per sheet, labelled with
    the table id, kind (* = the kind's own table), direction hint and split."""
    import cv2
    from .r3_inventory import contact_sheet
    cc = cfg["crops"]
    bd = batch_dir(batch)
    items = []
    for pg in read_jsonl(bd / "pages.jsonl"):
        img = cv2.imread(pg["image"])
        H, W = img.shape[:2]
        sx, sy = W / pg["layout_wh"][0], H / pg["layout_wh"][1]
        own = kind_tables(pg)
        for k, b in enumerate(pg["tables_layout"]):
            x0, y0, x1, y1 = b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy
            mx = max(cc["margin_min_px"], cc["margin_share"] * (x1 - x0))
            my = max(cc["margin_min_px"], cc["margin_share"] * (y1 - y0))
            crop = img[int(max(0, y0 - my)):int(min(H, y1 + my)), int(max(0, x0 - mx)):int(min(W, x1 + mx))]
            label = f"{pg['kind']}{'*' if k in own else ''} {pg['table_dirs'][str(k)]} {pg['split']}"
            items.append((f"{len(items) + 1}. {pg['id']}_t{k}", label, crop))
    out = []
    for f in bd.glob("pick_sheet_*.png"):
        f.unlink()
    for i in range(0, len(items), 20):
        p = bd / f"pick_sheet_{i // 20 + 1}.png"
        contact_sheet(items[i:i + 20], p)
        out.append(p)
    print(f"{len(items)} tables on {len(out)} sheets: {', '.join(str(p) for p in out)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--sheets", action="store_true", help="only make the contact sheets of the picked tables")
    add_cfg_args(ap)
    a = ap.parse_args()
    cfg = load_cfg(a.batch, a.sets)
    if a.sheets:
        sheets(a.batch, cfg)
        return
    rows = pick(a.batch, cfg)
    write_jsonl(batch_dir(a.batch) / "pages.jsonl", rows)


if __name__ == "__main__":
    main()
