"""Words and numbers from the PDF text layer inside a box. Arabic letters in these PDFs are often stored in
visual order or broken, so only positions and digits are trusted, never Arabic text."""
from __future__ import annotations

import re

AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
NUM = re.compile(r"[\d٠-٩۰-۹]+(?:[.,٫٬][\d٠-٩۰-۹]+)*")


def digits_key(tok: str) -> str:
    """A number reduced to its digits (Latin), for matching only. Labels keep the printed form."""
    return re.sub(r"\D", "", tok.translate(AR_DIGITS))


def numbers(text: str) -> list[str]:
    return [digits_key(m) for m in NUM.findall(text or "") if digits_key(m)]


class open_page:
    """pdfplumber page; when pdfminer cannot parse the page (some gazette fonts), the PDF is repaired with
    Ghostscript first (pdfplumber repair=True) and parsed again."""

    def __init__(self, pdf_path: str, page_no: int):
        self.path, self.no, self.pdf = pdf_path, page_no, None

    def __enter__(self):
        import pdfplumber
        self.pdf = pdfplumber.open(self.path, pages=[self.no])
        pg = self.pdf.pages[0]
        try:
            pg.chars  # forces parsing
        except Exception:
            self.pdf.close()
            self.pdf = pdfplumber.open(self.path, pages=[self.no], repair=True)
            pg = self.pdf.pages[0]
        return pg

    def __exit__(self, *exc):
        if self.pdf:
            self.pdf.close()


def words_in_box(pdf_path: str, page_no: int, box, layout_wh) -> tuple[list[dict], bool]:
    """pdfplumber words inside a layout-pixel box: [{text, x0, x1, top, bottom}] in layout pixels.
    Second value is False when the page is rotated (positions not comparable) or has no text layer."""
    lw, lh = layout_wh
    with open_page(pdf_path, page_no) as pg:
        if (pg.rotation or 0) % 360:
            return [], False
        sx, sy = float(pg.width) / lw, float(pg.height) / lh
        bb = (max(0, box[0] * sx), max(0, box[1] * sy), min(pg.width, box[2] * sx), min(pg.height, box[3] * sy))
        try:
            ws = pg.crop(bb).extract_words(keep_blank_chars=False, use_text_flow=False)
        except Exception:
            return [], False
    out = [{"text": w["text"], "x0": w["x0"] / sx, "x1": w["x1"] / sx, "top": w["top"] / sy,
            "bottom": w["bottom"] / sy} for w in ws]
    return out, bool(out)


def number_rows(words: list[dict], tol: float = 0.6) -> list[list[dict]]:
    """Numbers grouped into printed rows by vertical overlap, each row sorted left to right."""
    nums = []
    for w in words:
        k = digits_key(w["text"])
        if k and NUM.fullmatch(w["text"].strip("()%-–")):
            nums.append({**w, "key": k})
    nums.sort(key=lambda w: (w["top"] + w["bottom"]) / 2)
    rows: list[list[dict]] = []
    for w in nums:
        h = max(1.0, w["bottom"] - w["top"])
        if rows and abs((rows[-1][-1]["top"] + rows[-1][-1]["bottom"]) / 2 - (w["top"] + w["bottom"]) / 2) < tol * h:
            rows[-1].append(w)
        else:
            rows.append([w])
    return [sorted(r, key=lambda w: w["x0"]) for r in rows]
