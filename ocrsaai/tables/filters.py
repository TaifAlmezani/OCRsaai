"""Checks that run before a page is picked, so pages and boxes that cannot be labelled never reach the models.

render_problem: the PDF draws some text with fonts it does not embed (CID fonts such as TraditionalArabic),
  and the renderer leaves those glyphs out, so the page image misses text the PDF has. Measured per text
  object: no ink in the page image where the object sits. A misplaced text layer (common in Umm Al-Qura
  issues) also leaves boxes empty, but for embedded fonts too, so only non-embedded objects are counted.
  Batch 1: gastat 72dffd67 p2 (page numbers missing) and p6 (only brackets drawn): 100% and 93% missing;
  40 random table pages: no non-embedded fonts at all.
chart_boxes: table boxes the layout model also marks as a chart or image (9 of the 13 charts in batch 1,
  no real table). The rest is left to Gemini, which may answer "not a table".
"""
from __future__ import annotations

import ctypes


def _obj_text(R, obj, tp) -> str:
    n = R.FPDFTextObj_GetText(obj.raw, tp.raw, None, 0)
    if n <= 2:
        return ""
    buf = (ctypes.c_ushort * (n // 2 + 1))()
    R.FPDFTextObj_GetText(obj.raw, tp.raw, buf, n)
    return bytes(buf).decode("utf-16-le", errors="ignore").split("\x00")[0]


def ink_stats(page) -> dict | None:
    """For the top-level text objects of a born-digital page (objects inside forms have form coordinates):
    {"embedded": [n, missing], "nonembedded": [n, missing]}, where missing = no ink in the page image where
    the object sits. None for scans, rotated pages or a missing image."""
    import cv2
    import numpy as np
    import pypdfium2 as pdfium
    import pypdfium2.raw as R

    from .common import local
    if page.rec.get("scan") or page.text_chars == 0:
        return None
    img = cv2.imread(str(page.image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    H, W = img.shape
    out = {"embedded": [0, 0], "nonembedded": [0, 0]}
    pdf = pdfium.PdfDocument(str(local(page.pdf)))
    try:
        pg = pdf[page.page - 1]
        if pg.get_rotation():
            return None
        pw, ph = pg.get_size()
        tp = pg.get_textpage()
        for obj in pg.get_objects(filter=[R.FPDF_PAGEOBJ_TEXT], max_depth=1):
            f = R.FPDFTextObj_GetFont(obj.raw)
            if not f:
                continue
            if not _obj_text(R, obj, tp).strip():
                continue  # empty or space-only objects draw nothing anyway
            l, b, r, t = obj.get_bounds()
            if t - b < 1:  # fonts without metrics give flat bounds: use the font size around the baseline
                fs = ctypes.c_float()
                R.FPDFTextObj_GetFontSize(obj.raw, fs)
                b, t = b - 0.3 * fs.value, b + 0.9 * fs.value
            x0, x1 = int(l / pw * W), int(r / pw * W) + 1
            y0, y1 = int((ph - t) / ph * H), int((ph - b) / ph * H) + 1
            crop = img[max(0, y0 - 1):y1 + 1, max(0, x0 - 1):x1 + 1]
            if crop.size < 4:
                continue
            bg = np.median(img[max(0, y0 - 8):y1 + 8, max(0, x0 - 8):x1 + 8])
            k = out["embedded" if R.FPDFFont_GetIsEmbedded(f) else "nonembedded"]
            k[0] += 1
            k[1] += int((crop < bg - 50).sum() + (crop > bg + 50).sum() < 3)
    finally:
        pdf.close()
    return out


def render_problem(page, cfg: dict, stats: dict | None = None) -> str | None:
    """A reason string when the page image is missing text the PDF has, else None."""
    st = stats or ink_stats(page)
    if not st:
        return None
    n, miss = st["nonembedded"]
    if n >= cfg["min_nonembedded_objects"] and miss / n >= cfg["max_missing_share"]:
        return f"font not rendered: {miss} of {n} text objects in non-embedded fonts leave no ink"
    return None


def overlap(a, b) -> float:
    """Share of box a covered by box b."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def chart_boxes(page, cfg: dict) -> tuple[list, list]:
    """(kept table boxes, dropped table boxes with the reason) in layout pixels."""
    others = [b[2:6] for b in page.boxes if b[0] in cfg["labels"]]
    keep, drop = [], []
    for t in page.tables:
        o = max((overlap(t, c) for c in others), default=0.0)
        if o > cfg["max_overlap"]:
            drop.append({"box": [round(v, 1) for v in t], "reason": f"layout model also marks it a chart ({o:.0%} overlap)"})
        else:
            keep.append(t)
    return keep, drop
