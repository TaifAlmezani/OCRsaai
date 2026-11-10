"""Ingest: render PDF pages or load images, skip duplicates, and cache every page as a JPEG.

Duplicates are found in two steps. The 64-bit perceptual hash gives candidates: it is split into
5 chunks, so two hashes at most 4 bits apart share at least one chunk and can be looked up in
phash_idx. A candidate counts as a duplicate only if less than 1% of its pixels differ at 256 px
width (threshold 40 grey levels). The hash alone is not enough for document pages: pages 52 and
79 of the first PDF were 4 bits apart but are different pages.

A file that fails to load is counted as an error and the run continues.
"""
from __future__ import annotations

import hashlib
import io
import logging
import time
from pathlib import Path

import imagehash
import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageOps

from ocrsaai.state import INGESTED, State

log = logging.getLogger("ingest")
CHUNKS = [(0, 13), (13, 26), (26, 39), (39, 52), (52, 64)]


def _chunks(h: int):
    for n, (a, b) in enumerate(CHUNKS):
        yield n, (h >> a) & ((1 << (b - a)) - 1)


def _iter_pages(path: Path, dpi: int):
    suf = path.suffix.lower()
    if suf == ".pdf":
        pdf = pdfium.PdfDocument(str(path))
        try:
            for i in range(len(pdf)):
                page = pdf[i]
                img = page.render(scale=dpi / 72).to_pil().convert("RGB")
                page.close()
                yield i + 1, img
        finally:
            pdf.close()
    else:
        im = Image.open(path)
        n = getattr(im, "n_frames", 1)
        for i in range(n):
            im.seek(i)
            yield (i + 1 if n > 1 else None), ImageOps.exif_transpose(im.copy()).convert("RGB")


def _small(img: Image.Image, w: int = 256) -> np.ndarray:
    return np.asarray(img.convert("L").resize((w, max(1, round(w * img.height / img.width))),
                                              Image.BILINEAR), dtype=np.int16)


def pixel_diff(a: Image.Image, b: Image.Image) -> float:
    sa, sb = _small(a), _small(b)
    if sa.shape != sb.shape:
        return 1.0
    return float((np.abs(sa - sb) > 40).mean())


def find_duplicate(st: State, img: Image.Image, h: int, max_dist: int, max_pixel_diff: float) -> str | None:
    seen = set()
    for n, v in _chunks(h):
        for (iid,) in st.db.execute("SELECT image_id FROM phash_idx WHERE chunk=? AND val=?", (n, v)):
            if iid in seen:
                continue
            seen.add(iid)
            other = st.db.execute("SELECT phash, path FROM pages WHERE image_id=?", (iid,)).fetchone()
            if not other or bin(int(other[0], 16) ^ h).count("1") > max_dist:
                continue
            with Image.open(other[1]) as o:
                if pixel_diff(img, o) <= max_pixel_diff:
                    return iid
    return None


def ingest(inputs: list[Path], root: Path, cfg: dict, st: State) -> dict:
    icfg = cfg["ingest"]
    cache = Path(cfg["paths"]["cache_pages"])
    exts = set(icfg["extensions"])
    files: list[Path] = []
    for p in inputs:
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in exts)
        elif p.suffix.lower() in exts:
            files.append(p)
    stats = {"files": len(files), "pages": 0, "new": 0, "duplicate": 0, "skipped_existing": 0, "errors": 0}
    t0 = time.time()
    for f in files:
        rel = str(f.relative_to(root)) if f.is_relative_to(root) else f.name
        try:
            for page_no, img in _iter_pages(f, icfg["render_dpi"]):
                stats["pages"] += 1
                source = rel + (f"#page={page_no}" if page_no else "")
                if st.has_source(source):
                    stats["skipped_existing"] += 1
                    continue
                buf = io.BytesIO()
                img.save(buf, "JPEG", quality=icfg["jpeg_quality"])
                data = buf.getvalue()
                iid = hashlib.sha1(data).hexdigest()[:16]
                h = int(str(imagehash.phash(img)), 16)
                dup = find_duplicate(st, img, h, icfg["dedup_hamming"], icfg["dedup_max_pixel_diff"])
                out = cache / iid[:2] / f"{iid}.jpg"
                with st.tx() as db:
                    if db.execute("SELECT 1 FROM pages WHERE image_id=?", (iid,)).fetchone():
                        dup = dup or iid
                    if dup:
                        stats["duplicate"] += 1
                        db.execute("INSERT OR REPLACE INTO duplicates VALUES(?,?,?)", (source, dup, time.time()))
                        log.info("duplicate %s of %s", source, dup)
                        continue
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(data)
                    db.execute(
                        "INSERT INTO pages(image_id, seq, source, path, width, height, phash, state, updated_at)"
                        " VALUES(?,?,?,?,?,?,?,?,?)",
                        (iid, st.next_seq(), source, str(out), img.width, img.height,
                         f"{h:016x}", INGESTED, time.time()))
                    db.executemany("INSERT INTO phash_idx VALUES(?,?,?)",
                                   [(n, v, iid) for n, v in _chunks(h)])
                stats["new"] += 1
        except Exception as e:
            stats["errors"] += 1
            log.exception("failed to ingest %s: %s", f, e)
    stats["seconds"] = round(time.time() - t0, 1)
    return stats
