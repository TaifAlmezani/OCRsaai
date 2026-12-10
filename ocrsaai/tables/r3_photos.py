"""Phone photos of printed table pages for R3 (DATA_REQUEST v6.2, R3 (b): about a third phone photos, crops upright).

A page whose tables are labelled from the PDF is printed, photographed with a phone, and the photo of each table is
delivered with the label that was made and person-checked on the digital page. A photo needs no new label, only:
which page it is, where each table lies in the photo, the table cut out upright, and the conditions of the photo.

  python -m ocrsaai.tables.r3_photos pack <batch> --n <tables> [--seed 20261206] [--out <dir>] [--force]
  python -m ocrsaai.tables.r3_photos intake <batch> [--in <dir>] [--features sift|orb]

pack chooses whole pages of the batch whose tables add up to about n (a page is taken while the total stays at or
under n, then one more page whose table count brings the total closest to n). Pages are spread over the groups of
r3_export.group_of, and inside a group the PDFs take turns, in an order drawn with the seed. Scanned pages (already
photos of paper) and tables with status skipped or not_table are left out. It writes DATA_ROOT/tables/<batch>/photos/
pack/ (or --out): pack.pdf (A4 at 200 DPI, one sheet per page: the page image scaled to fit inside 60 px margins
above a 230 px footer band; a landscape page is turned a quarter clockwise; the footer holds a QR code with the page
id and the page id as text; the page area and the footer never overlap), pack.jsonl (sheet, page, tables, group,
pdf) and README.txt for the person taking the photos. The sheet of a page depends only on its page image and id, so
the intake renders it again to match photos against. pack refuses to replace a pack once photos.jsonl has rows,
unless --force.

intake handles every photo in photos/in/ (or --in; .jpg .jpeg .png .heic .heif; HEIC needs the pillow-heif package,
without it the file is listed as unreadable and tried again on the next run) whose sha256 is not yet in
photos.jsonl; a byte-identical copy of a photo already taken is listed as "same file as ...". The pack can be printed
without the QR codes, so the page comes from the photo itself. Per photo: the EXIF orientation is applied; a QR code
is read when there is one (OpenCV QRCodeDetector and QRCodeDetectorAruco), and only narrows the candidates to that
page. Every candidate sheet (the pages in the pack files under photos/) is matched by local features (SIFT by
default, ORB with --features orb; the photo at its size and, when its long side is at most 2000 px, at twice its
size) with a ratio test and a MAGSAC homography (OpenCV's random generator seeded with SEED first, so a rerun gives
the same result). Each homography is checked by warping the photo onto the sheet (600 px wide, light divided out)
and correlating it with the sheet: score = inliers x correlation^2, 0 under MIN_NCC 0.45. The page is the best
sheet when it has at least MIN_INLIERS 20 inliers and MIN_MARGIN 2 times the score of the next sheet; otherwise the
photo is rejected as "page not matched with confidence" with the reason. On r3p1 (64 photos of 17 sheets) every
photo of a pack sheet was matched with margin 3 or more; the scores of wrong sheets stay near 0.

Per table of the page, place():
  cells    the table's label grid (the saved final, else the decided grid; a cell without a box takes the box of
           the same cell in the structure grid, else the tsr grid; batch_grids) gives every cell's box. The photo is
           flattened onto the digital table by the homography and every cell is looked up (cells_state): "out"
           (not wholly inside the photo), "hidden" (its printed text is not found near its place: best template
           correlation under CELL_NCC 0.35, allowing for blur; an empty cell with dark marks over EMPTY_DARK 3% of
           it: a finger or another object), "misplaced" (its text fits better, by over MISPLACED 0.05, a row or more
           up or down: a bent page or a match off by a row there), or "ok". A table without usable boxes is one
           cell, the whole table.
  view     every cell ok: the full table. Otherwise the largest block of whole rows and whole columns in which every
           cell is ok and no merged cell crosses the block's edge (best_view; at least 2 x 2), a partial view; none:
           rejected as "no clean visible part". The view (kind, rows, cols, n_rows, n_cols, masked, grid_sig) is
           stored; r3_export cuts the label to it (r3_format.view) and leaves the row out when the label's grid has
           changed since intake (grid_sig) or the block cuts a merged cell.
  crop     the photo around the view's cells plus a margin (1.5% of the long side, at least 8 px; for a partial
           view at most 0.3 of the nearest left-out cell). A partial view, or a table turned by more than MAX_TILT
           15 degrees in the photo, is turned straight first (deskew_deg); a partial view is painted with the
           paper colour outside the view's cells (mask_outside; masked_share), so the crop shows no text that is
           not in its label. Then it is turned upright by the nearest quarter turn of the page in the photo and the
           table's own rotation, as r3_export does: R3 (b) asks for "Crops must be **upright**", so the crop is
           upright and the turn that was needed is kept as turned_upright_deg (0, 90, 180 or 270, clockwise). The
           perspective, light, slant and background of the photo are kept. Crops are written to photos/crops/<table
           id>_ph<i>.jpg (i counts the photos of that table) at the photo's resolution, JPEG quality 92.

Measures per crop (over the view's cells; the flattened table is for the measures only):
  skew_deg     largest angle between an edge of the view's quad in the crop and the nearest image axis
  perspective  largest ratio of opposite edge lengths of that quad (1.0 = parallel edges)
  tilt_deg     in-plane turn of the page in the photo beyond the quarter turn
  text_px      height of the text in the photo: text_height of the digital table times the 10th percentile of the
               cells' scale from page to photo
  blur_px      median of the cells' blur: the Gaussian sigma (of BLURS) that, applied to the digital cell, best
               matches the photo cell, over the cells with text matched at correlation BLUR_NCC 0.6 or more (all
               cells with text when fewer than 3); blur_cells is how many
  sharpness, lapvar, brightness, paper (median grey where the digital table is white paper), shadow (1 - darkest
               / brightest paper level per quarter), width_px, match (median cell correlation): kept for reference
Conditions (the request's words, DATA_REQUEST 1.5 "conditions") are set when a threshold is passed:
  skew       skew_deg >= 3.0
  bend       perspective >= 1.06
  blur       blur_px >= 0.2 x text_px
  low_light  paper < 120
  shadow     shadow >= 0.25
A crop is rejected (status "rejected", reason given; a crop that could be cut goes to photos/rejected/, never to
crops/) only when the table cannot be read or placed: the page is not matched with confidence; the table quad is not
convex, mirrored or not in the photo; there is no clean visible part (text hidden, cells outside the photo or
misplaced everywhere); the text is under MIN_TEXT_PX 4 px ("text too small to read"); blur_px is over
MAX_BLUR_SHARE 0.3 x text_px ("too blurred to read"). Slant, perspective, a fold, a hand at the edge, a busy
background and moderate blur are kept: they are the hard data R3 wants. The legibility numbers were set on the r3p1
photos by eye: Arabic text of 4.4-7.7 px with blur up to a quarter of its height stays readable, text of 2.6-2.8 px
(sheets photographed from far) does not; and on synthetic photos (tests/test_r3_photos.py) blurred with sigma 3, 4,
6 and 9 at 16.7 px text, measured blur 2.8, 4.0, 5.6 and 8.0 px: the last two are rejected.

Output: photos/photos.jsonl, one row per table and photo (photo, photo_sha256, page, table, rotation, crop, crop_box,
quad in photo pixels after EXIF turn, photo_size, qr, how the page was found, inliers, ncc, margin, runner_up, H,
turn, turned_upright_deg, view, measures, cells, conditions, status, reason), and one row per photo whose page was
not matched or that could not be read. photos/sheet_<n>.png contact sheets show every crop next to the digital
table with the view's cells marked, and its reason when rejected; photos/match_<n>.png show each photo with the
sheet it was matched to. photos/overrides.yaml (optional, kept by a person) is applied on every run:
  <crop file name>: accept | reject
  <crop file name>: {status: accept | reject, conditions: [shadow, blur], photo: <photo file>, note: <why>}
An entry with photo applies only to a crop of that photo (crop numbers can change between runs); a reject with a note
gives the reason "rejected on review: <note>". The machine's own values stay in the row as machine_status,
machine_conditions and machine_reason. Change the file, then run intake again (no new photos needed) to apply it.

tables.db is only opened read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sqlite3
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import common, r3_format
from .r3_export import group_of

SEED = 20261206
SHEET_W, SHEET_H = 1654, 2339
MARGIN, FOOTER, QR_PX = 60, 230, 200
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
ROT = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}
TURN = {1: cv2.ROTATE_90_COUNTERCLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_CLOCKWISE}
TAGS = {"skew": 3.0, "bend": 1.06, "blur": 0.2, "low_light": 120, "shadow": 0.25}
MIN_INLIERS, MIN_NCC, MIN_MARGIN, VERIFY_W = 20, 0.45, 2.0, 600
CELL_NCC, EMPTY_DARK, MAX_TILT, MISPLACED = 0.35, 0.03, 15.0, 0.05
MIN_TEXT_PX, MAX_BLUR_SHARE, BLUR_NCC = 4.0, 0.3, 0.6
BLURS = (0, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0)
UNREADABLE = "cannot read the photo file"
README = """Phone photos of printed tables, batch {batch}

What to print
  pack.pdf: {sheets} sheets, {tables} tables. Print single-sided, A4, at 100% (actual size, no "fit to page").
  Each sheet has a QR code and the page id at the bottom. Do not cut, fold or write on the sheets.

How to take the photos
  One photo per sheet. The whole sheet must be in the photo, with the QR code visible.
  Do not crop, edit or filter the photos ("scan" modes of note apps flatten the page: use the camera).
  Use the normal camera app. Photos can be portrait or landscape.
  A sheet can be photographed more than once under different conditions.

The mix we want
  About 40%: flat and sharp. Sheet flat on a table, phone held above it, good light.
  About 40%: angled, curved or shadowed. Phone at an angle, sheet slightly curved in the hand,
             or a shadow of the hand or phone across part of the sheet.
  About 20%: hard. Low light (evening room, no flash), slight blur, or taken from further away
             (the sheet fills about half of the photo).
  The text must still be readable to you on the phone screen. If you cannot read it, take it again.

Where to put the photos
  Copy the photo files to: {in_dir}
  Any file names. JPG is best. HEIC (iPhone) works only when pillow-heif is installed; otherwise set the
  iPhone camera to "Most Compatible" (Settings > Camera > Formats) or export the photos as JPG.

Then run
  ./tables_r3.sh {batch} photos
  It finds the page of each photo, cuts out each table, and writes contact sheets
  ({photos_dir}/sheet_1.png, ...). Look at them. To overrule a decision, write the crop file name in
  {photos_dir}/overrides.yaml, for example:
    {example}_ph1.jpg: reject
    {example}_ph2.jpg: {{status: accept, conditions: [shadow]}}
  and run the same command again. New photos can be added at any time; only new files are read.
"""


def tables_root() -> Path:
    return common.DATA / "tables"


def open_ro(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise SystemExit(f"no tables.db: {path}")
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def batch_pages(db: sqlite3.Connection) -> dict[str, dict]:
    """Page id -> {rec, image, tables: [{id, k, box, rotation, status}]} for every page that is not a scan and has
    a table that is not skipped or not_table."""
    tabs = defaultdict(list)
    for t in db.execute("SELECT id, page, k, box, scale, rotation, status FROM tables ORDER BY page, k"):
        if t["status"] in ("skipped", "not_table"):
            continue
        tabs[t["page"]].append({"id": t["id"], "k": t["k"], "box": json.loads(t["box"]), "scale": t["scale"] or 1.0,
                                "rotation": t["rotation"] or 0, "status": t["status"]})
    out = {}
    for p in db.execute("SELECT id, rec, image FROM pages ORDER BY id"):
        rec = json.loads(p["rec"])
        if rec.get("scan") or not tabs.get(p["id"]) or not p["image"]:
            continue
        out[p["id"]] = {"rec": rec, "image": p["image"], "tables": tabs[p["id"]]}
    return out


def choose(pages: dict[str, dict], n: int, seed: int = SEED) -> list[str]:
    rng = random.Random(seed)
    groups = defaultdict(lambda: defaultdict(list))
    for pid in sorted(pages):
        groups[group_of(pages[pid]["rec"])[0]][Path(pages[pid]["rec"]["pdf"]).name].append(pid)
    queues = []
    for g in sorted(groups):
        pdfs = [sorted(v) for _, v in sorted(groups[g].items())]
        for v in pdfs:
            rng.shuffle(v)
        rng.shuffle(pdfs)
        q = []
        while any(pdfs):
            for v in pdfs:
                if v:
                    q.append(v.pop(0))
        queues.append(q)
    rng.shuffle(queues)
    order = []
    while any(queues):
        for q in queues:
            if q:
                order.append(q.pop(0))
    picked, total = [], 0
    for pid in order:
        c = len(pages[pid]["tables"])
        if total + c <= n:
            picked.append(pid)
            total += c
    rest = [p for p in order if p not in picked]
    if total < n and rest:
        best = min(rest, key=lambda p: abs(total + len(pages[p]["tables"]) - n))
        if abs(total + len(pages[best]["tables"]) - n) < n - total:
            picked.append(best)
    return picked


def qr_image(text: str, px: int) -> np.ndarray:
    p = cv2.QRCodeEncoder_Params()
    p.correction_level = cv2.QRCODE_ENCODER_CORRECT_LEVEL_M
    q = cv2.QRCodeEncoder_create(p).encode(text)
    return cv2.resize(q, (px, px), interpolation=cv2.INTER_NEAREST)


def sheet(page: np.ndarray, page_id: str) -> tuple[np.ndarray, np.ndarray]:
    """The printed sheet of a page (A4 at 200 DPI) and the 3x3 transform from page-image pixels to sheet pixels."""
    h, w = page.shape[:2]
    R = np.eye(3)
    if w > h:
        page = cv2.rotate(page, cv2.ROTATE_90_CLOCKWISE)
        R = np.array([[0, -1, h], [1, 0, 0], [0, 0, 1]], float)
    ph, pw = page.shape[:2]
    aw, ah = SHEET_W - 2 * MARGIN, SHEET_H - 2 * MARGIN - FOOTER
    s = min(aw / pw, ah / ph)
    rw, rh = round(pw * s), round(ph * s)
    ox, oy = MARGIN + (aw - rw) // 2, MARGIN + (ah - rh) // 2
    out = np.full((SHEET_H, SHEET_W, 3), 255, np.uint8)
    out[oy:oy + rh, ox:ox + rw] = cv2.resize(page, (rw, rh), interpolation=cv2.INTER_AREA)
    fy = SHEET_H - MARGIN - QR_PX
    out[fy:fy + QR_PX, MARGIN:MARGIN + QR_PX] = qr_image(page_id, QR_PX)[:, :, None]
    cv2.putText(out, page_id, (MARGIN + QR_PX + 30, fy + QR_PX // 2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(out, "OCRsaai R3 table photo sheet", (MARGIN + QR_PX + 30, fy + QR_PX // 2 + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 1, cv2.LINE_AA)
    T = np.array([[rw / pw, 0, ox], [0, rh / ph, oy], [0, 0, 1]], float) @ R
    return out, T


def read_page(path: str) -> np.ndarray:
    img = cv2.imread(str(common.local(path)))
    if img is None:
        raise SystemExit(f"cannot read the page image {path}")
    return img


def write_pdf(images: list[np.ndarray], path: Path) -> None:
    from PIL import Image
    ims = [Image.fromarray(cv2.cvtColor(i, cv2.COLOR_BGR2RGB)) for i in images]
    ims[0].save(path, save_all=True, append_images=ims[1:], resolution=200, quality=95)


def pack(batch: str, n: int, seed: int = SEED, out: Path | None = None, force: bool = False) -> list[dict]:
    bd = tables_root() / batch
    photos = bd / "photos"
    out = Path(out) if out else photos / "pack"
    if (out / "pack.jsonl").exists() and read_rows(photos / "photos.jsonl") and not force:
        raise SystemExit(f"{out} holds a pack and photos.jsonl has rows; use --force or --out to make another")
    db = open_ro(bd / "tables.db")
    pages = batch_pages(db)
    db.close()
    picked = choose(pages, n, seed)
    if not picked:
        raise SystemExit("no page to print")
    out.mkdir(parents=True, exist_ok=True)
    (photos / "in").mkdir(parents=True, exist_ok=True)
    rows, images = [], []
    for i, pid in enumerate(picked, 1):
        p = pages[pid]
        img, _ = sheet(read_page(p["image"]), pid)
        images.append(img)
        rows.append({"sheet": i, "page": pid, "tables": [t["id"] for t in p["tables"]],
                     "group": group_of(p["rec"])[0], "pdf": Path(p["rec"]["pdf"]).name})
    write_pdf(images, out / "pack.pdf")
    with open(out / "pack.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_tab = sum(len(r["tables"]) for r in rows)
    (out / "README.txt").write_text(README.format(
        batch=batch, sheets=len(rows), tables=n_tab, in_dir=photos / "in", photos_dir=photos,
        example=rows[0]["tables"][0]))
    print(f"pack {out}: {len(rows)} sheets, {n_tab} tables, {len({r['group'] for r in rows})} groups, "
          f"{len({r['pdf'] for r in rows})} PDFs")
    return rows


def read_photo(path: Path) -> np.ndarray:
    from PIL import Image, ImageOps
    if path.suffix.lower() in (".heic", ".heif"):
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError as e:
            raise ValueError("HEIC needs the pillow-heif package") from e
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def stretch(gray: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(gray, (2, 98))
    return np.clip((gray.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1.0)), 0, 255).astype(np.uint8)


def read_qr(img: np.ndarray) -> str | None:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    eq = cv2.createCLAHE(3.0, (8, 8)).apply(g)
    dets = [cv2.QRCodeDetector(), cv2.QRCodeDetectorAruco()]
    for base in (g, eq):
        for s in (1.0, 0.5, 0.25):
            im = base if s == 1 else cv2.resize(base, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            for d in dets:
                try:
                    txt, _, _ = d.detectAndDecode(im)
                except cv2.error:
                    continue
                if txt:
                    return txt.strip()
    return None


def match_sheet(page: np.ndarray, page_id: str) -> tuple[np.ndarray, np.ndarray]:
    """The sheet as matched: the printed sheet with the footer band blank (the pack may be printed without it)."""
    sh, T = sheet(page, page_id)
    sh[SHEET_H - MARGIN - FOOTER:] = 255
    return sh, T


class Matcher:
    def __init__(self, kind: str = "sift"):
        self.kind = kind
        if kind == "sift":
            self.det = cv2.SIFT_create(nfeatures=0)
            self.bf = cv2.BFMatcher(cv2.NORM_L2)
            self.ratio = 0.75
        else:
            self.det = cv2.ORB_create(nfeatures=20000, scaleFactor=1.2, nlevels=10, fastThreshold=10)
            self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
            self.ratio = 0.8

    def features(self, img: np.ndarray, long_side: int, up: float = 1.0) -> dict:
        """Keypoints of the image scaled to long_side (never above its own size times up), in image pixels."""
        g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        s = min(up, long_side / max(g.shape[:2]))
        small = g if s == 1 else cv2.resize(g, None, fx=s, fy=s,
                                            interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        kp, des = self.det.detectAndCompute(stretch(small), None)
        pts = np.float32([k.pt for k in kp]) / s if kp else np.zeros((0, 2), np.float32)
        return {"pts": pts, "des": des, "scale": s}

    def homography(self, src: dict, dst: dict) -> tuple[np.ndarray | None, int]:
        """Homography from src image pixels to dst image pixels, and its inlier count."""
        if src["des"] is None or dst["des"] is None or len(src["pts"]) < 8 or len(dst["pts"]) < 8:
            return None, 0
        good = []
        for m in self.bf.knnMatch(src["des"], dst["des"], k=2):
            if len(m) == 2 and m[0].distance < self.ratio * m[1].distance:
                good.append(m[0])
        if len(good) < 8:
            return None, 0
        a = src["pts"][[m.queryIdx for m in good]]
        b = dst["pts"][[m.trainIdx for m in good]]
        cv2.setRNGSeed(SEED)
        H, mask = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 4.0 / dst["scale"], maxIters=10000, confidence=0.999)
        if H is None:
            return None, 0
        return H, int(mask.sum())


def flatten_light(gray: np.ndarray) -> np.ndarray:
    bg = cv2.GaussianBlur(cv2.dilate(gray, np.ones((15, 15), np.uint8)), (0, 0), 8)
    return stretch(np.clip(gray.astype(np.float32) * 255.0 / np.maximum(bg.astype(np.float32), 1.0), 0, 255))


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64) - a.mean(), b.astype(np.float64) - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d else 0.0


def quad_ok(q: np.ndarray, min_area: float = 0.0) -> bool:
    if not np.isfinite(q).all() or not cv2.isContourConvex(q.reshape(-1, 1, 2).astype(np.float32)):
        return False
    area = 0.5 * sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4))
    return area > max(min_area, 0.0)


def verify(gray: np.ndarray, sheet_gray: np.ndarray, Hs: np.ndarray) -> float:
    """Correlation of the photo warped onto the sheet with the sheet (light divided out, VERIFY_W px wide), over
    the part of the sheet the photo shows; -1 when the sheet would be mirrored, not convex or tiny in the photo."""
    corners = np.float32([[[0, 0], [SHEET_W, 0], [SHEET_W, SHEET_H], [0, SHEET_H]]])
    if not quad_ok(cv2.perspectiveTransform(corners, Hs)[0], 0.01 * gray.size):
        return -1.0
    s = VERIFY_W / SHEET_W
    size = (VERIFY_W, round(SHEET_H * s))
    M = np.diag([s, s, 1.0]) @ np.linalg.inv(Hs)
    w = cv2.warpPerspective(gray, M, size, flags=cv2.INTER_AREA)
    valid = cv2.warpPerspective(np.full(gray.shape, 255, np.uint8), M, size, flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((9, 9), np.uint8)) > 0
    if valid.mean() < 0.05:
        return -1.0
    d = cv2.resize(sheet_gray, size, interpolation=cv2.INTER_AREA)
    a = cv2.GaussianBlur(flatten_light(w).astype(np.float32), (0, 0), 1.5)
    b = cv2.GaussianBlur(flatten_light(d).astype(np.float32), (0, 0), 1.5)
    return ncc(a[valid], b[valid])


def find_page(photo: np.ndarray, cands: list[str], sheet_of, matcher: Matcher) -> dict:
    """The page of the photo among cands: for every candidate sheet the homography from local features (photo
    at its own size and at twice its size when its long side is at most 2000 px), checked by verify; score =
    inliers x correlation^2 (0 when the correlation is under MIN_NCC). The best page must have MIN_INLIERS and a
    score at least MIN_MARGIN times the next page's."""
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    ups = (1.0, 2.0) if max(gray.shape) <= 2000 else (1.0,)
    pfs = [matcher.features(gray, 4000, up) for up in ups]
    best: dict[str, dict] = {}
    for c in cands:
        feat, T, sg = sheet_of(c)
        for pf in pfs:
            Hs, k = matcher.homography(feat, pf)
            if Hs is None or k < 8:
                continue
            try:
                v = verify(gray, sg, Hs)
            except np.linalg.LinAlgError:
                continue
            score = k * v * v if v >= MIN_NCC else 0.0
            if score > best.get(c, {"score": -1})["score"]:
                best[c] = {"page": c, "H": Hs @ T, "inliers": k, "ncc": round(v, 3), "score": round(score, 1)}
    ranked = sorted(best.values(), key=lambda b: -b["score"])
    if not ranked or ranked[0]["score"] <= 0:
        return {"page": None, "why": "no sheet matches"}
    top = ranked[0]
    nxt = ranked[1]["score"] if len(ranked) > 1 else 0.0
    top["margin"] = round(top["score"] / nxt, 2) if nxt > 0 else None
    top["runner_up"] = ranked[1]["page"] if len(ranked) > 1 and nxt > 0 else None
    if top["inliers"] < MIN_INLIERS:
        return {**top, "page": None, "why": f"fewer than {MIN_INLIERS} inliers ({top['inliers']})"}
    if nxt > 0 and top["score"] < MIN_MARGIN * nxt:
        return {**top, "page": None, "why": f"two pages match about as well ({top['page']}, {top['runner_up']})"}
    return top


def quarter_turn(H: np.ndarray, x: float, y: float) -> int:
    a, b = cv2.perspectiveTransform(np.float32([[[x, y], [x + 50, y]]]), H)[0]
    ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    return round(ang / 90) % 4


def edge_measures(q: np.ndarray) -> tuple[float, float, list[float]]:
    lens, devs = [], []
    for i in range(4):
        d = q[(i + 1) % 4] - q[i]
        lens.append(float(np.hypot(*d)))
        ang = math.degrees(math.atan2(d[1], d[0]))
        devs.append(round(((ang + 45) % 90) - 45, 2))
    persp = max(lens[0] / lens[2], lens[2] / lens[0], lens[1] / lens[3], lens[3] / lens[1])
    return max(abs(d) for d in devs), persp, lens


def sharpness(photo_gray: np.ndarray, digital_gray: np.ndarray, tile: int = 160, shrink: float = 0.5
              ) -> tuple[float, float]:
    """(share of the digital crop's Laplacian that the photo keeps, variance of the photo's Laplacian), both at
    shrink times the given size after flattening the light. Each tile of the photo is first shifted onto the
    digital crop by phase correlation, so a curved page or a homography off by a pixel does not read as blur."""
    def prep(g):
        f = flatten_light(g)
        return (f if shrink == 1 else cv2.resize(f, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
                ).astype(np.float32)
    a, b = prep(photo_gray), prep(digital_gray)
    h, w = b.shape
    num = den = 0.0
    win = None
    for y in range(0, max(1, h - tile // 2), tile):
        for x in range(0, max(1, w - tile // 2), tile):
            ta, tb = a[y:y + tile, x:x + tile], b[y:y + tile, x:x + tile]
            if min(tb.shape) < 32 or tb.std() < 8:
                continue
            if win is None or win.shape != tb.shape:
                win = cv2.createHanningWindow((tb.shape[1], tb.shape[0]), cv2.CV_32F)
            (dx, dy), _ = cv2.phaseCorrelate(tb, ta, win)
            if abs(dx) > 6 or abs(dy) > 6:
                dx = dy = 0.0
            ta = cv2.warpAffine(ta, np.float32([[1, 0, -dx], [0, 1, -dy]]), (ta.shape[1], ta.shape[0]),
                                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            la = cv2.Laplacian(ta, cv2.CV_32F)[8:-8, 8:-8].astype(np.float64)
            lb = cv2.Laplacian(tb, cv2.CV_32F)[8:-8, 8:-8].astype(np.float64)
            num += float((la * lb).sum())
            den += float((lb * lb).sum())
    return (num / den if den else 0.0), float(cv2.Laplacian(a, cv2.CV_32F).var())


def paper_levels(photo_gray: np.ndarray, digital_gray: np.ndarray) -> tuple[float, list[float]]:
    """Median grey of the photo where the digital crop is white paper (grey >= 215): over the whole table and per
    quarter (quarters with under 3% paper are left out). Without such pixels the 90th percentile is used."""
    paper = cv2.erode((digital_gray >= 215).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    h, w = photo_gray.shape
    quarters = []
    for y in (0, h // 2):
        for x in (0, w // 2):
            g, m = photo_gray[y:y + h // 2, x:x + w // 2], paper[y:y + h // 2, x:x + w // 2]
            if m.sum() >= 0.03 * m.size:
                quarters.append(float(np.median(g[m])))
    if not quarters:
        return float(np.percentile(photo_gray, 90)), [float(np.percentile(photo_gray, 90))]
    return float(np.median(photo_gray[paper])), quarters


def text_height(gray: np.ndarray) -> float:
    """Median height in pixels of the ink blobs (letters, words, digits) of a page crop: connected parts of the
    light-flattened image under 128 with an area of at least 12 px, at least 4 px tall and at most a quarter of the
    crop's height, not more than 8 times as wide as tall (rules)."""
    ink = (flatten_light(gray) < 128).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    hs = [st[i, cv2.CC_STAT_HEIGHT] for i in range(1, n)
          if st[i, cv2.CC_STAT_AREA] >= 12 and 4 <= st[i, cv2.CC_STAT_HEIGHT] <= gray.shape[0] / 4
          and st[i, cv2.CC_STAT_WIDTH] <= 8 * st[i, cv2.CC_STAT_HEIGHT]]
    return float(np.median(hs)) if hs else 0.0


def upright(img: np.ndarray, turn: int, rotation: int) -> np.ndarray:
    if turn in TURN:
        img = cv2.rotate(img, TURN[turn])
    if rotation in ROT:
        img = cv2.rotate(img, ROT[rotation])
    return img


def digital_crop(page: np.ndarray, box: list, rotation: int) -> np.ndarray:
    x0, y0, x1, y1 = box
    return upright(page[y0:y1, x0:x1], 0, rotation)


def cell_boxes(grid: dict | None, t: dict) -> list[list[float] | None] | None:
    """Page-pixel box of every cell of the grid (in the grid's cell order). Grid boxes are crop pixels (crop at
    tables.scale, turned upright by tables.rotation); a cell without a box gets the band of its rows (median top
    and bottom of the one-row cells of each row) times the band of its columns. None when the grid has no cells
    or more than a fifth of the cells end up without a box."""
    if not grid or not grid.get("cells"):
        return None
    x0, y0, x1, y1 = t["box"]
    s = t.get("scale") or 1.0
    rot = t.get("rotation") or 0
    w0, h0 = (x1 - x0) * s, (y1 - y0) * s

    def to_page(b):
        pts = [(b[0], b[1]), (b[2], b[3])]
        if rot == 90:
            pts = [(w0 - Y, X) for X, Y in pts]
        elif rot == 270:
            pts = [(Y, h0 - X) for X, Y in pts]
        elif rot == 180:
            pts = [(w0 - X, h0 - Y) for X, Y in pts]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return [x0 + min(xs) / s, y0 + min(ys) / s, x0 + max(xs) / s, y0 + max(ys) / s]

    cells = grid["cells"]
    boxes = [to_page(c["box"]) if isinstance(c.get("box"), list) and len(c["box"]) == 4 else None for c in cells]
    rows, cols = defaultdict(list), defaultdict(list)
    for c, b in zip(cells, boxes):
        if b is None:
            continue
        if c.get("rs", 1) == 1:
            rows[c["r"]].append((b[1], b[3]))
        if c.get("cs", 1) == 1:
            cols[c["c"]].append((b[0], b[2]))
    band_r = {r: (float(np.median([v[0] for v in vs])), float(np.median([v[1] for v in vs]))) for r, vs in rows.items()}
    band_c = {k: (float(np.median([v[0] for v in vs])), float(np.median([v[1] for v in vs]))) for k, vs in cols.items()}
    for i, c in enumerate(cells):
        if boxes[i] is not None:
            continue
        rr = [band_r.get(r) for r in range(c["r"], c["r"] + c.get("rs", 1))]
        cc = [band_c.get(k) for k in range(c["c"], c["c"] + c.get("cs", 1))]
        if all(rr) and all(cc):
            boxes[i] = [min(v[0] for v in cc), min(v[0] for v in rr), max(v[1] for v in cc), max(v[1] for v in rr)]
    if sum(b is None for b in boxes) > 0.2 * len(boxes):
        return None
    return boxes


def best_view(grid: dict, ok: list[bool], placed: list[bool]) -> tuple[int, int, int, int] | None:
    """The largest block of whole grid rows r0..r1 and columns c0..c1 (most grid slots; ties: the block that starts
    higher, then further to the start of the row) in which every cell is visible and no cell crosses the block's
    edge. Cells without a box (placed False) count as not visible. At least 2 rows and 2 columns, else None."""
    nr, nc = grid["n_rows"], grid["n_cols"]
    owner = -np.ones((nr, nc), int)
    for i, c in enumerate(grid["cells"]):
        owner[c["r"]:c["r"] + c.get("rs", 1), c["c"]:c["c"] + c.get("cs", 1)] = i
    bad = np.array([[owner[r, k] < 0 or not (ok[owner[r, k]] and placed[owner[r, k]]) for k in range(nc)]
                    for r in range(nr)], int)
    cut_h = np.ones((nr + 1, nc), int)
    cut_h[1:nr] = owner[1:] != owner[:-1]
    cut_v = np.ones((nr, nc + 1), int)
    cut_v[:, 1:nc] = owner[:, 1:] != owner[:, :-1]
    pb = np.zeros((nr + 1, nc + 1), int)
    pb[1:, 1:] = bad.cumsum(0).cumsum(1)
    ph = np.zeros((nr + 1, nc + 1), int)
    ph[:, 1:] = (1 - cut_h).cumsum(1)
    pv = np.zeros((nr + 1, nc + 1), int)
    pv[1:, :] = (1 - cut_v).cumsum(0)
    best, key = None, None
    for r0 in range(nr):
        for r1 in range(r0 + 1, nr):
            for c0 in range(nc):
                for c1 in range(c0 + 1, nc):
                    if pb[r1 + 1, c1 + 1] - pb[r0, c1 + 1] - pb[r1 + 1, c0] + pb[r0, c0]:
                        continue
                    if ph[r0, c1 + 1] - ph[r0, c0] or ph[r1 + 1, c1 + 1] - ph[r1 + 1, c0]:
                        continue
                    if pv[r1 + 1, c0] - pv[r0, c0] or pv[r1 + 1, c1 + 1] - pv[r0, c1 + 1]:
                        continue
                    k = ((r1 - r0 + 1) * (c1 - c0 + 1), -r0, -c0)
                    if key is None or k > key:
                        best, key = (r0, r1, c0, c1), k
    return best


def cells_state(flat_p: np.ndarray, flat_d: np.ndarray, inside: np.ndarray, rects: list) -> list[dict]:
    """Per cell (rect in the flattened frame, or None): "out" (not wholly inside the photo), "hidden" (the printed
    text of the cell is not found near its place: best correlation under CELL_NCC within a search margin of half
    the cell height, 3 px at least, 20 px at most; or an empty cell with dark marks over EMPTY_DARK of it),
    "misplaced" (the text fits better, by over MISPLACED, more than half a cell height up or down within 1.5 cell
    heights: the page is bent or the match is off by a row there, so the cell cannot be placed), "ok".
    For a cell with text: the shift found (flattened-frame pixels) and blur, the Gaussian sigma (of BLURS) that,
    applied to the digital cell, best matches the photo cell; the correlation is the best over those sigmas."""
    out = []
    H, W = flat_d.shape
    for rc in rects:
        if rc is None:
            out.append({"state": "nobox"})
            continue
        x0, y0, x1, y1 = rc
        if x1 - x0 < 3 or y1 - y0 < 3 or x0 < 0 or y0 < 0 or x1 > W or y1 > H or not inside[y0:y1, x0:x1].all():
            out.append({"state": "out"})
            continue
        tpl = flat_d[y0:y1, x0:x1]
        ink = float((tpl < 128).mean())
        if ink < 0.01 or tpl.std() < 10:
            dark = float((flat_p[y0:y1, x0:x1] < 128).mean())
            out.append({"state": "ok" if dark <= EMPTY_DARK else "hidden", "ink": False, "dark": round(dark, 3)})
            continue
        pad = int(min(20, max(3, 0.5 * (y1 - y0))))
        a0, b0 = max(0, x0 - pad), max(0, y0 - pad)
        a1, b1 = min(W, x1 + pad), min(H, y1 + pad)
        win = flat_p[b0:b1, a0:a1].astype(np.float32)
        best = (-2.0, 0.0, (0, 0))
        for sg in BLURS:
            t = tpl.astype(np.float32) if sg == 0 else cv2.GaussianBlur(tpl.astype(np.float32), (0, 0), sg)
            _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED))
            if mx > best[0]:
                best = (float(mx), sg, loc)
        mx, sg, loc = best
        state = "ok" if mx >= CELL_NCC else "hidden"
        h = y1 - y0
        far = int(min(60, 1.5 * h))
        c0, c1 = max(0, y0 - far), min(H, y1 + far)
        if state == "ok" and c1 - c0 > b1 - b0:
            t = tpl.astype(np.float32) if sg == 0 else cv2.GaussianBlur(tpl.astype(np.float32), (0, 0), sg)
            _, mx2, _, loc2 = cv2.minMaxLoc(cv2.matchTemplate(flat_p[c0:c1, a0:a1].astype(np.float32), t,
                                                               cv2.TM_CCOEFF_NORMED))
            if mx2 > mx + MISPLACED and abs(loc2[1] + c0 - y0) > 0.5 * h:
                state = "misplaced"
        out.append({"state": state, "ink": True, "ncc": round(mx, 3), "blur": sg,
                    "shift": [loc[0] + a0 - x0, loc[1] + b0 - y0]})
    return out


def in_plane(H: np.ndarray, x: float, y: float, turn: int) -> float:
    """Degrees the page's x axis is turned in the photo at page point (x, y), beyond the quarter turn turn
    (clockwise on screen positive, -45 to 45)."""
    a, b = cv2.perspectiveTransform(np.float32([[[x, y], [x + 50, y]]]), H)[0]
    ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) - 90 * turn
    return (ang + 180) % 360 - 180


def cut(photo: np.ndarray, pts: np.ndarray, pad: float, deskew: float) -> tuple[np.ndarray, np.ndarray, list]:
    """The part of the photo around pts (photo pixels) plus pad, first turned by -deskew degrees about the middle
    of pts (0: a plain cut). Returns the cut, the 2x3 map from photo pixels to cut pixels, and the cut's box in
    the turned photo."""
    c = pts.mean(0)
    R = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), deskew, 1.0) if deskew else \
        np.float64([[1, 0, 0], [0, 1, 0]])
    q = cv2.transform(pts[None].astype(np.float64), R)[0]
    Hh, Ww = photo.shape[:2]
    x0, y0 = q.min(0) - pad
    x1, y1 = q.max(0) + pad
    if not deskew:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(Ww, x1), min(Hh, y1)
    x0, y0, x1, y1 = int(x0), int(y0), int(math.ceil(x1)), int(math.ceil(y1))
    M = R.copy()
    M[:, 2] -= [x0, y0]
    if not deskew:
        return photo[y0:y1, x0:x1], M, [x0, y0, x1, y1]
    img = cv2.warpAffine(photo, M, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return img, M, [x0, y0, x1, y1]


def mask_outside(img: np.ndarray, pts: np.ndarray, pad: float) -> tuple[np.ndarray, float]:
    """Paints the cut outside the hull of pts (cut pixels) grown by pad in the paper colour (median of the light
    half of the pixels inside), so a part-of-table crop shows no text of the cells left out of its label. Returns
    the painted cut and the share of it painted."""
    keep = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(keep, cv2.convexHull(pts.astype(np.int32)), 255)
    k = max(1, int(round(pad)))
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[keep]
    light = img[keep][gray >= np.median(gray)]
    out = img.copy()
    out[~keep] = np.median(light, 0).astype(np.uint8) if len(light) else 255
    return out, round(float((~keep).mean()), 3)


def place(photo: np.ndarray, H: np.ndarray, t: dict, page: np.ndarray, grid: dict | None) -> dict:
    """Maps one table into the photo, finds the cells it shows readably and cuts the crop. Returns quad, turn,
    measures, view, cells, the upright crop (or None) and the reject reason (or None)."""
    Hh, Ww = photo.shape[:2]
    x0, y0, x1, y1 = t["box"]
    bw, bh = x1 - x0, y1 - y0
    corners = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    q = cv2.perspectiveTransform(corners[None], H)[0]
    out = {"quad": [[round(float(x), 1), round(float(y), 1)] for x, y in q], "turn": None, "measures": {},
           "crop": None, "reason": None, "view": None, "cells": {}}
    if not np.isfinite(q).all() or not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        out["reason"] = "table quad is not convex"
        return out
    if not quad_ok(q):
        out["reason"] = "table quad is mirrored"
        return out
    frame = np.float32([[0, 0], [Ww, 0], [Ww, Hh], [0, Hh]])
    seen, _ = cv2.intersectConvexConvex(q.astype(np.float32), frame)
    if seen < 0.02 * cv2.contourArea(q.astype(np.float32)):
        out["reason"] = "table not in the photo"
        return out
    turn = quarter_turn(H, (x0 + x1) / 2, (y0 + y1) / 2)
    out["turn"] = turn
    skew, persp, lens = edge_measures(q)
    scale = math.sqrt(cv2.contourArea(q.astype(np.float32)) / (bw * bh))
    S = min(1.0, max(0.15, scale))
    fw, fh = max(8, round(bw * S)), max(8, round(bh * S))
    M = np.array([[S, 0, -S * x0], [0, S, -S * y0], [0, 0, 1]]) @ np.linalg.inv(H)
    flat = cv2.warpPerspective(photo, M, (fw, fh), flags=cv2.INTER_AREA)
    inside = cv2.warpPerspective(np.full((Hh, Ww), 255, np.uint8), M, (fw, fh), flags=cv2.INTER_NEAREST)
    inside = cv2.erode(inside, np.ones((3, 3), np.uint8)) > 0
    dig = cv2.resize(page[y0:y1, x0:x1], (fw, fh), interpolation=cv2.INTER_AREA)
    fg = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    dg = cv2.cvtColor(dig, cv2.COLOR_BGR2GRAY)
    fl_p, fl_d = flatten_light(fg), flatten_light(dg)
    boxes = cell_boxes(grid, t)
    if boxes is None:
        cells = [{"r": 0, "c": 0, "rs": 1, "cs": 1}]
        g = {"cells": cells, "n_rows": 1, "n_cols": 1}
        boxes = [[x0, y0, x1, y1]]
    else:
        g = {**grid, "n_rows": grid.get("n_rows") or max(c["r"] + c.get("rs", 1) for c in grid["cells"]),
             "n_cols": grid.get("n_cols") or max(c["c"] + c.get("cs", 1) for c in grid["cells"])}
    rects = [None if b is None else [max(0, round((b[0] - x0) * S)), max(0, round((b[1] - y0) * S)),
                                     min(fw, round((b[2] - x0) * S)), min(fh, round((b[3] - y0) * S))]
             for b in boxes]
    st = cells_state(fl_p, fl_d, inside, rects)
    ok = [s["state"] == "ok" for s in st]
    placed = [b is not None for b in boxes]
    whole = (0, g["n_rows"] - 1, 0, g["n_cols"] - 1)
    if all(ok[i] or not placed[i] for i in range(len(ok))) and all(placed):
        v = whole
    elif len(g["cells"]) == 1:
        v = None
    else:
        v = best_view(g, ok, placed)
    states = defaultdict(int)
    for s in st:
        states[s["state"]] += 1
    out["cells"] = {"total": len(st), **dict(states),
                    "not_ok": [[g["cells"][i]["r"], g["cells"][i]["c"], st[i]["state"]] for i in range(len(st))
                               if not ok[i]][:60]}
    text_page = text_height(cv2.cvtColor(page[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY))
    m = {"skew_deg": round(skew, 2), "perspective": round(persp, 3), "scale": round(scale, 3),
         "text_px": round(text_page * scale, 1)}
    out["measures"] = m
    if v is None:
        out["reason"] = "no clean visible part" + (
            f" ({states['hidden']} cells hidden, {states['out']} outside the photo)" if len(st) > 1 else
            " (table cut by the photo edge or covered)")
        return out
    r0, r1, c0, c1 = v
    inv = [i for i, c in enumerate(g["cells"]) if r0 <= c["r"] and c["r"] + c.get("rs", 1) - 1 <= r1
           and c0 <= c["c"] and c["c"] + c.get("cs", 1) - 1 <= c1]
    vx0 = min(rects[i][0] for i in inv)
    vy0 = min(rects[i][1] for i in inv)
    vx1 = max(rects[i][2] for i in inv)
    vy1 = max(rects[i][3] for i in inv)
    if v == whole and boxes != [[x0, y0, x1, y1]]:
        vx0, vy0, vx1, vy1 = 0, 0, fw, fh
    region_p, region_d = fg[vy0:vy1, vx0:vx1], dg[vy0:vy1, vx0:vx1]
    sharp, lv = sharpness(region_p, region_d, shrink=1.0)
    paper, quarters = paper_levels(region_p, region_d)
    loc_scale = []
    for i in inv:
        b = boxes[i]
        cq = cv2.perspectiveTransform(np.float32([[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]]), H)[0]
        loc_scale.append(math.sqrt(max(cv2.contourArea(cq), 1e-6) / max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)))
    vis_scale = float(np.percentile(loc_scale, 10)) if loc_scale else scale
    texted = [st[i].get("ncc") for i in inv if st[i].get("ink")]
    blurs = [st[i]["blur"] for i in inv if st[i].get("ink")]
    fits = [st[i]["blur"] for i in inv if st[i].get("ink") and st[i]["ncc"] >= BLUR_NCC]
    blurs = fits if len(fits) >= 3 else blurs
    m.update({"lapvar": round(lv, 1), "sharpness": round(sharp, 3), "brightness": round(float(region_p.mean()), 1),
              "paper": round(paper, 1), "shadow": round(1 - min(quarters) / max(max(quarters), 1.0), 3),
              "text_px": round(text_page * vis_scale, 1),
              "match": round(float(np.median(texted)), 3) if texted else None,
              "blur_px": round(float(np.median(blurs)), 2) if blurs else None,
              "blur_cells": len(blurs)})
    pts = []
    for i in inv:
        b = boxes[i]
        dx, dy = (st[i].get("shift") or [0, 0])
        dx, dy = dx / S, dy / S
        pts += [[b[0] + dx, b[1] + dy], [b[2] + dx, b[1] + dy], [b[2] + dx, b[3] + dy], [b[0] + dx, b[3] + dy]]
    pq = cv2.perspectiveTransform(np.float32([pts]), H)[0]
    if v == whole:
        pq = np.vstack([pq, q])
    vcx = (min(boxes[i][0] for i in inv) + max(boxes[i][2] for i in inv)) / 2
    vcy = (min(boxes[i][1] for i in inv) + max(boxes[i][3] for i in inv)) / 2
    tilt = in_plane(H, vcx, vcy, turn)
    deskew = round(tilt, 2) if (v != whole or abs(tilt) > MAX_TILT) else 0.0
    ext = pq.max(0) - pq.min(0)
    pad = max(8.0, 0.015 * float(ext.max()))
    out_cells = [i for i in range(len(g["cells"])) if i not in set(inv) and placed[i]]
    quads = {}
    for i in range(len(g["cells"])):
        b = boxes[i]
        if b is not None:
            quads[i] = cv2.perspectiveTransform(np.float32([[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]],
                                                             [b[0], b[3]]]]), H)[0]
    if v != whole:
        near = [min(np.ptp(quads[i][:, 1]), np.ptp(quads[i][:, 0])) for i in out_cells]
        pad = max(2.0, min(pad, 0.3 * min(near))) if near else pad
        mpad = max(1.0, min(pad, 0.08 * min(near))) if near else pad
    img, Mc, cbox = cut(photo, pq, pad, deskew)
    out["crop_box"] = cbox
    out["crop_map"] = [[round(float(x), 6) for x in row] for row in Mc]
    m["deskew_deg"] = deskew
    if v != whole:
        img, m["masked_share"] = mask_outside(img, cv2.transform(pq[None].astype(np.float64), Mc)[0], mpad)
    vb = [min(boxes[i][0] for i in inv), min(boxes[i][1] for i in inv), max(boxes[i][2] for i in inv),
          max(boxes[i][3] for i in inv)]
    vq = cv2.perspectiveTransform(np.float32([[[vb[0], vb[1]], [vb[2], vb[1]], [vb[2], vb[3]], [vb[0], vb[3]]]]), H)
    vq = cv2.transform(vq.astype(np.float64), Mc)[0].astype(np.float32)
    sk, pe, _ = edge_measures(vq)
    m.update({"tilt_deg": round(tilt, 2), "skew_deg": round(sk, 2), "perspective": round(pe, 3)})
    w_up = img.shape[1] if turn in (0, 2) else img.shape[0]
    h_up = img.shape[0] if turn in (0, 2) else img.shape[1]
    m["width_px"] = int(w_up if (t.get("rotation") or 0) in (0, 180) else h_up)
    out["view"] = {"kind": "full" if v == whole else "partial", "rows": [r0, r1], "cols": [c0, c1],
                   "n_rows": g["n_rows"], "n_cols": g["n_cols"], "masked": v != whole,
                   "grid_sig": r3_format.grid_sig(grid) if grid and g["cells"] is grid.get("cells") else None}
    out["crop"] = upright(img, turn, t.get("rotation") or 0)
    if m["text_px"] < MIN_TEXT_PX:
        out["reason"] = f"text too small to read ({m['text_px']:.1f} px < {MIN_TEXT_PX})"
    elif m["blur_px"] is not None and m["blur_px"] > MAX_BLUR_SHARE * m["text_px"]:
        out["reason"] = f"too blurred to read (blur {m['blur_px']} px on {m['text_px']} px text)"
    return out


def conditions(m: dict) -> list[str]:
    if not m or "sharpness" not in m:
        return []
    tags = []
    if m["skew_deg"] >= TAGS["skew"]:
        tags.append("skew")
    if m["perspective"] >= TAGS["bend"]:
        tags.append("bend")
    if m.get("blur_px") is not None and m["blur_px"] >= TAGS["blur"] * max(m["text_px"], 1.0):
        tags.append("blur")
    if m["paper"] < TAGS["low_light"]:
        tags.append("low_light")
    if m["shadow"] >= TAGS["shadow"]:
        tags.append("shadow")
    return tags


def read_rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()] if path.exists() else []


def pack_pages(photos: Path) -> list[str]:
    out = []
    for p in sorted(photos.rglob("pack.jsonl")):
        for r in read_rows(p):
            if r["page"] not in out:
                out.append(r["page"])
    return out


def apply_overrides(rows: list[dict], photos: Path) -> int:
    """Applies photos/overrides.yaml: crop name -> accept | reject, or {status, conditions, photo, note}. An entry
    that names a photo applies only to a crop from that photo, since crop numbers can change between runs."""
    path = photos / "overrides.yaml"
    over = (yaml.safe_load(open(path)) or {}) if path.exists() else {}
    n = 0
    for r in rows:
        if "machine_status" in r:
            r["status"], r["conditions"] = r.pop("machine_status"), r.pop("machine_conditions")
            r["reason"] = r.pop("machine_reason")
            r.pop("override", None)
        name = Path(r["crop"]).name if r.get("crop") else None
        o = over.get(name) if name else None
        if o is not None:
            o = {"status": o} if isinstance(o, str) else dict(o)
            if o.get("photo") and o["photo"] != r["photo"]:
                print(f"override for {name} names {o['photo']} but the crop is from {r['photo']}: not applied")
                o = None
        if o is not None:
            r["machine_status"], r["machine_conditions"] = r["status"], r["conditions"]
            r["machine_reason"] = r["reason"]
            if o.get("status") in ("accept", "reject"):
                r["status"] = "accepted" if o["status"] == "accept" else "rejected"
                r["reason"] = None if r["status"] == "accepted" else (
                    f"rejected on review: {o['note']}" if o.get("note") else r["reason"] or "rejected by a person")
            if isinstance(o.get("conditions"), list):
                r["conditions"] = [str(c) for c in o["conditions"]]
            r["override"] = o
            n += 1
        if name:
            want = photos / ("crops" if r["status"] == "accepted" else "rejected") / name
            have = photos / r["crop"]
            if have != want and have.exists():
                want.parent.mkdir(exist_ok=True)
                shutil.move(have, want)
            r["crop"] = str(want.relative_to(photos))
    return n


def fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    s = min(w / img.shape[1], h / img.shape[0])
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                      interpolation=cv2.INTER_AREA)


def view_box(dig: np.ndarray, r: dict, grid_of) -> np.ndarray:
    """The digital crop with the rows and columns in view boxed (partial views only)."""
    v = r.get("view") or {}
    if v.get("kind") != "partial":
        return dig
    t, grid = grid_of(r)
    boxes = cell_boxes(grid, t) if grid else None
    if not boxes or (t.get("rotation") or 0):
        return dig
    x0, y0 = t["box"][:2]
    sel = [b for c, b in zip(grid["cells"], boxes) if b and v["rows"][0] <= c["r"] <= v["rows"][1]
           and v["cols"][0] <= c["c"] <= v["cols"][1]]
    if not sel:
        return dig
    dig = dig.copy()
    cv2.rectangle(dig, (int(min(b[0] for b in sel) - x0), int(min(b[1] for b in sel) - y0)),
                  (int(max(b[2] for b in sel) - x0), int(max(b[3] for b in sel) - y0)), (0, 170, 0), 6)
    return dig


def contact_sheets(rows: list[dict], photos: Path, in_dir: Path, page_imgs, grid_of, per_sheet: int = 6) -> int:
    for old in photos.glob("sheet_*.png"):
        old.unlink()
    TW, TH, CAP = 1800, 470, 70
    tiles = []
    for r in rows:
        tile = np.full((TH + CAP, TW, 3), 255, np.uint8)
        ok = r["status"] == "accepted"
        color = (0, 120, 0) if ok else (0, 0, 200)
        head = f"{Path(r['crop']).name if r.get('crop') else r['photo']}   {r['status'].upper()}"
        v = r.get("view") or {}
        if v.get("kind") == "partial":
            head += f"   PART rows {v['rows'][0] + 1}-{v['rows'][1] + 1} of {v['n_rows']}, " \
                    f"cols {v['cols'][0] + 1}-{v['cols'][1] + 1} of {v['n_cols']}"
        head += f"   [{', '.join(r['conditions'])}]" if ok else f"   {r.get('reason')}"
        cv2.putText(tile, head[:150], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
        m = r.get("measures") or {}
        sub = f"photo {r['photo']}  page {r.get('page')}  inl {r.get('inliers')} ncc {r.get('ncc')}  " + \
              "  ".join(f"{k} {v}" for k, v in m.items())
        cv2.putText(tile, sub[:190], (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
        left = None
        if r.get("crop") and (photos / r["crop"]).exists():
            left = cv2.imread(str(photos / r["crop"]))
        elif (in_dir / r["photo"]).exists():
            try:
                left = read_photo(in_dir / r["photo"])
                if r.get("quad"):
                    cv2.polylines(left, [np.int32(r["quad"])], True, (0, 0, 255), max(3, left.shape[1] // 300))
            except Exception:
                left = None
        if left is not None:
            a = fit(left, TW // 2 - 15, TH - 10)
            tile[CAP:CAP + a.shape[0], 5:5 + a.shape[1]] = a
        if r.get("table"):
            dig = page_imgs(r)
            if dig is not None:
                b = fit(view_box(dig, r, grid_of), TW // 2 - 15, TH - 10)
                tile[CAP:CAP + b.shape[0], TW // 2 + 10:TW // 2 + 10 + b.shape[1]] = b
        cv2.line(tile, (0, TH + CAP - 2), (TW, TH + CAP - 2), (180, 180, 180), 2)
        tiles.append(tile)
    n = 0
    for i in range(0, len(tiles), per_sheet):
        n += 1
        cv2.imwrite(str(photos / f"sheet_{n}.png"), np.vstack(tiles[i:i + per_sheet]))
    return n


def match_sheets(rows: list[dict], photos: Path, in_dir: Path, sheet_img, grid_of, per_sheet: int = 4) -> int:
    """One tile per photo: the photo with every table's cells drawn (green: in the delivered view, yellow:
    visible but outside it, red: hidden or outside the photo), next to the pack sheet it was matched to."""
    for old in photos.glob("match_*.png"):
        old.unlink()
    TW, TH, CAP = 1800, 760, 60
    by_photo: dict[str, list[dict]] = {}
    for r in rows:
        by_photo.setdefault(r["photo"], []).append(r)
    tiles = []
    for name, rs in by_photo.items():
        r0 = rs[0]
        tile = np.full((TH + CAP, TW, 3), 255, np.uint8)
        acc = sum(1 for r in rs if r["status"] == "accepted")
        head = f"{name}  page {r0.get('page')}  by {r0.get('how')}  inliers {r0.get('inliers')}  ncc " \
               f"{r0.get('ncc')}  margin {r0.get('margin')}  turn {r0.get('turn')}  accepted {acc}/{len(rs)}"
        if not r0.get("page"):
            head += f"  {r0.get('reason')}"
        cv2.putText(tile, head[:160], (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
        try:
            img = read_photo(in_dir / name)
        except Exception:
            img = None
        if img is not None and r0.get("page") and r0.get("H"):
            H = np.array(r0["H"])
            th = max(2, img.shape[1] // 500)
            for r in rs:
                t, grid = grid_of(r)
                boxes = cell_boxes(grid, t) if grid else None
                v = r.get("view") or {}
                bad = {(a, b) for a, b, _ in (r.get("cells") or {}).get("not_ok", [])}
                if not boxes:
                    cv2.polylines(img, [np.int32(r["quad"])], True, (0, 170, 0) if r["status"] == "accepted"
                                  else (0, 0, 230), th * 2)
                    continue
                for c, b in zip(grid["cells"], boxes):
                    if b is None:
                        continue
                    cq = cv2.perspectiveTransform(np.float32([[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]],
                                                               [b[0], b[3]]]]), H)[0]
                    inv = v and v["rows"][0] <= c["r"] <= v["rows"][1] and v["cols"][0] <= c["c"] <= v["cols"][1]
                    col = (0, 0, 230) if (c["r"], c["c"]) in bad else ((0, 170, 0) if inv and r["status"] ==
                                                                        "accepted" else (0, 200, 230))
                    cv2.polylines(img, [np.int32(cq)], True, col, th)
        if img is not None:
            a = fit(img, TW // 2 - 15, TH - 10)
            tile[CAP:CAP + a.shape[0], 5:5 + a.shape[1]] = a
        if r0.get("page"):
            sh = sheet_img(r0["page"])
            if sh is not None:
                b = fit(sh, TW // 2 - 15, TH - 10)
                tile[CAP:CAP + b.shape[0], TW // 2 + 10:TW // 2 + 10 + b.shape[1]] = b
        cv2.line(tile, (0, TH + CAP - 2), (TW, TH + CAP - 2), (180, 180, 180), 2)
        tiles.append(tile)
    n = 0
    for i in range(0, len(tiles), per_sheet):
        n += 1
        cv2.imwrite(str(photos / f"match_{n}.png"), np.vstack(tiles[i:i + per_sheet]))
    return n


def batch_grids(db: sqlite3.Connection) -> dict[str, dict]:
    """Table id -> the grid its label comes from now: the saved final, else the decided grid. A cell of it without
    a box takes the box of the cell at the same row, column and spans in the structure grid, else the tsr grid."""
    out = {}
    for t in db.execute("SELECT id, final FROM tables"):
        if t["final"]:
            out[t["id"]] = json.loads(t["final"])
    found = defaultdict(dict)
    for r in db.execute("SELECT tbl, source, data FROM results WHERE source IN ('decided', 'structure', 'tsr')"):
        g = (json.loads(r["data"]) or {}).get("grid") if r["data"] else None
        if g and g.get("cells"):
            found[r["tbl"]][r["source"]] = g
    for tbl, by in found.items():
        if tbl not in out and "decided" in by:
            out[tbl] = by["decided"]
        g = out.get(tbl)
        if not g:
            continue

        def key(c):
            return int(c["r"]), int(c["c"]), int(c.get("rs", 1)), int(c.get("cs", 1))

        for src in ("structure", "tsr"):
            if src not in by or by[src] is g:
                continue
            have = {key(c): c["box"] for c in by[src]["cells"] if isinstance(c.get("box"), list) and len(c["box"]) == 4}
            for c in g["cells"]:
                if not (isinstance(c.get("box"), list) and len(c["box"]) == 4) and key(c) in have:
                    c["box"] = have[key(c)]
    return out


def intake(batch: str, in_dir: Path | None = None, features: str = "sift", out: Path | None = None) -> list[dict]:
    bd = tables_root() / batch
    photos = Path(out) if out else bd / "photos"
    in_dir = Path(in_dir) if in_dir else bd / "photos" / "in"
    for d in ("crops", "rejected"):
        (photos / d).mkdir(parents=True, exist_ok=True)
    db = open_ro(bd / "tables.db")
    pages = batch_pages(db)
    grids = batch_grids(db)
    db.close()
    rows = read_rows(photos / "photos.jsonl")
    retry = {r["photo_sha256"] for r in rows if r.get("reason") == UNREADABLE}
    rows = [r for r in rows if r["photo_sha256"] not in retry]
    done = {r["photo_sha256"]: r["photo"] for r in rows}
    per_table = defaultdict(int)
    for r in rows:
        if r.get("table"):
            per_table[r["table"]] += 1
    cand = [p for p in pack_pages(bd / "photos") if p in pages] or sorted(pages)
    matcher = Matcher(features)
    cache_pages: dict[str, np.ndarray] = {}
    cache_sheets: dict[str, tuple] = {}

    def page_img(pid):
        if pid not in cache_pages:
            cache_pages[pid] = read_page(pages[pid]["image"])
        return cache_pages[pid]

    def sheet_feat(pid):
        if pid not in cache_sheets:
            sh, T = match_sheet(page_img(pid), pid)
            cache_sheets[pid] = (matcher.features(sh, 1600), T, cv2.cvtColor(sh, cv2.COLOR_BGR2GRAY))
        return cache_sheets[pid]

    files = sorted(f for f in in_dir.iterdir() if f.is_file() and f.suffix.lower() in PHOTO_TYPES) \
        if in_dir.exists() else []
    new = 0
    for f in files:
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        if sha in done:
            if done[sha] != f.name and not any(r["photo"] == f.name for r in rows):
                rows.append({"photo": f.name, "photo_sha256": sha, "page": None, "table": None, "crop": None,
                             "status": "rejected", "reason": f"same file as {done[sha]}", "conditions": []})
            continue
        done[sha] = f.name
        new += 1
        base = {"photo": f.name, "photo_sha256": sha}
        try:
            photo = read_photo(f)
        except Exception as e:
            rows.append({**base, "page": None, "table": None, "crop": None, "status": "rejected",
                         "reason": UNREADABLE, "error": str(e)[:200], "conditions": []})
            continue
        base["photo_size"] = [photo.shape[1], photo.shape[0]]
        qr = read_qr(photo)
        found = find_page(photo, [qr] if qr in pages else cand, sheet_feat, matcher)
        pid = found["page"]
        base.update({"qr": qr, "how": ("qr" if qr in pages else "features") if pid else None,
                     "inliers": found.get("inliers"), "ncc": found.get("ncc"), "margin": found.get("margin"),
                     "runner_up": found.get("runner_up"),
                     "H": [[round(float(v), 8) for v in row] for row in found["H"]] if pid else None})
        if pid is None:
            reason = "page not matched with confidence: " + found.get("why", "")
            if qr and qr not in pages:
                reason += f" (QR {qr!r} is not a page of the batch)"
            rows.append({**base, "page": None, "candidate": found.get("page"), "table": None,
                         "crop": None, "status": "rejected", "reason": reason, "conditions": []})
            continue
        H = found["H"]
        for t in pages[pid]["tables"]:
            per_table[t["id"]] += 1
            name = f"{t['id']}_ph{per_table[t['id']]}.jpg"
            row = {**base, "page": pid, "table": t["id"], "rotation": t["rotation"], "crop": None, "quad": None,
                   "turn": None, "turned_upright_deg": None, "view": None, "measures": {}, "cells": {},
                   "conditions": [], "status": "rejected", "reason": None}
            p = place(photo, H, t, page_img(pid), grids.get(t["id"]))
            row.update({"quad": p["quad"], "turn": p["turn"], "measures": p["measures"], "view": p["view"],
                        "cells": p["cells"], "conditions": conditions(p["measures"]),
                        "turned_upright_deg": None if p["turn"] is None else
                        (p["turn"] * 90 + (t["rotation"] or 0)) % 360})
            if p["crop"] is not None:
                sub = "rejected" if p["reason"] else "crops"
                cv2.imwrite(str(photos / sub / name), p["crop"], [cv2.IMWRITE_JPEG_QUALITY, 92])
                row["crop"] = f"{sub}/{name}"
                row["crop_box"] = p["crop_box"]
            row["status"] = "rejected" if p["reason"] else "accepted"
            row["reason"] = p["reason"]
            rows.append(row)
    n_over = apply_overrides(rows, photos)
    tmp = photos / "photos.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(photos / "photos.jsonl")

    def table_of(r):
        return next((t for t in pages.get(r["page"], {}).get("tables", []) if t["id"] == r["table"]), None)

    def dig_of(r):
        t = table_of(r)
        return digital_crop(page_img(r["page"]), t["box"], t["rotation"]) if t else None

    def grid_of(r):
        t = table_of(r)
        return (t, grids.get(r["table"])) if t else (None, None)

    def sheet_img(pid):
        return sheet(page_img(pid), pid)[0] if pid in pages else None

    n_sheets = contact_sheets(rows, photos, in_dir, dig_of, grid_of)
    n_match = match_sheets(rows, photos, in_dir, sheet_img, grid_of)
    acc = sum(1 for r in rows if r["status"] == "accepted")
    part = sum(1 for r in rows if r["status"] == "accepted" and (r.get("view") or {}).get("kind") == "partial")
    why = defaultdict(int)
    for r in rows:
        if r["status"] != "accepted":
            why[(r.get("reason") or "").split(" (")[0].split(":")[0]] += 1
    print(f"intake {batch}: {new} new photos, {len(rows)} rows, {acc} accepted ({part} partial views), "
          f"{len(rows) - acc} rejected, {n_over} overrides, {n_sheets} contact sheets and {n_match} match sheets "
          f"in {photos}")
    for k, v in sorted(why.items(), key=lambda x: -x[1]):
        print(f"  rejected: {k}: {v}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pack")
    p.add_argument("batch")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out")
    p.add_argument("--force", action="store_true")
    i = sp.add_parser("intake")
    i.add_argument("batch")
    i.add_argument("--in", dest="in_dir")
    i.add_argument("--features", choices=["sift", "orb"], default="sift")
    i.add_argument("--out", help="write photos.jsonl, crops and sheets here instead of the batch's photos folder")
    a = ap.parse_args()
    if a.cmd == "pack":
        pack(a.batch, a.n, a.seed, a.out, a.force)
    else:
        intake(a.batch, a.in_dir, a.features, a.out)


if __name__ == "__main__":
    main()
