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
photos.jsonl. Per photo: the EXIF orientation is applied; the page comes from the QR code (OpenCV QRCodeDetector and
QRCodeDetectorAruco, on the photo at three sizes, plain and contrast-equalised), and when no known id is read, from
local features against the sheet of every page in the pack files under photos/ (the clear winner: at least 25 inliers
and at least twice the runner-up), else the photo is "page not found". Features (SIFT by default, ORB with
--features orb; SIFT gave the better results on the tests, see tests/test_r3_photos.py) are matched between the
photo (long side 2000 px, contrast stretched) and the sheet (long side 1600 px) with a ratio test, and the homography
is fitted with MAGSAC (4 px). Every table box of the page (page-image pixels, tables.db) is mapped into the photo;
the crop is the bounding box of the mapped quad plus a margin (1.5% of its long side, at least 8 px), turned upright
by the nearest quarter turn of the page in the photo and then by the table's own rotation, as r3_export does. The
perspective and light of the photo are kept: nothing is flattened. Crops are written to photos/crops/<table
id>_ph<i>.jpg (i counts the photos of that table) at the photo's resolution, JPEG quality 92.

Measures per crop (the table region is also flattened onto the digital crop, at the digital crop's size, for the
measures only; the delivered crop is not flattened):
  skew_deg     largest angle between an edge of the mapped quad and the nearest image axis
  perspective  largest ratio of opposite edge lengths of the quad (1.0 = parallel edges)
  lapvar       variance of the Laplacian of the flattened table at half the digital scale, after dividing out the
               light (grey / its dilated, blurred background) and stretching to the 2nd-98th percentile
  sharpness    the blur score: how much of the digital crop's Laplacian the photo keeps, sum(Lp * Ld) / sum(Ld * Ld)
               over 160 px tiles, each photo tile first shifted onto the digital tile by phase correlation (1.0 =
               as sharp as the digital page). The plain ratio lapvar / lapvar(digital) was tried first and dropped:
               sensor noise in low light raised it to 1.3-4 even on photos blurred past reading
  brightness   mean grey of the flattened table, 0-255
  paper        median grey of the photo where the digital crop is white paper (grey >= 215)
  shadow       1 - darkest / brightest of the same paper level taken per quarter of the table
  width_px     width of the table in the upright crop; width_ratio = width_px / the digital crop's width
  match        correlation of the flattened table with the digital crop (light divided out, blurred, 400 px
               wide); a sanity value only (0.88-1.0 on every test photo of the right page), not a reject rule
Conditions (the request's words) are set when a threshold is passed:
  skew       skew_deg >= 3.0
  bend       perspective >= 1.06
  blur       sharpness < 0.30
  low_light  paper < 120
  shadow     shadow >= 0.25
A crop is rejected (status "rejected", reason given; a crop that could be cut goes to photos/rejected/, never to
crops/) when: the page is not found; the homography has fewer than 25 inliers; a table quad leaves the photo, is
not convex or is mirrored; the table is narrower than 60% of the digital crop's width or under 500 px; sharpness is
under 0.08. The blur thresholds come from synthetic 3024x4032 photos of 7 real pack pages (r3_phototest) blurred
with a Gaussian of sigma 0 to 8 photo pixels, in normal light and in low light with noise: sharpness is 0.43-0.75
unblurred, 0.25-0.56 at sigma 1, 0.15-0.44 at 1.5, 0.09-0.32 at 2, 0.05-0.21 at 2.5, 0.03-0.14 at 3, under 0.07 at
4 and more. Looking at the crops, small Umm Al-Qura Arabic stays readable to sigma 2 and its dots run together from
2.5-3 (sharpness about 0.05-0.08); GASTAT text, larger, stays readable a little longer, and its score is higher at
the same sigma. The other thresholds were set on the test photos: an unplanted photo has skew under 2.5 degrees,
perspective under 1.02, shadow under 0.13 and paper over 230; planted conditions give skew 4-15, perspective
1.07-1.09, shadow 0.44-0.56, paper 90-107.

Output: photos/photos.jsonl, one row per table and photo (photo, photo_sha256, page, table, crop, quad in photo
pixels after EXIF turn, photo_size, how the page was found, inliers, turn, measures, conditions, status, reason),
and one row per photo whose page was not found or that could not be read. photos/sheet_<n>.png contact sheets
show every accepted crop next to the digital crop, and every rejected one with its reason. photos/overrides.yaml
(optional, kept by a person) is applied on every run:
  <crop file name>: accept | reject
  <crop file name>: {status: accept | reject, conditions: [shadow, blur]}
The machine's own values stay in the row as machine_status, machine_conditions and machine_reason. Change the file,
then run intake again (no new photos needed) to apply it.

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

from . import common
from .r3_export import group_of

SEED = 20261206
SHEET_W, SHEET_H = 1654, 2339
MARGIN, FOOTER, QR_PX = 60, 230, 200
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
ROT = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}
TURN = {1: cv2.ROTATE_90_COUNTERCLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_CLOCKWISE}
TAGS = {"skew": 3.0, "bend": 1.06, "blur": 0.30, "low_light": 120, "shadow": 0.25}
MIN_INLIERS, MIN_WIDTH_RATIO, MIN_WIDTH_PX, MIN_SHARPNESS = 25, 0.6, 500, 0.08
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
    for t in db.execute("SELECT id, page, k, box, rotation, status FROM tables ORDER BY page, k"):
        if t["status"] in ("skipped", "not_table"):
            continue
        tabs[t["page"]].append({"id": t["id"], "k": t["k"], "box": json.loads(t["box"]),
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


class Matcher:
    def __init__(self, kind: str = "sift"):
        self.kind = kind
        if kind == "sift":
            self.det = cv2.SIFT_create(nfeatures=12000)
            self.bf = cv2.BFMatcher(cv2.NORM_L2)
            self.ratio = 0.75
        else:
            self.det = cv2.ORB_create(nfeatures=12000, scaleFactor=1.2, nlevels=10, fastThreshold=10)
            self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
            self.ratio = 0.8

    def features(self, img: np.ndarray, long_side: int) -> dict:
        g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        s = min(1.0, long_side / max(g.shape[:2]))
        small = stretch(cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g)
        kp, des = self.det.detectAndCompute(small, None)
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
        H, mask = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 4.0 / dst["scale"], maxIters=10000, confidence=0.999)
        if H is None:
            return None, 0
        return H, int(mask.sum())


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


def flatten_light(gray: np.ndarray) -> np.ndarray:
    bg = cv2.GaussianBlur(cv2.dilate(gray, np.ones((15, 15), np.uint8)), (0, 0), 8)
    return stretch(np.clip(gray.astype(np.float32) * 255.0 / np.maximum(bg.astype(np.float32), 1.0), 0, 255))


def sharpness(photo_gray: np.ndarray, digital_gray: np.ndarray, tile: int = 160) -> tuple[float, float]:
    """(share of the digital crop's Laplacian that the photo keeps, variance of the photo's Laplacian), both at half
    the digital crop's scale after flattening the light. Each tile of the photo is first shifted onto the digital
    crop by phase correlation, so a curved page or a homography off by a pixel does not read as blur."""
    a = cv2.resize(flatten_light(photo_gray), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(flatten_light(digital_gray), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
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


def upright(img: np.ndarray, turn: int, rotation: int) -> np.ndarray:
    if turn in TURN:
        img = cv2.rotate(img, TURN[turn])
    if rotation in ROT:
        img = cv2.rotate(img, ROT[rotation])
    return img


def digital_crop(page: np.ndarray, box: list, rotation: int) -> np.ndarray:
    x0, y0, x1, y1 = box
    return upright(page[y0:y1, x0:x1], 0, rotation)


def place(photo: np.ndarray, H: np.ndarray, box: list, rotation: int, digital: np.ndarray) -> dict:
    """Maps one table box into the photo and measures it. Returns quad, turn, measures, the upright crop (or None)
    and the reject reason (or None)."""
    Hh, Ww = photo.shape[:2]
    x0, y0, x1, y1 = box
    corners = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    q = cv2.perspectiveTransform(corners[None], H)[0]
    out = {"quad": [[round(float(x), 1), round(float(y), 1)] for x, y in q], "turn": None, "measures": {},
           "crop": None, "reason": None}
    area = 0.5 * sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4))
    if not np.isfinite(q).all() or not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        out["reason"] = "table quad is not convex"
        return out
    if area <= 0:
        out["reason"] = "table quad is mirrored"
        return out
    if q[:, 0].min() < 0 or q[:, 1].min() < 0 or q[:, 0].max() > Ww - 1 or q[:, 1].max() > Hh - 1:
        out["reason"] = "table leaves the photo"
        return out
    turn = quarter_turn(H, (x0 + x1) / 2, (y0 + y1) / 2)
    out["turn"] = turn
    skew, persp, lens = edge_measures(q)
    page_w, page_h = (lens[0] + lens[2]) / 2, (lens[1] + lens[3]) / 2
    width_px = page_h if rotation in (90, 270) else page_w
    dig_w = digital.shape[1]
    bw, bh = x1 - x0, y1 - y0
    S = 2.0
    M = np.array([[S, 0, -S * x0], [0, S, -S * y0], [0, 0, 1]]) @ np.linalg.inv(H)
    flat = cv2.warpPerspective(photo, M, (int(bw * S), int(bh * S)), flags=cv2.INTER_LINEAR)
    flat = upright(cv2.resize(flat, (bw, bh), interpolation=cv2.INTER_AREA), 0, rotation)
    fg = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    dg = cv2.cvtColor(digital, cv2.COLOR_BGR2GRAY)
    sharp, lv = sharpness(fg, dg)
    paper, quarters = paper_levels(fg, dg)
    sw = 400 / dg.shape[1]
    a = cv2.GaussianBlur(cv2.resize(flatten_light(fg), None, fx=sw, fy=sw, interpolation=cv2.INTER_AREA), (0, 0), 2)
    b = cv2.GaussianBlur(cv2.resize(flatten_light(dg), None, fx=sw, fy=sw, interpolation=cv2.INTER_AREA), (0, 0), 2)
    match = float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])
    m = {"skew_deg": round(skew, 2), "perspective": round(persp, 3), "lapvar": round(lv, 1),
         "sharpness": round(sharp, 3), "brightness": round(float(fg.mean()), 1),
         "paper": round(paper, 1), "shadow": round(1 - min(quarters) / max(max(quarters), 1.0), 3),
         "width_px": round(width_px), "width_ratio": round(width_px / dig_w, 3), "match": round(match, 3)}
    out["measures"] = m
    bx0, by0 = q.min(0)
    bx1, by1 = q.max(0)
    pad = max(8.0, 0.015 * max(bx1 - bx0, by1 - by0))
    cx0, cy0 = int(max(0, bx0 - pad)), int(max(0, by0 - pad))
    cx1, cy1 = int(min(Ww, math.ceil(bx1 + pad))), int(min(Hh, math.ceil(by1 + pad)))
    out["crop"] = upright(photo[cy0:cy1, cx0:cx1], turn, rotation)
    out["crop_box"] = [cx0, cy0, cx1, cy1]
    if m["width_ratio"] < MIN_WIDTH_RATIO:
        out["reason"] = f"table narrower than {MIN_WIDTH_RATIO:.0%} of the digital crop ({m['width_ratio']:.2f})"
    elif width_px < MIN_WIDTH_PX:
        out["reason"] = f"table under {MIN_WIDTH_PX} px wide ({width_px:.0f})"
    elif m["sharpness"] < MIN_SHARPNESS:
        out["reason"] = f"too blurred to read (sharpness {m['sharpness']:.2f} < {MIN_SHARPNESS})"
    return out


def conditions(m: dict) -> list[str]:
    if not m:
        return []
    tags = []
    if m["skew_deg"] >= TAGS["skew"]:
        tags.append("skew")
    if m["perspective"] >= TAGS["bend"]:
        tags.append("bend")
    if m["sharpness"] < TAGS["blur"]:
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
            r["machine_status"], r["machine_conditions"] = r["status"], r["conditions"]
            r["machine_reason"] = r["reason"]
            if o.get("status") in ("accept", "reject"):
                r["status"] = "accepted" if o["status"] == "accept" else "rejected"
                r["reason"] = None if r["status"] == "accepted" else (r["reason"] or "rejected by a person")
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


def contact_sheets(rows: list[dict], photos: Path, in_dir: Path, page_imgs, per_sheet: int = 6) -> int:
    for old in photos.glob("sheet_*.png"):
        old.unlink()
    TW, TH, CAP = 1800, 470, 70
    tiles = []
    for r in rows:
        tile = np.full((TH + CAP, TW, 3), 255, np.uint8)
        ok = r["status"] == "accepted"
        color = (0, 120, 0) if ok else (0, 0, 200)
        head = f"{Path(r['crop']).name if r.get('crop') else r['photo']}   {r['status'].upper()}"
        head += f"   [{', '.join(r['conditions'])}]" if ok else f"   {r.get('reason')}"
        cv2.putText(tile, head, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
        m = r.get("measures") or {}
        sub = f"photo {r['photo']}  page {r.get('page')}  by {r.get('how')}  inliers {r.get('inliers')}  " + \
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
                b = fit(dig, TW // 2 - 15, TH - 10)
                tile[CAP:CAP + b.shape[0], TW // 2 + 10:TW // 2 + 10 + b.shape[1]] = b
        cv2.line(tile, (0, TH + CAP - 2), (TW, TH + CAP - 2), (180, 180, 180), 2)
        tiles.append(tile)
    n = 0
    for i in range(0, len(tiles), per_sheet):
        n += 1
        cv2.imwrite(str(photos / f"sheet_{n}.png"), np.vstack(tiles[i:i + per_sheet]))
    return n


def intake(batch: str, in_dir: Path | None = None, features: str = "sift") -> list[dict]:
    bd = tables_root() / batch
    photos = bd / "photos"
    in_dir = Path(in_dir) if in_dir else photos / "in"
    for d in ("crops", "rejected"):
        (photos / d).mkdir(parents=True, exist_ok=True)
    db = open_ro(bd / "tables.db")
    pages = batch_pages(db)
    db.close()
    rows = read_rows(photos / "photos.jsonl")
    retry = {r["photo_sha256"] for r in rows if r.get("reason") == UNREADABLE}
    rows = [r for r in rows if r["photo_sha256"] not in retry]
    done = {r["photo_sha256"] for r in rows}
    per_table = defaultdict(int)
    for r in rows:
        if r.get("table"):
            per_table[r["table"]] += 1
    cand = [p for p in pack_pages(photos) if p in pages] or sorted(pages)
    matcher = Matcher(features)
    cache_pages: dict[str, np.ndarray] = {}
    cache_sheets: dict[str, tuple] = {}

    def page_img(pid):
        if pid not in cache_pages:
            cache_pages[pid] = read_page(pages[pid]["image"])
        return cache_pages[pid]

    def sheet_feat(pid):
        if pid not in cache_sheets:
            sh, T = sheet(page_img(pid), pid)
            cache_sheets[pid] = (matcher.features(sh, 1600), T)
        return cache_sheets[pid]

    files = sorted(f for f in in_dir.iterdir() if f.is_file() and f.suffix.lower() in PHOTO_TYPES) \
        if in_dir.exists() else []
    new = 0
    for f in files:
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        if sha in done:
            continue
        done.add(sha)
        new += 1
        base = {"photo": f.name, "photo_sha256": sha}
        try:
            photo = read_photo(f)
        except Exception as e:
            rows.append({**base, "page": None, "table": None, "crop": None, "status": "rejected",
                         "reason": UNREADABLE, "error": str(e)[:200], "conditions": []})
            continue
        base["photo_size"] = [photo.shape[1], photo.shape[0]]
        pf = matcher.features(photo, 2000)
        qr = read_qr(photo)
        pid, how, H, inl = None, None, None, 0
        if qr in pages:
            pid, how = qr, "qr"
            sf, T = sheet_feat(pid)
            Hs, inl = matcher.homography(sf, pf)
            H = Hs @ T if Hs is not None else None
        else:
            scores = []
            for c in cand:
                sf, T = sheet_feat(c)
                Hs, k = matcher.homography(sf, pf)
                scores.append((k, c, Hs @ T if Hs is not None else None))
            scores.sort(key=lambda s: -s[0])
            if scores and scores[0][0] >= MIN_INLIERS and (len(scores) == 1 or scores[0][0] >= 2 * scores[1][0]):
                inl, pid, H = scores[0]
                how = "features"
        base.update({"qr": qr, "how": how, "inliers": inl})
        if pid is None:
            reason = "page not found" + (f" (QR {qr!r} is not a page of the batch)" if qr else "")
            rows.append({**base, "page": None, "table": None, "crop": None, "status": "rejected", "reason": reason,
                         "conditions": []})
            continue
        for t in pages[pid]["tables"]:
            per_table[t["id"]] += 1
            name = f"{t['id']}_ph{per_table[t['id']]}.jpg"
            row = {**base, "page": pid, "table": t["id"], "rotation": t["rotation"], "crop": None, "quad": None,
                   "turn": None, "measures": {}, "conditions": [], "status": "rejected", "reason": None}
            if H is None or inl < MIN_INLIERS:
                row["reason"] = f"fewer than {MIN_INLIERS} RANSAC inliers ({inl})"
                rows.append(row)
                continue
            dig = digital_crop(page_img(pid), t["box"], t["rotation"])
            p = place(photo, H, t["box"], t["rotation"], dig)
            row.update({"quad": p["quad"], "turn": p["turn"], "measures": p["measures"],
                        "conditions": conditions(p["measures"])})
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

    def dig_of(r):
        t = next((t for t in pages.get(r["page"], {}).get("tables", []) if t["id"] == r["table"]), None)
        return digital_crop(page_img(r["page"]), t["box"], t["rotation"]) if t else None

    n_sheets = contact_sheets(rows, photos, in_dir, dig_of)
    acc = sum(1 for r in rows if r["status"] == "accepted")
    why = defaultdict(int)
    for r in rows:
        if r["status"] != "accepted":
            why[(r.get("reason") or "").split(" (")[0]] += 1
    print(f"intake {batch}: {new} new photos, {len(rows)} rows, {acc} accepted, {len(rows) - acc} rejected, "
          f"{n_over} overrides, {n_sheets} contact sheets in {photos}")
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
    a = ap.parse_args()
    if a.cmd == "pack":
        pack(a.batch, a.n, a.seed, a.out, a.force)
    else:
        intake(a.batch, a.in_dir, a.features)


if __name__ == "__main__":
    main()
