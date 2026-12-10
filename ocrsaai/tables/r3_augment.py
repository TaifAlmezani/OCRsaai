"""More training images for R3 tables by changing the image only, so the person-checked label stays true.

  ./tables_r3.sh <batch|all> augment [--out <dir>] [--seed N] [--photo-copies N] [--digital-copies N]
                                     [--severity X] [--transforms a,b,...]
  python -m ocrsaai.tables.r3_augment --batches b1 b2 ... [the same options]

Off unless the setting r3_augment.enabled is true: in tables.yaml (default false), overridden by the file
DATA_ROOT/tables/r3/augment.yaml when it exists (same keys, no r3_augment level). With enabled false the step
prints so and writes nothing. Settings and their defaults: out tables/r3/collected/augmented (relative to
DATA_ROOT), seed 20261206, photo_copies 2, digital_copies 1, severity 1.0 (every range below is scaled by it,
capped at 1.5), transforms all of TRANSFORMS. Command-line options win over the settings.

Sources, per batch (all: the batches of r3_collect.batches in tables.yaml), read from a backup copy of the batch
database (sqlite backup API, read-only connection) and from photos/photos.jsonl; no source file is written:
  digital  every table that is not skipped or not_table and has a label grid (the saved final, else the decided
           grid), as the export cuts it (r3_export.crop_of: full resolution, upright). Source row "R3_<table>".
  photo    every accepted phone photo crop of r3_photos.py (photos.jsonl after the person's overrides). Source
           row "R3_<crop stem>", the id the export gives the photo with --photos add; its view (full or partial
           rows and columns) is carried over, so the augmented image has the same label as its photo.
A source whose group is on the eval side of the split (r3_export.split_of without adding to the registry) is not
augmented: augmented rows are train only, and they stay in the group of their source.

Transforms (TRANSFORMS; each copy draws its own values from a random generator seeded with sha256 of
"<seed>:<source row>:<copy>:<try>", so a rerun gives the same files byte for byte):
  geometry   one 3x3 matrix: rotation by up to 4 degrees, scale (digital 0.45-1.0, so the simulated photo has
             about a phone photo's resolution; photo 0.8-1.15), aspect change up to 8%, perspective (each corner
             moved up to 5% of the size). Never a flip or a mirror (direction matters here), never a quarter
             turn (R3 asks for upright crops). The output canvas holds every corner of the moved image plus a
             margin of 2-8% on each side, so nothing is cut off.
  background the margin and the corners left empty are paper: a near-white tint with faint grain. Without it
             they take the source's own paper colour (median of its lighter half), never repeated edge pixels,
             which drew streaks on the first run.
  light      brightness x0.75-1.12, contrast x0.8-1.1, colour temperature (red and blue x0.92-1.08).
  shadow     a soft linear or round darkening of up to 35% over part of the image.
  print      faint print streaks (rows or columns of pixels lightened or darkened by at most 6%) and a few toner
             specks of 1-2 px.
  blur       one of: Gaussian (sigma 0.3-1.2 px), defocus (disk of radius 0.6-1.6 px), motion (a line of 2-5 px
             at any angle).
  noise      Gaussian (sigma 2-7) plus sensor noise (shot noise growing with brightness, and colour noise).
  jpeg       recompression at quality 45-90.
A digital source always gets geometry, background, light, noise and jpeg (the simulated photo chain) and each of
shadow, print, blur with probability one half; a photo source gets geometry and each other transform with
probability one half (a photo already has its own light, blur and noise). --transforms limits the set.

Legibility floor: text height after the transform = the source's text height (r3_photos.text_height of the source
image) times the smallest stretch of the geometry over the image (smallest singular value of its Jacobian at the
corners and the middle); blur after = sqrt((source blur x that stretch)^2 + added blur^2) with the source blur from
the photo row (blur_px) or 0 for a digital source, and the added blur as the Gaussian sigma of the same full width
at half maximum (defocus: 2 x radius / 2.355; motion: length / 2.355; first set to radius / 2 and length x 0.3, the
standard deviations, which let through motion-blurred copies that could not be read). A draw is dropped when the
text is under AUG_MIN_TEXT_PX 5 px, the blur over AUG_MAX_BLUR_SHARE 0.2 of the text height, or the fidelity under
MIN_FIDELITY: the augmented image warped back onto the source, both light-flattened and smoothed by 0.15 text
heights, correlated with the source. The floor is stricter than the intake of real photos (r3_photos: 4 px, 0.3)
because a copy stacks noise, JPEG and shadow on top of the blur, and the blur measure does not count them: on the
first r3p1 run, copies of 4.6-4.9 px text at blur share 0.28-0.29 passed the intake numbers and their Arabic could
not be read. 0.2 is the share at which the intake tags a photo "blur". A dropped draw is tried again with the next
try number, up to 6 tries; then the copy is given up and counted.

Labels and coordinates: the label is not stored here. Every row names its source row and table; r3_export
--augmented <dir> gives an augmented row the label of its source row (the person-checked table label, or the
partial view of the photo) only when that source row is delivered, and only on the train side. The export rows hold
no field in the pixels of the table image (table_box_in_page is in the page image, which is not changed), so no
field needs moving. Each row stores the geometry as "matrix" (source image pixels to augmented image pixels);
map_boxes moves any box with it (the four corners mapped, then their bounding box), for a field added later.

Output (the folder is rebuilt for the batches of the run; rows of other batches are kept):
  images/<id>.jpg     <source row>_aug<k>, k = 1, 2, ...
  augmented.jsonl     id, image, augmented (true), augmented_from (source row id), source_table, source_kind
                      (digital or photo), source_image, batch, group, group_name, split (train), capture (digital
                      for a digital source, with simulated_photo true; phone_photo for a photo source, with the
                      photo's conditions), view (photo sources), augment {seed, copy, try, transforms with their
                      values, matrix, text_px, blur_px, fidelity}
  report.md           counts by batch and kind, copies given up by reason
  sheet_<n>.jpg       contact sheets: each source next to its augmented copies
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import common, r3_collect, r3_export, r3_photos

TRANSFORMS = ("geometry", "background", "light", "shadow", "print", "blur", "noise", "jpeg")
DEFAULTS = {"enabled": False, "out": "tables/r3/collected/augmented", "seed": 20261206, "photo_copies": 2,
            "digital_copies": 1, "severity": 1.0, "transforms": list(TRANSFORMS)}
MIN_FIDELITY = 0.5
AUG_MIN_TEXT_PX, AUG_MAX_BLUR_SHARE = 5.0, 0.2
TRIES = 6
FWHM = 2 * math.sqrt(2 * math.log(2))
DIGITAL_ALWAYS = ("geometry", "background", "light", "noise", "jpeg")


def settings() -> dict:
    st = dict(DEFAULTS)
    st.update((yaml.safe_load(open(common.REPO / "tables.yaml")) or {}).get("r3_augment") or {})
    extra = common.DATA / "tables" / "r3" / "augment.yaml"
    if extra.is_file():
        st.update(yaml.safe_load(open(extra)) or {})
    return st


def rng_of(seed: int, source: str, copy: int, attempt: int) -> np.random.Generator:
    h = hashlib.sha256(f"{seed}:{source}:{copy}:{attempt}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "big"))


def map_boxes(M: np.ndarray, boxes: list) -> list[list[float]]:
    out = []
    for b in boxes:
        q = cv2.perspectiveTransform(np.float32([[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]]),
                                     np.asarray(M, np.float64))[0]
        out.append([round(float(q[:, 0].min()), 2), round(float(q[:, 1].min()), 2),
                    round(float(q[:, 0].max()), 2), round(float(q[:, 1].max()), 2)])
    return out


def min_stretch(M: np.ndarray, w: int, h: int) -> float:
    """Smallest singular value of the Jacobian of the homography M at the corners and the middle of a w x h image."""
    out = []
    for x, y in ((0, 0), (w, 0), (w, h), (0, h), (w / 2, h / 2)):
        d = M[2, 0] * x + M[2, 1] * y + M[2, 2]
        u = (M[0, 0] * x + M[0, 1] * y + M[0, 2]) / d
        v = (M[1, 0] * x + M[1, 1] * y + M[1, 2]) / d
        J = np.array([[M[0, 0] - u * M[2, 0], M[0, 1] - u * M[2, 1]],
                      [M[1, 0] - v * M[2, 0], M[1, 1] - v * M[2, 1]]]) / d
        out.append(float(np.linalg.svd(J, compute_uv=False).min()))
    return min(out)


def geometry(rng, w: int, h: int, kind: str, sev: float) -> tuple[np.ndarray, tuple[int, int], dict]:
    """The matrix from source pixels to output pixels and the output size; every source corner lands inside."""
    ang = float(rng.uniform(-4, 4) * sev)
    lo, hi = (0.45, 1.0) if kind == "digital" else (0.8, 1.15)
    s = float(rng.uniform(lo, hi))
    asp = float(1 + rng.uniform(-0.08, 0.08) * sev)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jit = rng.uniform(-0.05, 0.05, (4, 2)) * sev * np.array([w, h])
    dst = (src + jit).astype(np.float32)
    P = cv2.getPerspectiveTransform(src, dst)
    a = math.radians(ang)
    A = np.array([[s * asp * math.cos(a), -s * math.sin(a), 0], [s * asp * math.sin(a), s * math.cos(a), 0],
                  [0, 0, 1]])
    M = A @ P
    q = cv2.perspectiveTransform(src[None], M)[0]
    ow, oh = q[:, 0].max() - q[:, 0].min(), q[:, 1].max() - q[:, 1].min()
    m = rng.uniform(0.02, 0.08, 4) * np.array([ow, oh, ow, oh])
    T = np.array([[1, 0, m[0] - q[:, 0].min()], [0, 1, m[1] - q[:, 1].min()], [0, 0, 1]])
    M = T @ M
    size = (int(math.ceil(ow + m[0] + m[2])), int(math.ceil(oh + m[1] + m[3])))
    return M, size, {"rotate_deg": round(ang, 2), "scale": round(s, 3), "aspect": round(asp, 3),
                     "corner_jitter": [[round(float(v), 1) for v in r] for r in jit], "margin": [round(float(v))
                                                                                                for v in m]}


def paper(rng, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    tint = np.array([rng.uniform(225, 250), rng.uniform(228, 250), rng.uniform(228, 252)], np.float32)
    grain = cv2.GaussianBlur(rng.normal(0, 3, (h, w)).astype(np.float32), (0, 0), 1.2)
    return np.clip(tint[None, None, :] + grain[:, :, None], 0, 255)


def disk(r: float) -> np.ndarray:
    n = int(math.ceil(r)) * 2 + 1
    y, x = np.mgrid[:n, :n] - n // 2
    k = (x * x + y * y <= r * r + 0.25).astype(np.float32)
    return k / k.sum()


def line(length: float, ang: float) -> np.ndarray:
    n = int(math.ceil(length)) | 1
    k = np.zeros((n, n), np.float32)
    c = n // 2
    dx, dy = math.cos(math.radians(ang)) * length / 2, math.sin(math.radians(ang)) * length / 2
    cv2.line(k, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1.0, 1, cv2.LINE_AA)
    return k / k.sum()


def augment(img: np.ndarray, kind: str, rng, sev: float, allowed) -> tuple[np.ndarray, np.ndarray, list, float]:
    """One augmented copy. Returns the image, the geometry matrix (identity when geometry is off), the list of
    transforms with their values, and the added blur as a Gaussian sigma."""
    sev = min(1.5, max(0.0, sev))
    h, w = img.shape[:2]
    always = DIGITAL_ALWAYS if kind == "digital" else ("geometry",)
    use = [t for t in TRANSFORMS if t in allowed and (t in always or rng.random() < 0.5)]
    done = []
    M, size = np.eye(3), (w, h)
    out = img.astype(np.float32)
    if "geometry" in use:
        M, size, info = geometry(rng, w, h, kind, sev)
        mask = cv2.warpPerspective(np.ones((h, w), np.float32), M, size, flags=cv2.INTER_LINEAR)[:, :, None]
        warped = cv2.warpPerspective(out, M, size, flags=cv2.INTER_AREA if info["scale"] < 1 else cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
        if "background" in use:
            back = paper(rng, size)
        else:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            back = np.broadcast_to(np.median(img[g >= np.median(g)], 0).astype(np.float32), (size[1], size[0], 3))
        out = warped * mask + back * (1 - mask)
        done.append({"name": "geometry", **info})
        if "background" in use:
            done.append({"name": "background"})
    H, W = out.shape[:2]
    if "light" in use:
        b, c = float(rng.uniform(0.75, 1.12)), float(rng.uniform(0.8, 1.1))
        rb = [float(rng.uniform(0.92, 1.08)), float(rng.uniform(0.92, 1.08))]
        b, c = 1 + (b - 1) * sev, 1 + (c - 1) * sev
        mean = out.mean()
        out = (out - mean) * c + mean * b
        out[:, :, 0] *= 1 + (rb[1] - 1) * sev
        out[:, :, 2] *= 1 + (rb[0] - 1) * sev
        done.append({"name": "light", "brightness": round(b, 3), "contrast": round(c, 3),
                     "red": round(rb[0], 3), "blue": round(rb[1], 3)})
    if "shadow" in use:
        depth = float(rng.uniform(0.1, 0.35) * sev)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        if rng.random() < 0.5:
            a = rng.uniform(0, 2 * math.pi)
            d = (xx - W * rng.uniform(0.2, 0.8)) * math.cos(a) + (yy - H * rng.uniform(0.2, 0.8)) * math.sin(a)
            soft = max(W, H) * float(rng.uniform(0.03, 0.15))
            sh = 1 / (1 + np.exp(-d / soft))
            how = "linear"
        else:
            cx, cy, rr = W * rng.uniform(0, 1), H * rng.uniform(0, 1), max(W, H) * rng.uniform(0.2, 0.6)
            sh = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rr * rr))
            how = "round"
        out = out * (1 - depth * sh)[:, :, None]
        done.append({"name": "shadow", "kind": how, "depth": round(depth, 3)})
    if "print" in use:
        n = int(rng.integers(1, 5))
        axis = int(rng.integers(0, 2))
        for _ in range(n):
            pos = int(rng.integers(0, (W if axis else H)))
            wid = int(rng.integers(1, 3))
            f = 1 + float(rng.uniform(-0.06, 0.06)) * sev
            if axis:
                out[:, pos:pos + wid] *= f
            else:
                out[pos:pos + wid, :] *= f
        specks = int(rng.integers(0, 12))
        for _ in range(specks):
            cv2.circle(out, (int(rng.integers(0, W)), int(rng.integers(0, H))), int(rng.integers(1, 3)),
                       (60.0, 60.0, 60.0), -1, cv2.LINE_AA)
        done.append({"name": "print", "streaks": n, "axis": "columns" if axis else "rows", "specks": specks})
    added = 0.0
    if "blur" in use:
        k = int(rng.integers(0, 3))
        if k == 0:
            s = float(rng.uniform(0.3, 1.2) * sev)
            out = cv2.GaussianBlur(out, (0, 0), max(s, 0.01))
            added = s
            done.append({"name": "blur", "kind": "gaussian", "sigma": round(s, 2)})
        elif k == 1:
            r = float(rng.uniform(0.6, 1.6) * sev)
            out = cv2.filter2D(out, -1, disk(r), borderType=cv2.BORDER_REPLICATE)
            added = 2 * r / FWHM
            done.append({"name": "blur", "kind": "defocus", "radius": round(r, 2)})
        else:
            ln, ang = float(rng.uniform(2, 5) * sev), float(rng.uniform(0, 180))
            out = cv2.filter2D(out, -1, line(max(ln, 1.0), ang), borderType=cv2.BORDER_REPLICATE)
            added = ln / FWHM
            done.append({"name": "blur", "kind": "motion", "length": round(ln, 2), "angle": round(ang, 1)})
    if "noise" in use:
        g = float(rng.uniform(2, 7) * sev)
        shot = float(rng.uniform(0.2, 0.8) * sev)
        out = out + rng.normal(0, g, out.shape) + rng.normal(0, 1, out.shape) * np.sqrt(np.clip(out, 0, 255)) * shot
        out = out + rng.normal(0, g / 2, (H, W, 1))
        done.append({"name": "noise", "gaussian": round(g, 2), "shot": round(shot, 3)})
    out = np.clip(out, 0, 255).astype(np.uint8)
    if "jpeg" in use:
        q = int(rng.integers(45, 91))
        _, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        done.append({"name": "jpeg", "quality": q})
    return out, M, done, added


def fidelity(src: np.ndarray, aug: np.ndarray, M: np.ndarray, text_px: float) -> float:
    """Correlation of the augmented image warped back onto the source with the source (light-flattened, smoothed
    by 0.15 text heights)."""
    h, w = src.shape[:2]
    back = cv2.warpPerspective(aug, np.linalg.inv(M), (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    sg = max(0.8, 0.15 * text_px)
    a = cv2.GaussianBlur(r3_photos.flatten_light(cv2.cvtColor(back, cv2.COLOR_BGR2GRAY)).astype(np.float32),
                         (0, 0), sg)
    b = cv2.GaussianBlur(r3_photos.flatten_light(cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)).astype(np.float32),
                         (0, 0), sg)
    return r3_photos.ncc(a, b)


def make_copy(src: np.ndarray, kind: str, source_id: str, k: int, seed: int, sev: float, allowed, src_blur: float,
              text_src: float) -> tuple[np.ndarray | None, dict]:
    """Copy k of a source, retried until it passes the legibility floor. Returns (image or None, info)."""
    why = Counter()
    for attempt in range(TRIES):
        rng = rng_of(seed, source_id, k, attempt)
        img, M, done, added = augment(src, kind, rng, sev, allowed)
        st = min_stretch(M, src.shape[1], src.shape[0])
        text = text_src * st
        blur = math.sqrt((src_blur * st) ** 2 + added ** 2)
        fid = fidelity(src, img, M, text_src) if text >= AUG_MIN_TEXT_PX else 0.0
        info = {"seed": seed, "copy": k, "try": attempt, "transforms": done,
                "matrix": [[round(float(v), 8) for v in row] for row in M], "text_px": round(text, 2),
                "blur_px": round(blur, 2), "fidelity": round(fid, 3)}
        if text < AUG_MIN_TEXT_PX:
            why["text too small"] += 1
        elif blur > AUG_MAX_BLUR_SHARE * text:
            why["too blurred"] += 1
        elif fid < MIN_FIDELITY:
            why["fidelity under the floor"] += 1
        else:
            return img, info
    return None, {"given_up": dict(why)}


def sources(batch: str, db_path: Path) -> list[dict]:
    """Digital and photo sources of one batch (see the module doc), eval groups left out."""
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    grids = r3_photos.batch_grids(db)
    out = []
    side = {}
    for t in db.execute("SELECT * FROM tables ORDER BY id"):
        if t["status"] in ("skipped", "not_table") or t["id"] not in grids:
            continue
        p = db.execute("SELECT * FROM pages WHERE id=?", (t["page"],)).fetchone()
        rec = json.loads(p["rec"])
        group, name = r3_export.group_of(rec)
        split = r3_export.split_of(group, record=False)
        side[t["id"]] = (group, name, split)
        if split != "train":
            continue
        out.append({"kind": "digital", "id": "R3_" + t["id"], "table": t["id"], "batch": batch, "group": group,
                    "group_name": name, "load": (lambda t=t, p=p: r3_export.crop_of(t, p)),
                    "image": f"{t['page']} box {json.loads(t['box'])}", "capture": "scan" if rec.get("scan")
                    else "digital"})
    db.close()
    phdir = common.DATA / "tables" / batch / "photos"
    for rows in r3_export.accepted_photos(phdir).values():
        for r in rows:
            g = side.get(r["table"])
            if not g or g[2] != "train" or not (phdir / r["crop"]).is_file():
                continue
            out.append({"kind": "photo", "id": "R3_" + Path(r["crop"]).stem, "table": r["table"], "batch": batch,
                        "group": g[0], "group_name": g[1], "photo_crop": r["crop"], "view": r.get("view"),
                        "conditions": r.get("conditions") or [], "blur_px": (r.get("measures") or {}).get("blur_px")
                        or 0.0, "load": (lambda f=phdir / r["crop"]: cv2.imread(str(f))),
                        "image": str((phdir / r["crop"]).relative_to(common.DATA))})
    return out


def contact_sheets(pairs: list[tuple[np.ndarray, list[np.ndarray], str]], out: Path) -> int:
    for old in out.glob("sheet_*.jpg"):
        old.unlink()
    TW, TH, CAP = 1800, 420, 40
    tiles = []
    for src, augs, title in pairs:
        tile = np.full((TH + CAP, TW, 3), 255, np.uint8)
        cv2.putText(tile, title[:150], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
        n = 1 + len(augs)
        cw = TW // n
        for i, im in enumerate([src] + augs):
            a = r3_photos.fit(im, cw - 10, TH - 10)
            tile[CAP:CAP + a.shape[0], i * cw + 5:i * cw + 5 + a.shape[1]] = a
        tiles.append(tile)
    n = 0
    for i in range(0, len(tiles), 6):
        n += 1
        cv2.imwrite(str(out / f"sheet_{n}.jpg"), np.vstack(tiles[i:i + 6]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return n


def run(batches: list[str], out: Path, seed: int, photo_copies: int, digital_copies: int, sev: float,
        allowed) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    old = [r for r in r3_photos.read_rows(out / "augmented.jsonl") if r.get("batch") not in batches]
    keep_imgs = {Path(r["image"]).name for r in old}
    rows, pairs, gave_up, counts = [], [], Counter(), Counter()
    with tempfile.TemporaryDirectory() as tmp:
        for b in batches:
            copy = Path(tmp) / f"{b}.tables.db"
            r3_collect.backup(b, common.DATA / "tables" / b / "tables.db", copy, 30.0)
            for s in sources(b, copy):
                src = s["load"]()
                if src is None:
                    gave_up["source image missing"] += 1
                    continue
                text_src = r3_photos.text_height(cv2.cvtColor(src, cv2.COLOR_BGR2GRAY))
                n = photo_copies if s["kind"] == "photo" else digital_copies
                augs = []
                for k in range(1, n + 1):
                    img, info = make_copy(src, s["kind"], s["id"], k, seed, sev, allowed, s.get("blur_px", 0.0),
                                          text_src)
                    if img is None:
                        for why, c in info["given_up"].items():
                            gave_up[why] += c
                        gave_up["copies given up"] += 1
                        continue
                    rid = f"{s['id']}_aug{k}"
                    cv2.imwrite(str(out / "images" / f"{rid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    keep_imgs.add(f"{rid}.jpg")
                    row = {"id": rid, "image": f"images/{rid}.jpg", "augmented": True, "augmented_from": s["id"],
                           "source_table": s["table"], "source_kind": s["kind"], "source_image": s["image"],
                           "batch": b, "group": s["group"], "group_name": s["group_name"], "split": "train"}
                    if s["kind"] == "photo":
                        row.update({"capture": "phone_photo", "conditions": s["conditions"], "view": s["view"],
                                    "photo_crop": s["photo_crop"]})
                    else:
                        row.update({"capture": s["capture"], "simulated_photo": True})
                    row["augment"] = info
                    rows.append(row)
                    counts[(b, s["kind"])] += 1
                    augs.append(img)
                if augs:
                    pairs.append((src, augs, f"{s['id']}  ({s['kind']}, text {text_src:.1f} px)  ->  "
                                  + ", ".join(f"aug{i + 1}" for i in range(len(augs)))))
    for f in (out / "images").iterdir():
        if f.name not in keep_imgs:
            f.unlink()
    allrows = sorted(old + rows, key=lambda r: r["id"])
    tmpf = out / "augmented.jsonl.tmp"
    with open(tmpf, "w", encoding="utf-8") as f:
        for r in allrows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmpf.replace(out / "augmented.jsonl")
    n_sheets = contact_sheets(pairs, out)
    rep = [f"# R3 augmented images: {', '.join(batches)}", "",
           f"Seed {seed}, severity {sev}, copies per photo {photo_copies}, per digital table {digital_copies}, "
           f"transforms {', '.join(allowed)}.", "",
           "Augmented rows are train only, stay in the group of their source and are not counted in the R3 "
           "minimums. A row gets its label in the export (r3_export --augmented) only when its source row is "
           "delivered.", "", "| Batch | Kind | Rows |", "|---|---|---:|"]
    rep += [f"| {b} | {k} | {n} |" for (b, k), n in sorted(counts.items())]
    rep += ["", f"Rows in the folder (all batches): {len(allrows)}.", "", "Given up or dropped draws:", ""]
    rep += [f"- {k}: {v}" for k, v in gave_up.items()] or ["- none"]
    (out / "report.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
    print(f"{n_sheets} contact sheets in {out}")
    return {"rows": len(rows), "by": {f"{b}/{k}": n for (b, k), n in counts.items()}, "gave_up": dict(gave_up),
            "sheets": n_sheets}


def main(argv: list[str] | None = None) -> dict | None:
    st = settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--photo-copies", type=int)
    ap.add_argument("--digital-copies", type=int)
    ap.add_argument("--severity", type=float)
    ap.add_argument("--transforms")
    a = ap.parse_args(argv)
    if not st.get("enabled"):
        print("augment is off: set r3_augment.enabled: true in tables.yaml or enabled: true in "
              f"{common.DATA / 'tables' / 'r3' / 'augment.yaml'}. Nothing was written.")
        return None
    batches = list(dict.fromkeys(a.batches or r3_collect.settings().get("batches") or []))
    if not batches:
        raise SystemExit("no batches: pass --batches or set r3_collect.batches in tables.yaml")
    allowed = [t.strip() for t in (a.transforms.split(",") if a.transforms else st["transforms"])]
    bad = [t for t in allowed if t not in TRANSFORMS]
    if bad:
        raise SystemExit(f"unknown transforms {bad}; known: {', '.join(TRANSFORMS)}")
    out = Path(a.out) if a.out else common.DATA / st["out"]
    return run(batches, out, a.seed if a.seed is not None else int(st["seed"]),
               a.photo_copies if a.photo_copies is not None else int(st["photo_copies"]),
               a.digital_copies if a.digital_copies is not None else int(st["digital_copies"]),
               a.severity if a.severity is not None else float(st["severity"]), allowed)


if __name__ == "__main__":
    main()
