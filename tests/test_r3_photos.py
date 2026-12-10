"""R3 phone photos on a made-up batch in a temp folder: the print pack, synthetic photos of its sheets (sheet on a
darker textured desk, perspective warp, quarter turns, EXIF turn, shadow, low light, blur, JPEG), the intake (page
by QR or by features, table quad, upright crop, conditions, rejects, re-run, overrides), the export with
--photos none / replace / add, and the checker on photo rows."""
import json
import math
import sys

import cv2
import numpy as np
import pytest
from PIL import Image

from ocrsaai.tables import common, r3_check, r3_export, r3_format, r3_photos
from ocrsaai.tables.db import DB

PHOTO_W, PHOTO_H = 2268, 3024
GRID = {"dir": "rtl", "by": "A", "cells": [
    {"r": 0, "c": 0, "rs": 1, "cs": 1, "th": True, "text": "السنة"},
    {"r": 0, "c": 1, "rs": 1, "cs": 1, "th": True, "text": "العدد"},
    {"r": 1, "c": 0, "rs": 1, "cs": 1, "th": False, "text": "٢٠٢١"},
    {"r": 1, "c": 1, "rs": 1, "cs": 1, "th": False, "text": "١٢٥"}]}


def page_image(seed, tables=((150, 520, 1500, 1500),), w=1653, h=2339):
    """A white page with a title, random text lines and ruled tables of random numbers (boxes x0, y0, x1, y1)."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, f"Report {seed}: table of values", (150, 160), font, 1.6, (0, 0, 0), 3, cv2.LINE_AA)
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZabdefghkmnpqrstuwxyz0123456789"
    y = 240
    while y < h - 120:
        if not any(t[1] - 40 < y < t[3] + 40 for t in tables):
            x = 150
            while x < w - 300:
                word = "".join(rng.choice(list(letters), int(rng.integers(3, 9))))
                cv2.putText(img, word, (x, y), font, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
                x += 22 * len(word) + 30
        y += 48
    for x0, y0, x1, y1 in tables:
        rows, cols = 12, 5
        cv2.rectangle(img, (x0, y0), (x1, y0 + (y1 - y0) // rows), (215, 225, 240), -1)
        for i in range(rows + 1):
            yy = y0 + i * (y1 - y0) // rows
            cv2.line(img, (x0, yy), (x1, yy), (0, 0, 0), 2)
        for j in range(cols + 1):
            xx = x0 + j * (x1 - x0) // cols
            cv2.line(img, (xx, y0), (xx, y1), (0, 0, 0), 2)
        for i in range(rows):
            for j in range(cols):
                txt = f"{rng.integers(10, 99999):,}" if i else f"Col {j + 1}"
                cx = x0 + j * (x1 - x0) // cols + 20
                cy = y0 + i * (y1 - y0) // rows + (y1 - y0) // rows // 2 + 12
                cv2.putText(img, txt, (cx, cy), font, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def desk(w, h, rng):
    base = np.array([60, 85, 120], np.float32)
    low = cv2.resize(rng.normal(0, 1, (8, 6)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    grain = cv2.resize(rng.normal(0, 1, (h // 8, w // 8)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    stripes = np.sin(np.linspace(0, 60, h))[:, None] * 6
    out = base[None, None, :] + (low * 18 + grain * 8 + stripes)[:, :, None]
    return np.clip(out, 0, 255).astype(np.float32)


def photograph(sheet, seed=0, scale=0.85, angle=2.0, persp=0.02, turn=0, shadow=0.0, light=1.0, blur=0.0,
               noise=2.0, jpeg=88, shift=(0.0, 0.0), w=PHOTO_W, h=PHOTO_H):
    """A synthetic phone photo of a printed sheet. Returns the photo and the homography sheet -> photo.
    scale: share of the photo height the sheet covers; angle in degrees; persp: how much the far edge shrinks;
    turn: quarter turns clockwise of the stored photo; shadow: depth of a soft shadow over part of the sheet;
    light: overall brightness factor; blur: Gaussian sigma in photo pixels."""
    rng = np.random.default_rng(seed)
    sh, sw = sheet.shape[:2]
    k = scale * h / sh
    cx, cy = w / 2 + shift[0] * w, h / 2 + shift[1] * h
    half = np.array([[-sw, -sh], [sw, -sh], [sw, sh], [-sw, sh]], np.float64) * k / 2
    half[0, 0] += persp * sw * k / 2
    half[1, 0] -= persp * sw * k / 2
    half += rng.normal(0, persp * 0.15 * sw * k, half.shape)
    a = math.radians(angle)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    dst = (half @ rot.T + [cx, cy]).astype(np.float32)
    src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    H = cv2.getPerspectiveTransform(src, dst)
    paper = cv2.warpPerspective(sheet.astype(np.float32) * 0.97, H, (w, h), flags=cv2.INTER_CUBIC)
    mask = cv2.warpPerspective(np.ones((sh, sw), np.float32), H, (w, h))[:, :, None]
    img = desk(w, h, rng) * (1 - mask) + paper * mask
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    vign = 1 - 0.12 * (((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2) * 4
    light_map = vign * light
    if shadow:
        d = (xx - w * 0.55) * 0.8 + (yy - h * 0.35) * 0.6
        light_map = light_map * (1 - shadow / (1 + np.exp(-d / 60)))
    img = img * light_map[:, :, None]
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    img = img + rng.normal(0, noise, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg])
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    for _ in range(turn % 4):
        hh = img.shape[0]
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        H = np.array([[0, -1, hh], [1, 0, 0], [0, 0, 1]], float) @ H
    return img, H


def true_quad(H_sheet_photo, T, box):
    x0, y0, x1, y1 = box
    c = np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]])
    return cv2.perspectiveTransform(c, H_sheet_photo @ T)[0]


def iou(a, b):
    a, b = np.float32(a), np.float32(b)
    inter, _ = cv2.intersectConvexConvex(a, b)
    return inter / (cv2.contourArea(a) + cv2.contourArea(b) - inter)


def upright_turn(crop, digital):
    """The quarter turn (0-3, clockwise) that best lines the crop up with the digital crop."""
    def grey(img, size=None):
        g = r3_photos.flatten_light(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        return cv2.resize(g, size or (200, int(200 * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA)
    d = grey(digital)
    scores = []
    for k in range(4):
        g = grey(np.rot90(crop, -k).copy(), (d.shape[1], d.shape[0]))
        scores.append(float(cv2.matchTemplate(cv2.GaussianBlur(g, (0, 0), 2), cv2.GaussianBlur(d, (0, 0), 2),
                                              cv2.TM_CCOEFF_NORMED)[0, 0]))
    return int(np.argmax(scores))


PAGES = {"P1": ((150, 520, 1500, 1500),), "P2": ((150, 300, 1500, 1100), (150, 1350, 1500, 2150)),
         "P3": ((200, 700, 1450, 1900),), "P4": ((150, 520, 1500, 1500),), "S1": ((150, 520, 1500, 1500),)}


def make_batch(tmp_path, monkeypatch):
    """Batch "ph": P1 (one table), P2 (two tables), P3 (one table, landscape page), P4 (its table skipped),
    S1 (a scan). Every kept table is person-saved by A."""
    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setattr(common, "HOST_DATA", tmp_path)
    monkeypatch.setattr(r3_export, "DATA", tmp_path)
    monkeypatch.setattr(r3_export, "SPLITS", tmp_path / "tables" / "r3" / "splits.json")
    monkeypatch.setattr(r3_export, "MANIFEST", tmp_path / "none.jsonl")
    bd = tmp_path / "tables" / "ph"
    bd.mkdir(parents=True)
    db = DB(bd / "tables.db")
    for i, (pid, boxes) in enumerate(PAGES.items()):
        img = page_image(i + 1, boxes)
        if pid == "P3":
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            boxes = tuple((y0, 1653 - x1, y1, 1653 - x0) for x0, y0, x1, y1 in boxes)
        path = tmp_path / "pages" / f"{pid}.png"
        path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(path), img)
        rec = {"id": pid, "source": "gastat", "pdf": str(tmp_path / f"{pid[0]}{i % 2}.pdf"), "page": i + 1,
               "scan": pid == "S1"}
        db.add_page(rec, "new", image=str(path), size=[img.shape[1], img.shape[0]])
        for k, b in enumerate(boxes):
            tid = f"{pid}_t{k}"
            db.add_table(tid, pid, k, list(b), "", 1.0)
            db.set_table(tid, status="skipped" if pid == "P4" else "reviewed",
                         final=GRID, rotation=90 if pid == "P3" else 0)
    db.c.close()
    (tmp_path / "people.yaml").write_text("A: L01\n")
    return tmp_path


@pytest.fixture
def batch(tmp_path, monkeypatch):
    return make_batch(tmp_path, monkeypatch)


def sheet_of(data, pid):
    img = cv2.imread(str(data / "pages" / f"{pid}.png"))
    return r3_photos.sheet(img, pid)


def boxes_of(data, pid):
    db = r3_photos.open_ro(data / "tables" / "ph" / "tables.db")
    out = {t["id"]: (json.loads(t["box"]), t["rotation"]) for t in db.execute("SELECT * FROM tables WHERE page=?",
                                                                             (pid,))}
    db.close()
    return out


def test_pack(batch):
    rows = r3_photos.pack("ph", 3)
    pk = batch / "tables" / "ph" / "photos" / "pack"
    assert {r["page"] for r in rows} <= {"P1", "P2", "P3"} and sum(len(r["tables"]) for r in rows) == 3
    assert (pk / "pack.pdf").read_bytes()[:5] == b"%PDF-" and "100%" in (pk / "README.txt").read_text()
    assert [json.loads(x)["sheet"] for x in open(pk / "pack.jsonl")] == list(range(1, len(rows) + 1))
    assert (batch / "tables" / "ph" / "photos" / "in").is_dir()
    rows = r3_photos.pack("ph", 10, out=batch / "pk2")
    assert sorted(r["page"] for r in rows) == ["P1", "P2", "P3"]
    img = cv2.imread(str(batch / "pages" / "P3.png"))
    sh, T = r3_photos.sheet(img, "P3")
    assert sh.shape[:2] == (r3_photos.SHEET_H, r3_photos.SHEET_W)
    corners = cv2.perspectiveTransform(np.float32([[[0, 0], [img.shape[1], img.shape[0]]]]), T)[0]
    foot = r3_photos.SHEET_H - r3_photos.MARGIN - r3_photos.FOOTER
    assert corners[:, 1].max() <= foot and corners.min() >= r3_photos.MARGIN - 1
    assert r3_photos.read_qr(sh) == "P3"
    assert (sh[foot + 1:r3_photos.SHEET_H - r3_photos.MARGIN - r3_photos.QR_PX] == 255).all()


def test_choose_spreads_groups_and_pdfs():
    pages = {f"g{g}_d{d}_p{p}": {"rec": {"source": "x", "pdf": f"/a/g{g}d{d}.pdf"}, "tables": [1]}
             for g in range(3) for d in range(2) for p in range(4)}
    for pid, p in pages.items():
        p["rec"]["source"] = pid.split("_")[0]
    picked = r3_photos.choose(pages, 6)
    assert len(picked) == 6
    assert len({p.split("_")[0] for p in picked}) == 3 and len({p.rsplit("_", 1)[0] for p in picked}) == 6
    assert r3_photos.choose(pages, 6) == picked
    pages["big"] = {"rec": {"source": "y", "pdf": "/a/y.pdf"}, "tables": [1] * 5}
    assert sum(len(pages[p]["tables"]) for p in r3_photos.choose(pages, 7, seed=1)) == 7


CASES = {
    "easy": dict(pid="P1", seed=1, scale=0.85, angle=1.5, persp=0.02),
    "medium": dict(pid="P1", seed=2, scale=0.8, angle=12, persp=0.16),
    "turned": dict(pid="P1", seed=3, scale=0.85, angle=1.5, persp=0.02, turn=1),
    "upside": dict(pid="P2", seed=4, scale=0.85, angle=-2, persp=0.03, turn=2),
    "landscape_page": dict(pid="P3", seed=5, scale=0.85, angle=2, persp=0.03, turn=3),
    "shadow": dict(pid="P1", seed=6, scale=0.85, angle=1, persp=0.02, shadow=0.6),
    "low_light": dict(pid="P1", seed=7, scale=0.85, angle=1, persp=0.02, light=0.4, noise=5),
    "mild_blur": dict(pid="P1", seed=8, scale=0.85, angle=1, persp=0.02, blur=4.0),
    "far": dict(pid="P1", seed=9, scale=0.6, angle=4, persp=0.04),
    "too_far": dict(pid="P1", seed=12, scale=0.18, angle=2, persp=0.02),
    "heavy_blur": dict(pid="P1", seed=10, scale=0.85, angle=1, persp=0.02, blur=9),
    "cut": dict(pid="P1", seed=11, scale=0.85, angle=1, persp=0.02, shift=(0.0, -0.35)),
}
WANT = {"easy": ([], True), "medium": (["skew", "bend"], True), "turned": ([], True), "upside": ([], True),
        "landscape_page": ([], True), "shadow": (["shadow"], True), "low_light": (["low_light"], True),
        "mild_blur": (["blur"], True), "far": (["skew"], True), "too_far": (None, False), "heavy_blur": (None, False),
        "cut": (None, False)}


def run_cases(batch, cases, features="sift"):
    """Photographs each case into photos/in and runs the intake. Returns rows by photo name and the true quads."""
    ind = batch / "tables" / "ph" / "photos" / "in"
    ind.mkdir(parents=True, exist_ok=True)
    truth = {}
    for name, c in cases.items():
        c = dict(c)
        pid = c.pop("pid")
        sh, T = sheet_of(batch, pid)
        if c.pop("no_qr", False):
            y = r3_photos.SHEET_H - r3_photos.MARGIN - r3_photos.QR_PX
            sh = sh.copy()
            sh[y - 10:, :] = 255
            cv2.putText(sh, "x", (100, y + 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 5)
        img, H = photograph(sh, **c)
        cv2.imwrite(str(ind / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        truth[name] = {tid: true_quad(H, T, box) for tid, (box, _) in boxes_of(batch, pid).items()}
    rows = r3_photos.intake("ph", features=features)
    by = {}
    for r in rows:
        by.setdefault(r["photo"].rsplit(".", 1)[0], []).append(r)
    return by, truth


def test_intake_synthetic(batch):
    r3_photos.pack("ph", 10)
    by, truth = run_cases(batch, CASES)
    ph = batch / "tables" / "ph" / "photos"
    pages = {pid: cv2.imread(str(batch / "pages" / f"{pid}.png")) for pid in PAGES}
    for name, (tags, ok) in WANT.items():
        rows = by[name]
        assert len(rows) == len(truth[name]), name
        for r in rows:
            assert r["page"] == CASES[name]["pid"]
            assert r["how"] == ("features" if name in ("mild_blur", "heavy_blur") else "qr"), (name, r["how"])
            if ok:
                assert r["status"] == "accepted", (name, r["reason"], r["measures"])
                assert iou(r["quad"], truth[name][r["table"]]) >= 0.9, name
                assert r["conditions"] == tags, (name, r["conditions"], r["measures"])
                crop = cv2.imread(str(ph / r["crop"]))
                box, rot = boxes_of(batch, r["page"])[r["table"]]
                dig = r3_photos.digital_crop(pages[r["page"]], box, rot)
                assert upright_turn(crop, dig) == 0, name
                assert r["crop"].startswith(f"crops/{r['table']}_ph") and r["crop"].endswith(".jpg")
            else:
                assert r["status"] == "rejected" and not (r["crop"] or "").startswith("crops/"), \
                    (name, r.get("view"), r["reason"])
    crops = [r["crop"] for rows in by.values() for r in rows if r["crop"]]
    assert len(crops) == len(set(crops)) and all((ph / c).exists() for c in crops)
    assert "blurred" in by["heavy_blur"][0]["reason"]
    assert by["cut"][0]["reason"].startswith("no clean visible part"), by["cut"][0]["reason"]
    assert "too small" in by["too_far"][0]["reason"], by["too_far"][0]["reason"]
    assert (ph / "sheet_1.png").exists()


def test_intake_fallback_exif_rerun_overrides(batch):
    r3_photos.pack("ph", 10)
    cases = {"noqr": dict(pid="P2", seed=21, scale=0.8, angle=6, persp=0.08, no_qr=True),
             "plain": dict(pid="P1", seed=22, scale=0.85, angle=2, persp=0.02)}
    by, truth = run_cases(batch, cases)
    assert [r["how"] for r in by["noqr"]] == ["features", "features"] and by["noqr"][0]["page"] == "P2"
    assert all(iou(r["quad"], truth["noqr"][r["table"]]) >= 0.9 for r in by["noqr"])
    ph = batch / "tables" / "ph" / "photos"
    other = page_image(99)
    sh, _ = r3_photos.sheet(other, "ZZ")
    sh[r3_photos.SHEET_H - r3_photos.MARGIN - r3_photos.QR_PX - 10:, :] = 255
    img, _ = photograph(sh, seed=23)
    cv2.imwrite(str(ph / "in" / "stranger.jpg"), img)
    sh, T = sheet_of(batch, "P1")
    img, H = photograph(sh, seed=24, angle=2, persp=0.03)
    stored = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    pil = Image.fromarray(cv2.cvtColor(stored, cv2.COLOR_BGR2RGB))
    exif = pil.getexif()
    exif[0x0112] = 6
    pil.save(ph / "in" / "exif.jpg", exif=exif, quality=92)
    (ph / "in" / "broken.heic").write_bytes(b"not an image")
    rows = r3_photos.intake("ph")
    new = {r["photo"]: r for r in rows}
    assert new["stranger.jpg"]["status"] == "rejected"
    assert new["stranger.jpg"]["reason"].startswith("page not matched with confidence")
    assert new["exif.jpg"]["status"] == "accepted", new["exif.jpg"]
    assert iou(new["exif.jpg"]["quad"], true_quad(H, T, boxes_of(batch, "P1")["P1_t0"][0])) >= 0.9
    assert new["exif.jpg"]["crop"] == "crops/P1_t0_ph2.jpg"
    assert new["broken.heic"]["reason"] == r3_photos.UNREADABLE
    assert len(rows) == 2 + 1 + 1 + 1 + 1
    again = r3_photos.intake("ph")
    assert [r for r in again if r["photo"] != "broken.heic"] == [r for r in rows if r["photo"] != "broken.heic"]
    (ph / "overrides.yaml").write_text("P1_t0_ph1.jpg: reject\n"
                                       "P2_t1_ph1.jpg: {status: accept, conditions: [shadow]}\n")
    rows = {r.get("crop"): r for r in r3_photos.intake("ph")}
    r = rows["rejected/P1_t0_ph1.jpg"]
    assert r["status"] == "rejected" and r["machine_status"] == "accepted"
    assert (ph / "rejected" / "P1_t0_ph1.jpg").exists() and not (ph / "crops" / "P1_t0_ph1.jpg").exists()
    assert rows["crops/P2_t1_ph1.jpg"]["conditions"] == ["shadow"]
    (ph / "overrides.yaml").write_text("")
    rows = {r.get("crop"): r for r in r3_photos.intake("ph")}
    assert rows["crops/P1_t0_ph1.jpg"]["status"] == "accepted" and "machine_status" not in rows["crops/P1_t0_ph1.jpg"]


def test_orb_also_finds_the_page(batch):
    r3_photos.pack("ph", 10)
    by, truth = run_cases(batch, {k: CASES[k] for k in ("easy", "medium")}, features="orb")
    for name in ("easy", "medium"):
        for r in by[name]:
            assert r["status"] == "accepted" and iou(r["quad"], truth[name][r["table"]]) >= 0.9


def export(batch, monkeypatch, out, *extra):
    monkeypatch.setattr(sys, "argv", ["r3_export", "--batches", "ph", "--out", str(out),
                                      "--people", str(batch / "people.yaml"), *extra])
    r3_export.main()
    return [json.loads(x) for x in open(out / "r3_tables.jsonl")]


def folder(d):
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def check(out, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["r3_check", str(out)])
    with pytest.raises(SystemExit) as e:
        r3_check.main()
    return e.value.code


def test_export_photos(batch, monkeypatch, tmp_path):
    reg = batch / "tables" / "r3" / "splits.json"
    reg.parent.mkdir(parents=True)
    reg.write_text(json.dumps({"seed": 20261206, "groups": {f"gastat:{s}": {"split": "train"}
                                                            for s in ("P0", "P1")}}))
    base = export(batch, monkeypatch, tmp_path / "e0")
    ph = batch / "tables" / "ph" / "photos"
    (ph / "crops").mkdir(parents=True)
    crop = np.full((300, 500, 3), 200, np.uint8)
    rows = []
    for i, (tid, photo, status) in enumerate([("P1_t0", "b.jpg", "accepted"), ("P1_t0", "a.jpg", "accepted"),
                                              ("P2_t0", "c.jpg", "rejected"), ("P2_t1", "c.jpg", "accepted"),
                                              ("P3_t0", "d.jpg", "accepted")]):
        name = f"{tid}_ph{1 if tid != 'P1_t0' else 2 - i}.jpg"
        crop[10:20, 10 * i:10 * i + 40] = 0
        cv2.imwrite(str(ph / "crops" / name), crop)
        rows.append({"photo": photo, "table": tid, "page": tid[:2], "crop": f"crops/{name}", "status": status,
                     "conditions": ["shadow"] if i == 1 else [], "rotation": 0})
    (ph / "photos.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    none = export(batch, monkeypatch, tmp_path / "e1", "--photos", "none")
    assert none == base and folder(tmp_path / "e0") == folder(tmp_path / "e1")
    rep = export(batch, monkeypatch, tmp_path / "e2", "--photos", "replace")
    assert [r["id"] for r in rep] == [r["id"] for r in base]
    by = {r["id"]: r for r in rep}
    p1 = by["R3_P1_t0"]
    assert p1["image"] == "images/R3_P1_t0.jpg" and p1["capture"] == "phone_photo" and p1["conditions"] == ["shadow"]
    assert (tmp_path / "e2" / p1["image"]).read_bytes() == (ph / "crops" / "P1_t0_ph1.jpg").read_bytes()
    assert p1["source"].endswith("; phone photo of the printed page") and "digital_image" not in p1
    assert list(p1)[list(p1).index("capture") + 1] == "conditions"
    assert by["R3_P2_t0"]["capture"] == "digital" and "conditions" not in by["R3_P2_t0"]
    assert by["R3_P2_t1"]["conditions"] == []
    assert cv2.imread(str(tmp_path / "e2" / by["R3_P3_t0"]["image"])).shape[:2] == (500, 300)
    b1 = {r["id"]: r for r in base}["R3_P1_t0"]
    photo_only = ("image", "capture", "conditions", "source", "view", "turned_upright_deg")
    assert {k: v for k, v in p1.items() if k not in photo_only} == \
        {k: v for k, v in b1.items() if k not in ("image", "capture", "source")}
    assert not (tmp_path / "e2" / "images" / "R3_P1_t0.png").exists()
    assert check(tmp_path / "e2", monkeypatch) == 0
    add = export(batch, monkeypatch, tmp_path / "e3", "--photos", "add")
    ids = [r["id"] for r in add]
    assert ids == ["R3_P1_t0", "R3_P1_t0_ph1", "R3_P1_t0_ph2", "R3_P2_t0", "R3_P2_t1", "R3_P2_t1_ph1", "R3_P3_t0",
                   "R3_P3_t0_ph1"]
    assert {r["id"]: r["capture"] for r in add}["R3_P1_t0"] == "digital"
    assert check(tmp_path / "e3", monkeypatch) == 0
    assert "Capture: phone photo | 4 |" in (tmp_path / "e3" / "check_report.md").read_text()
    bad = {**p1}
    del bad["conditions"]
    assert "conditions is missing on a phone_photo row" in r3_check.check_row(bad, tmp_path / "e2")[0]
    assert "conditions is not a list of strings" in r3_check.check_row({**p1, "conditions": "blur"},
                                                                         tmp_path / "e2")[0]
    assert r3_check.check_row(p1, tmp_path / "e2")[0] == []


def ruled_grid():
    """The label of P1_t0 as the printed 12 x 5 ruled table, every cell with its box in crop pixels."""
    x0, y0, x1, y1 = PAGES["P1"][0]
    return {"dir": "ltr", "by": "A", "n_rows": 12, "n_cols": 5, "cells": [
        {"r": i, "c": j, "rs": 1, "cs": 1, "th": i == 0, "text": f"v{i}{j}",
         "box": [j * (x1 - x0) / 5, i * (y1 - y0) / 12, (j + 1) * (x1 - x0) / 5, (i + 1) * (y1 - y0) / 12]}
        for i in range(12) for j in range(5)]}


def visible_rows_cols(H, T, w=PHOTO_W, h=PHOTO_H):
    """The larger of the two blocks of the ruled P1 table that lie wholly inside the photo: the whole rows (all
    columns), or the whole columns (all rows)."""
    x0, y0, x1, y1 = PAGES["P1"][0]
    inside = {}
    for i in range(12):
        for j in range(5):
            q = true_quad(H, T, (x0 + j * (x1 - x0) / 5, y0 + i * (y1 - y0) / 12,
                                 x0 + (j + 1) * (x1 - x0) / 5, y0 + (i + 1) * (y1 - y0) / 12))
            inside[i, j] = bool((q[:, 0] >= 0).all() and (q[:, 0] < w).all() and (q[:, 1] >= 0).all()
                                and (q[:, 1] < h).all())
    rows = [i for i in range(12) if all(inside[i, j] for j in range(5))]
    cols = [j for j in range(5) if all(inside[i, j] for i in range(12))]
    if len(rows) * 5 >= len(cols) * 12:
        return rows, list(range(5))
    return list(range(12)), cols


def test_partial_view_intake_and_export(batch, monkeypatch, tmp_path):
    db = DB(batch / "tables" / "ph" / "tables.db")
    db.set_table("P1_t0", final=ruled_grid())
    db.c.close()
    r3_photos.pack("ph", 10)
    ind = batch / "tables" / "ph" / "photos" / "in"
    sh, T = sheet_of(batch, "P1")
    truth = {}
    for name, shift in (("whole", (0.0, 0.0)), ("top_cut", (0.0, -0.35)), ("side_cut", (0.3, 0.0))):
        img, H = photograph(sh, seed=11, scale=0.85, angle=1, persp=0.02, shift=shift)
        cv2.imwrite(str(ind / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        truth[name] = visible_rows_cols(H, T)
    rows = {r["photo"].split(".")[0]: r for r in r3_photos.intake("ph")}
    sig = r3_format.grid_sig(ruled_grid())
    assert rows["whole"]["view"]["kind"] == "full" and rows["whole"]["view"]["grid_sig"] == sig
    for name in ("top_cut", "side_cut"):
        r = rows[name]
        assert r["status"] == "accepted" and r["view"]["kind"] == "partial", (name, r["reason"])
        assert r["view"]["grid_sig"] == sig and r["view"]["masked"]
        want_rows, want_cols = truth[name]
        got_rows = list(range(r["view"]["rows"][0], r["view"]["rows"][1] + 1))
        got_cols = list(range(r["view"]["cols"][0], r["view"]["cols"][1] + 1))
        assert set(got_rows) <= set(want_rows) and set(got_cols) <= set(want_cols), name
        assert len(got_rows) >= len(want_rows) - 1 and len(got_cols) >= len(want_cols) - 1, name
    reg = batch / "tables" / "r3" / "splits.json"
    reg.parent.mkdir(parents=True)
    reg.write_text(json.dumps({"seed": 20261206, "groups": {f"gastat:{s}": {"split": "train"}
                                                            for s in ("P0", "P1")}}))
    add = {r["id"]: r for r in export(batch, monkeypatch, tmp_path / "e", "--photos", "add")}
    top = next(r for k, r in add.items() if k.startswith("R3_P1_t0_ph") and r["view"]["kind"] == "partial"
               and r["view"]["cols"] == [0, 4])
    r0, r1 = top["view"]["rows"]
    assert top["view"]["of"] == [12, 5] and r0 > 0
    assert top["text"].count("<tr>") == r1 - r0 + 1 and f">v{r0}0<" in top["text"] and ">v00<" not in top["text"]
    assert top["header_rows"] == 0 and "<th" not in top["text"]
    full = next(r for k, r in add.items() if k.startswith("R3_P1_t0_ph") and r["view"]["kind"] == "full")
    assert full["text"] == add["R3_P1_t0"]["text"] and full["header_rows"] == 1
    assert check(tmp_path / "e", monkeypatch) == 0
    changed = ruled_grid()
    changed["cells"] = [c for c in changed["cells"] if c["r"] != 11 or c["c"] > 1] + [
        {"r": 11, "c": 0, "rs": 1, "cs": 2, "th": False, "text": "merged"}]
    db = DB(batch / "tables" / "ph" / "tables.db")
    db.set_table("P1_t0", final=changed)
    db.c.close()
    again = export(batch, monkeypatch, tmp_path / "e2", "--photos", "add")
    assert [r["view"]["kind"] for r in again if r["id"].startswith("R3_P1_t0_ph")] == ["full"]
    assert "the label's grid changed since intake" in (tmp_path / "e2" / "export_report.md").read_text()


def test_format_view_and_grid_sig():
    g = {"dir": "rtl", "row_header": True, "caption": "c", "totals_row": True, "cells": [
        {"r": 0, "c": 0, "rs": 1, "cs": 2, "th": True, "text": "a"},
        {"r": 1, "c": 0, "rs": 2, "cs": 1, "th": False, "text": "b"},
        {"r": 1, "c": 1, "rs": 1, "cs": 1, "th": False, "text": "c"},
        {"r": 2, "c": 1, "rs": 1, "cs": 1, "th": False, "text": "d"}]}
    assert r3_format.grid_sig(g) == r3_format.grid_sig({"cells": list(reversed(g["cells"]))})
    assert r3_format.grid_sig(g) != r3_format.grid_sig({"cells": g["cells"][:3]})
    v = r3_format.view(g, 1, 2, 0, 1)
    assert v["n_rows"] == 2 and v["n_cols"] == 2 and v["row_header"] is True
    assert "caption" not in v and "totals_row" not in v
    assert [(c["r"], c["c"], c["text"]) for c in v["cells"]] == [(0, 0, "b"), (0, 1, "c"), (1, 1, "d")]
    assert r3_format.view(g, 1, 2, 1, 1)["row_header"] is False
    assert r3_format.view(g, 0, 2, 1, 1) is None
    assert r3_format.view(g, 2, 2, 0, 1) is None
