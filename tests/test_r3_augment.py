"""R3 augmentation on the made-up batch of test_r3_photos: off by default, same files on a rerun, the label of
the source row through the export, boxes moved by the stored matrix, nothing cut off, the legibility floor, train
only in the source's group (the eval group of the scan S1 not augmented), the sources not written, and the checker
counting augmented rows apart from the minimums."""
import hashlib
import json
import math
import sys

import cv2
import numpy as np
import pytest

from ocrsaai.tables import r3_augment, r3_check, r3_export, r3_format, r3_photos
from ocrsaai.tables.db import DB
from test_r3_photos import export, folder, make_batch, ruled_grid


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def batch(tmp_path, monkeypatch):
    d = make_batch(tmp_path / "data", monkeypatch)
    reg = d / "tables" / "r3" / "splits.json"
    reg.parent.mkdir(parents=True)
    reg.write_text(json.dumps({"seed": 20261206, "groups": {"gastat:P0": {"split": "train"},
                                                            "gastat:P1": {"split": "train"}}}))
    db = DB(d / "tables" / "ph" / "tables.db")
    db.set_table("P1_t0", final=ruled_grid())
    db.c.close()
    ph = d / "tables" / "ph" / "photos"
    (ph / "crops").mkdir(parents=True)
    rows = []
    for tid, name, view in (("P1_t0", "P1_t0_ph1.jpg", None),
                            ("P1_t0", "P1_t0_ph2.jpg", {"kind": "partial", "rows": [4, 11], "cols": [0, 4],
                                                        "n_rows": 12, "n_cols": 5, "masked": True,
                                                        "grid_sig": r3_format.grid_sig(ruled_grid())}),
                            ("P2_t0", "P2_t0_ph1.jpg", None)):
        page = cv2.imread(str(d / "pages" / f"{tid[:2]}.png"))
        crop = page[520:1500, 150:1500] if view is None else page[520 + 4 * 980 // 12:1500, 150:1500]
        cv2.imwrite(str(ph / "crops" / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append({"photo": f"{name[:-4]}.jpg", "table": tid, "page": tid[:2], "crop": f"crops/{name}",
                     "status": "accepted", "conditions": ["skew"], "rotation": 0, "turned_upright_deg": 0,
                     "view": view or {"kind": "full"}, "measures": {"blur_px": 1.0}})
    (ph / "photos.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "tables" / "r3" / "augment.yaml").write_text("enabled: true\n")
    return d


def run(out, *extra):
    return r3_augment.main(["--batches", "ph", "--out", str(out), *extra])


def test_off_by_default(batch, tmp_path):
    (batch / "tables" / "r3" / "augment.yaml").unlink()
    assert run(tmp_path / "aug") is None and not (tmp_path / "aug").exists()


def test_rerun_same_files_sources_untouched(batch, tmp_path):
    srcs = [batch / "tables" / "ph" / "tables.db", *sorted((batch / "tables" / "ph" / "photos").rglob("*.*"))]
    before = {p: sha(p) for p in srcs}
    res = run(tmp_path / "a1")
    run(tmp_path / "a2")
    assert folder(tmp_path / "a1") == folder(tmp_path / "a2")
    assert {p: sha(p) for p in srcs} == before
    assert sorted((batch / "tables" / "ph" / "photos").rglob("*.*")) == srcs[1:]
    rows = [json.loads(x) for x in open(tmp_path / "a1" / "augmented.jsonl")]
    assert res["rows"] == len(rows) and res["sheets"] >= 1
    assert r3_export.split_of("gastat:S0", record=False) != "train"
    assert sorted(r["id"] for r in rows) == ["R3_P1_t0_aug1", "R3_P1_t0_ph1_aug1", "R3_P1_t0_ph1_aug2",
                                            "R3_P1_t0_ph2_aug1", "R3_P1_t0_ph2_aug2", "R3_P2_t0_aug1",
                                            "R3_P2_t0_ph1_aug1", "R3_P2_t0_ph1_aug2", "R3_P2_t1_aug1",
                                            "R3_P3_t0_aug1"]
    by = {r["id"]: r for r in rows}
    assert all(r["split"] == "train" and r["augmented"] is True for r in rows)
    assert by["R3_P1_t0_aug1"]["group"] == by["R3_P1_t0_ph1_aug1"]["group"] == "gastat:P0"
    assert by["R3_P2_t0_ph1_aug2"]["group"] == by["R3_P2_t1_aug1"]["group"] == "gastat:P1"
    assert by["R3_P1_t0_aug1"]["capture"] == "digital" and by["R3_P1_t0_aug1"]["simulated_photo"] is True
    assert by["R3_P1_t0_ph2_aug1"]["capture"] == "phone_photo" and by["R3_P1_t0_ph2_aug1"]["view"]["rows"] == [4, 11]
    assert run(tmp_path / "a3", "--seed", "7") and folder(tmp_path / "a3") != folder(tmp_path / "a1")


def test_geometry_keeps_everything_and_moves_boxes(batch, tmp_path):
    run(tmp_path / "aug")
    for r in (json.loads(x) for x in open(tmp_path / "aug" / "augmented.jsonl")):
        M = np.array(r["augment"]["matrix"])
        img = cv2.imread(str(tmp_path / "aug" / r["image"]))
        src = (cv2.imread(str(batch / "tables" / "ph" / "photos" / r["photo_crop"])) if r["source_kind"] == "photo"
               else None)
        h, w = src.shape[:2] if src is not None else (980, 1350) if r["source_table"] == "P1_t0" else (0, 0)
        if not h:
            continue
        x0, y0, x1, y1 = r3_augment.map_boxes(M, [[0, 0, w, h]])[0]
        assert x0 >= 0 and y0 >= 0 and x1 <= img.shape[1] and y1 <= img.shape[0], r["id"]
        assert np.linalg.det(M[:2, :2]) > 0 and M[0, 0] > 0 and M[1, 1] > 0
        assert r["augment"]["text_px"] >= r3_augment.AUG_MIN_TEXT_PX >= r3_photos.MIN_TEXT_PX
        assert r["augment"]["blur_px"] <= r3_augment.AUG_MAX_BLUR_SHARE * r["augment"]["text_px"]
        assert r["augment"]["fidelity"] >= r3_augment.MIN_FIDELITY
        geo = next(t for t in r["augment"]["transforms"] if t["name"] == "geometry")
        assert abs(geo["rotate_deg"]) <= 4
    a = math.radians(3)
    M = np.array([[2 * math.cos(a), -2 * math.sin(a), 10], [2 * math.sin(a), 2 * math.cos(a), 5], [0, 0, 1]])
    pts = np.array([[[10, 20], [40, 20], [40, 30], [10, 30]]], np.float64)
    q = cv2.perspectiveTransform(pts, M)[0]
    assert r3_augment.map_boxes(M, [[10, 20, 40, 30]]) == [[round(q[:, 0].min(), 2), round(q[:, 1].min(), 2),
                                                            round(q[:, 0].max(), 2), round(q[:, 1].max(), 2)]]


def test_legibility_floor():
    rng = np.random.default_rng(0)
    src = np.full((200, 400, 3), 245, np.uint8)
    for i in range(6):
        cv2.putText(src, f"{rng.integers(1000, 99999):,}", (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 0), 2)
    img, info = r3_augment.make_copy(src, "digital", "x", 1, 1, 1.0, r3_augment.TRANSFORMS, 0.0, 3.0)
    assert img is None and info["given_up"] == {"text too small": r3_augment.TRIES}
    img, info = r3_augment.make_copy(src, "photo", "x", 1, 1, 1.0, r3_augment.TRANSFORMS, 8.0, 20.0)
    assert img is None and info["given_up"] == {"too blurred": r3_augment.TRIES}
    img, info = r3_augment.make_copy(src, "photo", "x", 1, 1, 1.0, ["geometry"], 0.0, 20.0)
    assert img is not None and [t["name"] for t in info["transforms"]] == ["geometry"]
    corners = {tuple(img[y, x]) for y in (0, -1) for x in (0, -1)}
    assert corners == {(245, 245, 245)}


def test_export_gives_source_label_and_check_counts_apart(batch, monkeypatch, tmp_path):
    run(tmp_path / "aug")
    rows = export(batch, monkeypatch, tmp_path / "e", "--photos", "add", "--augmented", str(tmp_path / "aug"))
    by = {r["id"]: r for r in rows}
    aug = [r for r in rows if r.get("augmented")]
    assert len(aug) == 10
    for r in aug:
        src = by[r["augmented_from"]]
        assert r["text"] == src["text"] and r["group"] == src["group"] and r["split"] == "train"
        assert r.get("view") == src.get("view")
        assert (tmp_path / "e" / r["image"]).read_bytes() == (tmp_path / "aug" / r["image"]).read_bytes()
        assert r["capture"] == ("phone_photo" if src["capture"] == "phone_photo" else src["capture"])
        assert ("simulated_photo" in r) == (src["capture"] != "phone_photo")
    assert by["R3_P1_t0_ph2_aug1"]["text"] != by["R3_P1_t0"]["text"]
    assert not any(r["id"].startswith("R3_S1") and r.get("augmented") for r in rows)
    monkeypatch.setattr(sys, "argv", ["r3_check", str(tmp_path / "e")])
    with pytest.raises(SystemExit) as e:
        r3_check.main()
    assert e.value.code == 0
    rep = (tmp_path / "e" / "check_report.md").read_text()
    assert "Augmented rows: 10 (copies of 7 source rows" in rep
    assert "R3_P1_t0 and R3_P1_t0_ph1" not in rep and "R3_P1_t0_ph1 and R3_P1_t0_ph1_aug1" not in rep
    assert "R3_P2_t0 and R3_P3_t0 have the same text, both train" in rep
    plain = export(batch, monkeypatch, tmp_path / "e0", "--photos", "add")
    assert [r for r in rows if not r.get("augmented")] == plain

