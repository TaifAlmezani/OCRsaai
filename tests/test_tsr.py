"""Table model cell boxes (tsr.py): PaddleX returns SLANeXt boxes with both axes scaled by the crop's long side;
with tsr.crop_boxes they come back in crop pixels, without it they stay as stored in batch 1 and 2. The step runs
with stand-ins for the PaddleOCR models that answer the way PaddleX 3.7.2 decodes SLANeXt."""
import sys
import types

import numpy as np
import pytest
import yaml

from ocrsaai.tables import common, tsr
from ocrsaai.tables.db import DB

TRUE_CELLS = [(0, 0, 376, 100), (376, 0, 750, 100), (0, 100, 376, 200), (376, 100, 750, 200)]
HTML = ["<html>", "<body>", "<table>", "<tr>", "<td></td>", "<td></td>", "</tr>", "<tr>", "<td></td>", "<td></td>",
        "</tr>", "</table>", "</body>", "</html>"]


def paddlex_box(box, w, h):
    """A box as PaddleX 3.7.2 gives it for SLANeXt: the model's share of width and height times the long side,
    as int, corners clockwise from the top left."""
    L = max(w, h)
    x0, y0, x1, y1 = (int(v / s * L) for v, s in zip(box, (w, h, w, h)))
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def test_cell_box_wide_crop():
    stored = [15.0, 4.0, 603.0, 4.0, 603.0, 141.0, 15.0, 139.0]
    assert tsr.cell_box(stored, 753, 205, False) == [15.0, 4.0, 603.0, 141.0]
    assert tsr.cell_box(stored, 753, 205, True) == [15.0, 1.1, 603.0, 38.4]


def test_cell_box_tall_and_square_crops():
    b = paddlex_box((100, 2000, 300, 2400), 984, 2560)
    x0, y0, x1, y1 = tsr.cell_box(b, 984, 2560, True)
    assert abs(x0 - 100) <= 1 and abs(x1 - 300) <= 1 and (y0, y1) == (2000, 2400)
    assert tsr.cell_box([10, 20, 30, 20, 30, 40, 10, 40], 500, 500, True) == [10, 20, 30, 40]


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setattr(common, "HOST_DATA", tmp_path)
    import cv2
    crop = common.batch_dir("tb") / "crops" / "P_t0.png"
    crop.parent.mkdir(parents=True)
    cv2.imwrite(str(crop), np.full((205, 753, 3), 255, np.uint8))
    db = DB(common.batch_dir("tb") / "tables.db")
    db.add_page({"id": "P", "source": "gastat", "pdf": "x.pdf", "page": 1}, "ok", size=[1000, 1000])
    db.add_table("P_t0", "P", 0, [0, 0, 753, 205], str(crop), 1.0)

    class Model:
        def __init__(self, model_name, device):
            self.name = model_name

        def predict(self, img):
            h, w = img.shape[:2]
            if self.name.startswith("PP-LCNet_x1_0_doc_ori"):
                return [{"label_names": ["0"], "scores": [0.99]}]
            if self.name.startswith("PP-LCNet_x1_0_table_cls"):
                return [{"label_names": ["wired_table"], "scores": [0.99]}]
            return [{"structure": HTML, "bbox": [paddlex_box(b, w, h) for b in TRUE_CELLS], "structure_score": 0.9}]

    fake = types.ModuleType("paddleocr")
    fake.DocImgOrientationClassification = fake.TableClassification = fake.TableStructureRecognition = Model
    monkeypatch.setitem(sys.modules, "paddleocr", fake)
    return db


def run(db, monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["tsr", "tb", "--redo", *args])
    tsr.main()
    d = db.get("P_t0", "tsr")["data"]
    return d, [c["box"] for c in sorted(d["grid"]["cells"], key=lambda c: (c["r"], c["c"]))]


def test_setting_off_keeps_the_stored_boxes(batch, monkeypatch):
    d, boxes = run(batch, monkeypatch)
    assert "boxes" not in d
    assert boxes == [[float(v) for v in (b[0], b[1], b[4], b[5])] for b in (paddlex_box(t, 753, 205) for t in TRUE_CELLS)]
    assert max(b[3] for b in boxes) > 700


def test_setting_on_gives_crop_pixels(batch, monkeypatch):
    (common.batch_dir("tb") / "config.yaml").write_text(yaml.safe_dump({"tsr": {"crop_boxes": True}}))
    d, boxes = run(batch, monkeypatch)
    assert d["boxes"] == "crop"
    for got, want in zip(boxes, TRUE_CELLS):
        assert all(abs(g - w) <= 1 for g, w in zip(got, want)), (got, want)
    d, boxes = run(batch, monkeypatch, "--set", "tsr.crop_boxes=false")
    assert "boxes" not in d and max(b[3] for b in boxes) > 700
