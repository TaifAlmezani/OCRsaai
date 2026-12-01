"""Table pipeline pieces that decide what a label says: the grid converter, turning PDF-grid boxes with a
sideways crop, the PDF-then-Gemini rule, line splitting for tall cells, the judge's answer, and the settings
loader."""
import numpy as np

from ocrsaai.tables import grid
from ocrsaai.tables.cells import text_lines
from ocrsaai.tables.decide import pdf_rule
from ocrsaai.tables.judge import label_lines, parse
from ocrsaai.tables.structure import rotate_box, to_crop_boxes


def test_html_round_trip_rtl_spans():
    h = ('<table dir="rtl"><thead><tr><th rowspan="2">البند</th><th colspan="2">القيمة</th></tr>'
         '<tr><th>٢٠٢٣</th><th>٢٠٢٤</th></tr></thead><tbody><tr><td>إجمالي</td><td>(١,٢٥٠)</td><td></td></tr></tbody></table>')
    g = grid.from_html(h)
    assert g["n_rows"] == 3 and g["n_cols"] == 3 and not g["problems"]
    assert grid.to_html(g) == h


def test_rotate_box_180_and_90():
    w0, h0 = 100.0, 50.0
    assert rotate_box([0, 0, 10, 5], 180, w0, h0) == [90, 45, 100, 50]
    # cv2.ROTATE_90_COUNTERCLOCKWISE: (x, y) -> (y, w0 - x); the image becomes 50 wide, 100 high
    assert rotate_box([0, 0, 10, 5], 90, w0, h0) == [0, 90, 5, 100]
    assert rotate_box([0, 0, 10, 5], 270, w0, h0) == [45, 0, 50, 10]


def test_pdf_grid_turned_180_swaps_row_order():
    # two rows: the top row (r=0) is a merged header over two columns
    g = {"dir": None, "n_rows": 2, "n_cols": 2, "problems": [], "cells": [
        {"r": 0, "c": 0, "rs": 1, "cs": 2, "th": False, "text": "", "box": [0, 0, 100, 50], "digits": []},
        {"r": 1, "c": 0, "rs": 1, "cs": 1, "th": False, "text": "", "box": [0, 50, 50, 100], "digits": ["1"]},
        {"r": 1, "c": 1, "rs": 1, "cs": 1, "th": False, "text": "", "box": [50, 50, 100, 100], "digits": ["2"]}]}
    up = to_crop_boxes(g, [0, 0, 100, 100], 1.0, rotation=180, rtl=False)
    merged = [c for c in up["cells"] if c["cs"] == 2][0]
    assert merged["r"] == 1  # the merged row is now at the bottom
    left = [c for c in up["cells"] if c["r"] == 0 and c["c"] == 0][0]
    assert left["digits"] == ["2"]  # what was bottom right is now top left


def test_pdf_rule_prefers_reading_that_matches_pdf():
    opts = {"gemini": "١٥٠٫٠٠٠", "nuqta": "١٥٠٠٠٠", "ain": "150000"}
    assert pdf_rule({}, opts, "150000")[0] == "١٥٠٫٠٠٠"  # Gemini matches too, and Gemini comes first
    opts = {"gemini": "١٦٠٠٠", "nuqta": "١٦٠٠٠٠", "ain": "16000"}
    assert pdf_rule({}, opts, "160000") == ("١٦٠٠٠٠", "rule: nuqta matches the PDF digits")
    assert pdf_rule({}, opts, None)[0] == "١٦٠٠٠"
    # digits backwards never win, and an empty reading never matches empty PDF digits
    opts = {"gemini": "١٤٣٧/١٨/١٧", "nuqta": "١٤٣٧/٨١/١٧", "ain": ""}
    assert pdf_rule({}, opts, "14378117")[0] == "١٤٣٧/٨١/١٧"  # the PDF really says so
    assert pdf_rule({}, opts, "71181734")[0] == "١٤٣٧/١٨/١٧"  # only the reversed order of nuqta: not taken
    assert pdf_rule({}, {"gemini": "٥", "nuqta": ""}, "")[0] == "٥"


def test_text_lines_splits_two_lines():
    img = np.full((60, 200, 3), 255, np.uint8)
    img[8:20, 20:180:3] = 0          # two lines of "letters" (thin strokes), and a ruling line at the bottom
    img[34:48, 20:150:3] = 0
    img[58, :] = 0
    assert len(text_lines(img)) == 2
    one = np.full((30, 200, 3), 255, np.uint8)
    one[8:22, 20:180:3] = 0
    assert len(text_lines(one)) == 1


def test_judge_parse_and_label_lines():
    g = {"cells": [{"r": 1, "c": 0, "text": "ب"}, {"r": 0, "c": 0, "text": "أ"}]}
    assert label_lines(g) == "1,1: أ\n2,1: ب"
    assert parse('```json\n{"structure_ok": true, "wrong": []}\n```') == {"structure_ok": True, "wrong": []}
    assert parse("no json") is None


def test_load_cfg_override(tmp_path, monkeypatch):
    from ocrsaai.tables import common
    monkeypatch.setattr(common, "DATA", tmp_path)
    (tmp_path / "tables" / "bx").mkdir(parents=True)
    (tmp_path / "tables" / "bx" / "config.yaml").write_text("gemini:\n  effort: medium\n")
    cfg = common.load_cfg("bx", ["decide.disagreement=review"])
    assert cfg["gemini"]["effort"] == "medium" and cfg["gemini"]["model"]
    assert cfg["decide"]["disagreement"] == "review"
    assert (tmp_path / "tables" / "bx" / "config.used.yaml").exists()
