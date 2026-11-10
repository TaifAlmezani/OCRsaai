"""Geometry helpers and reading order. The reading-order test uses two blocks side by side on
the top row (left and right) and one wide block below them."""
import numpy as np

from ocrsaai.geometry import crop_quad, order_quad, quad_bbox, uncovered
from ocrsaai.order import reading_order


def test_order_quad_clockwise_from_top_left():
    assert order_quad([[10, 20], [10, 5], [50, 5], [50, 20]]) == [[10, 5], [50, 5], [50, 20], [10, 20]]


def test_quad_bbox():
    assert quad_bbox([[10, 5], [50, 5], [50, 20], [10, 20]]) == [10, 5, 40, 15]


def test_crop_size_and_min_height():
    img = np.zeros((100, 200, 3), np.uint8)
    c = crop_quad(img, [[10, 10], [110, 10], [110, 30], [10, 30]], pad=4)
    assert c.shape[:2] == (28, 108)
    c = crop_quad(img, [[10, 10], [110, 10], [110, 30], [10, 30]], pad=4, min_height=64)
    assert c.shape[0] == 64


def test_uncovered():
    a = [[[0, 0], [100, 0], [100, 20], [0, 20]]]
    b = [[[10, 2], [90, 2], [90, 18], [10, 18]], [[0, 50], [100, 50], [100, 70], [0, 70]]]
    assert uncovered(a, b, (100, 200)) == [1]


def test_reading_order_rtl_two_columns_same_row_and_paragraphs():
    blocks = [{"bbox": [0, 0, 90, 50], "label": "text"},
              {"bbox": [110, 0, 90, 50], "label": "text"},
              {"bbox": [0, 60, 200, 40], "label": "text"}]
    lines = [[5, 5, 80, 15], [115, 5, 80, 15], [5, 65, 190, 15], [115, 25, 80, 15], [5, 85, 190, 10]]
    paras, order = reading_order(lines, blocks, rtl=True)
    assert order == [1, 3, 0, 2, 4]
    assert [p["line_ids"] for p in paras] == [[1, 3], [0], [2, 4]]
    _, order_ltr = reading_order(lines, blocks, rtl=False)
    assert order_ltr == [0, 1, 3, 2, 4]


def test_orphan_line_gets_own_paragraph():
    paras, order = reading_order([[0, 0, 10, 10]], [], rtl=True)
    assert order == [0] and paras[0]["label"] == "orphan"
