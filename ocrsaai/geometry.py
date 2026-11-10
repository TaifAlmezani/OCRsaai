"""Line quads, crops and the two-detector coverage check.

Quads are 4 points clockwise from the top-left corner and bboxes are [x, y, w, h], as in the
Nemotron data. order_quad falls back to the bbox corners when the points are degenerate.
crop_quad straightens a quad and keeps `pad` pixels of the page around it. uncovered returns
the second detector's boxes that are less than min_cov covered by anchor lines, i.e. text the
anchor detector missed.
"""
from __future__ import annotations

import cv2
import numpy as np


def order_quad(q) -> list[list[int]]:
    p = np.asarray(q, dtype=np.float32).reshape(4, 2)
    s = p.sum(1)
    d = np.diff(p, axis=1).ravel()
    tl, br = p[np.argmin(s)], p[np.argmax(s)]
    tr, bl = p[np.argmin(d)], p[np.argmax(d)]
    out = np.stack([tl, tr, br, bl])
    if len({tuple(x) for x in out.tolist()}) < 4:
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        out = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    return np.rint(out).astype(int).tolist()


def quad_bbox(q) -> list[int]:
    p = np.asarray(q).reshape(4, 2)
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    return [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]


def union_bbox(boxes: list[list[int]]) -> list[int]:
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return [x0, y0, x1 - x0, y1 - y0]


def bbox_quad(b: list[int]) -> list[list[int]]:
    x, y, w, h = b
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def crop_quad(img: np.ndarray, q, pad: int = 4, min_height: int = 0) -> np.ndarray:
    p = np.asarray(q, dtype=np.float32).reshape(4, 2)
    w = int(round(max(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[3]))))
    h = int(round(max(np.linalg.norm(p[3] - p[0]), np.linalg.norm(p[2] - p[1]))))
    w, h = max(w, 1), max(h, 1)
    dst = np.array([[pad, pad], [w + pad, pad], [w + pad, h + pad], [pad, h + pad]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(p, dst)
    out = cv2.warpPerspective(img, m, (w + 2 * pad, h + 2 * pad),
                              flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if min_height and out.shape[0] < min_height:
        s = min_height / out.shape[0]
        out = cv2.resize(out, (max(1, int(round(out.shape[1] * s))), min_height),
                         interpolation=cv2.INTER_CUBIC)
    return out


def uncovered(anchor_quads, check_quads, shape, min_cov: float = 0.5, scale: float = 0.25) -> list[int]:
    h, w = shape[:2]
    hs, ws = max(1, int(h * scale)), max(1, int(w * scale))
    mask = np.zeros((hs, ws), np.uint8)
    for q in anchor_quads:
        cv2.fillPoly(mask, [np.rint(np.asarray(q) * scale).astype(np.int32)], 1)
    bad = []
    for i, q in enumerate(check_quads):
        m2 = np.zeros_like(mask)
        cv2.fillPoly(m2, [np.rint(np.asarray(q) * scale).astype(np.int32)], 1)
        area = int(m2.sum())
        if area == 0:
            continue
        if (m2 & mask).sum() / area < min_cov:
            bad.append(i)
    return bad
