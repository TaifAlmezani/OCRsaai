"""Paragraphs and reading order (right to left for Arabic pages).

Each line is assigned to the layout block that covers most of it. A line with no block
(less than 50% overlap) becomes its own paragraph, labeled "orphan". Blocks are grouped into
rows by vertical overlap; rows are read top to bottom, blocks inside a row right to left (RTL)
or left to right (LTR), and lines inside a block the same way.

reading_order returns (paras, order): paras in reading order, each with line_ids, label and
bbox, and order as the list of line ids in reading order.

Limitation: real columns that span several rows are read row by row. Reading order is not part
of the vote.
"""
from __future__ import annotations

from ocrsaai.geometry import union_bbox


def _inter(a, b) -> int:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    return max(0, x1 - x0) * max(0, y1 - y0)


def _v_overlap(a, b) -> float:
    lo, hi = max(a[1], b[1]), min(a[1] + a[3], b[1] + b[3])
    return max(0, hi - lo) / max(1, min(a[3], b[3]))


def _rows(items: list[tuple[int, list[int]]], rtl: bool) -> list[int]:
    items = sorted(items, key=lambda t: t[1][1])
    rows: list[list[tuple[int, list[int]]]] = []
    for it in items:
        for row in rows:
            if any(_v_overlap(it[1], o[1]) > 0.5 for o in row):
                row.append(it)
                break
        else:
            rows.append([it])
    rows.sort(key=lambda r: min(o[1][1] for o in r))
    out = []
    for row in rows:
        row.sort(key=lambda o: o[1][0] + o[1][2] / 2, reverse=rtl)
        out.extend(i for i, _ in row)
    return out


def reading_order(line_bboxes: list[list[int]], blocks: list[dict], rtl: bool):
    groups: dict[int, list[int]] = {}
    labels: dict[int, str] = {}
    bboxes: dict[int, list[int]] = {}
    nb = len(blocks)
    for i, lb in enumerate(line_bboxes):
        area = max(1, lb[2] * lb[3])
        best, best_ov = None, 0.0
        for j, b in enumerate(blocks):
            ov = _inter(lb, b["bbox"]) / area
            if ov > best_ov:
                best, best_ov = j, ov
        if best is None or best_ov < 0.5:
            best = nb + i
            labels[best] = "orphan"
            bboxes[best] = lb
        else:
            labels[best] = blocks[best]["label"]
            bboxes[best] = blocks[best]["bbox"]
        groups.setdefault(best, []).append(i)

    block_order = _rows([(g, bboxes[g]) for g in groups], rtl)
    paras, order = [], []
    for g in block_order:
        ids = _rows([(i, line_bboxes[i]) for i in groups[g]], rtl)
        paras.append({"line_ids": ids, "label": labels[g],
                      "bbox": union_bbox([line_bboxes[i] for i in ids])})
        order.extend(ids)
    return paras, order
