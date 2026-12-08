"""Approximate cell boxes (cellboxes.py) on hand-made tables: ruled, without vertical rules, a spanning header, right
to left and left to right, a text row between number rows, a title above the top rule, a scan with only the table
model's (stretched) boxes, kept and dropped exact boxes; the structure setting off and on; and the decide rule for a
reading from an approximate box (it may confirm Gemini, never replace it, and a disagreement gives no flag)."""
import json

import pytest
import yaml

from ocrsaai.tables import cellboxes, common, decide, structure
from ocrsaai.tables.db import DB

H = 20
COLS = [(100, 300), (300, 450), (450, 600)]
ROWS = [(40, 80), (80, 120), (120, 160), (160, 200)]


def word(text, x0, x1, y0, h=H):
    return {"text": text, "x0": x0, "x1": x1, "top": y0, "bottom": y0 + h}


def cell(r, c, text="", rs=1, cs=1, th=False, **kw):
    return {"r": r, "c": c, "rs": rs, "cs": cs, "th": th, "text": text, **kw}


def table(texts, dir_="ltr", head=1):
    """texts: rows of cell texts in logical order; the first `head` rows are header rows."""
    cells = [cell(r, c, t, th=r < head) for r, row in enumerate(texts) for c, t in enumerate(row)]
    return {"dir": dir_, "cells": cells, "n_rows": len(texts), "n_cols": len(texts[0]), "box_agrees": False}


def words_for(texts, dir_="ltr", rows=ROWS, cols=COLS):
    """One word per filled cell, placed in the middle of its ruled cell, printed left to right on the page."""
    out = []
    n = len(texts[0])
    for r, row in enumerate(texts):
        for c, t in enumerate(row):
            if not t:
                continue
            a = n - 1 - c if dir_ == "rtl" else c
            x0, x1 = cols[a]
            y0, y1 = rows[r]
            out.append(word(t, x0 + 20, x1 - 20, (y0 + y1) / 2 - H / 2))
    return out


def rules(rows=ROWS, cols=COLS, vertical=True):
    xs = [cols[0][0]] + [b for _, b in cols]
    ys = [rows[0][0]] + [b for _, b in rows]
    h = [(y, xs[0], xs[-1]) for y in ys]
    v = [(x, ys[0], ys[-1]) for x in xs] if vertical else []
    return h, v


def ev(words, vertical=True, horizontal=True, rows=ROWS, cols=COLS):
    h, v = rules(rows, cols, vertical)
    return {"words": words, "page_words": [], "h_rules": h if horizontal else [], "v_rules": v}


def boxes(g):
    return {(c["r"], c["c"]): c for c in g["cells"]}


def centre_in(c, a, b):
    x, y = (c["box"][0] + c["box"][2]) / 2, (c["box"][1] + c["box"][3]) / 2
    return a[0] <= x <= a[1] and b[0] <= y <= b[1]


TEXTS = [["Year", "Men", "Women"], ["2019", "1,250", "3,500"], ["2020", "1,300", "3,700"], ["2021", "1,410", "3,900"]]


def test_ruled_table_gets_the_ruled_cells():
    g = table(TEXTS)
    st = cellboxes.fill(g, (700, 240), ev(words_for(TEXTS)))
    assert st["placed"] == 12
    for c in g["cells"]:
        assert c["box_how"] == "pdf" and c["box_words"] == 1
        assert c["box"] == pytest.approx([COLS[c["c"]][0], ROWS[c["r"]][0], COLS[c["c"]][1], ROWS[c["r"]][1]], abs=1)


def test_without_vertical_rules_columns_come_from_word_gaps():
    g = table(TEXTS)
    cellboxes.fill(g, (700, 240), ev(words_for(TEXTS), vertical=False))
    for c in g["cells"]:
        assert centre_in(c, COLS[c["c"]], ROWS[c["r"]]) and c["box_how"] == "pdf" and c["box_words"] == 1
    b = boxes(g)
    assert b[(1, 0)]["box"][2] == pytest.approx(b[(1, 1)]["box"][0]) and 280 < b[(1, 0)]["box"][2] < 320


def test_without_any_rule_rows_come_from_the_text_lines():
    g = table(TEXTS)
    cellboxes.fill(g, (700, 240), ev(words_for(TEXTS), vertical=False, horizontal=False))
    assert all(centre_in(c, COLS[c["c"]], ROWS[c["r"]]) for c in g["cells"])


def test_rtl_columns_are_physical_and_spanning_header_covers_its_columns():
    texts = [["الفئة", "العدد", ""], ["الفئة", "ذكور", "إناث"], ["أ", "1,250", "3,500"], ["ب", "1,300", "3,700"]]
    g = table(texts, "rtl", head=2)
    g["cells"] = [c for c in g["cells"] if (c["r"], c["c"]) not in ((0, 2), (1, 0))]
    boxes(g)[(0, 0)]["rs"] = 2
    boxes(g)[(0, 1)]["cs"] = 2
    ws = [w for w in words_for(texts, "rtl") if w["text"] not in ("الفئة", "العدد")]
    ws += [word("الفئة", 470, 580, 90), word("العدد", 220, 330, 50)]
    cellboxes.fill(g, (700, 240), ev(ws, vertical=False))
    b = boxes(g)
    assert centre_in(b[(2, 0)], COLS[2], ROWS[2]) and centre_in(b[(2, 2)], COLS[0], ROWS[2])
    assert b[(0, 1)]["box"][0] == pytest.approx(COLS[0][0], abs=25) and b[(0, 1)]["box"][2] == pytest.approx(450, abs=25)
    assert b[(0, 1)]["box"][1] == pytest.approx(40, abs=5) and b[(0, 1)]["box"][3] == pytest.approx(80, abs=5)
    assert b[(0, 0)]["box"][1] == pytest.approx(40, abs=5) and b[(0, 0)]["box"][3] == pytest.approx(120, abs=5)


def test_text_row_between_number_rows():
    rows = ROWS + [(200, 240)]
    texts = [["Year", "Men", "Women"], ["2019", "1,250", "3,500"], ["Region total", "", ""], ["2020", "1,300", "3,700"],
             ["2021", "1,410", "3,900"]]
    g = table(texts)
    cellboxes.fill(g, (700, 280), ev(words_for(texts, rows=rows), vertical=False, horizontal=False, rows=rows))
    b = boxes(g)
    assert centre_in(b[(2, 0)], COLS[0], rows[2]) and centre_in(b[(3, 1)], COLS[1], rows[3])
    assert b[(2, 1)]["box_words"] == 0 and b[(2, 0)]["box_words"] == 1


def test_title_above_the_top_rule_is_not_a_row():
    ws = words_for(TEXTS) + [word("Table", 100, 300, 5), word("1", 310, 330, 5)]
    g = table(TEXTS)
    cellboxes.fill(g, (700, 240), ev(ws, vertical=False))
    assert all(centre_in(c, COLS[c["c"]], ROWS[c["r"]]) for c in g["cells"])


def test_scan_uses_the_table_model_unstretched():
    g = table(TEXTS)
    W, Hc = 700, 240
    tsr = {"cells": [cell(r, c, box=[COLS[c][0], ROWS[r][0] * W / Hc, COLS[c][1], ROWS[r][1] * W / Hc])
                     for r in range(4) for c in range(3)]}
    cellboxes.fill(g, (W, Hc), None, tsr)
    for c in g["cells"]:
        assert c["box_how"] == "tsr" and "box_words" not in c
        assert c["box"] == pytest.approx([COLS[c["c"]][0], ROWS[c["r"]][0], COLS[c["c"]][1], ROWS[c["r"]][1]], abs=1)


def test_scan_with_another_row_count_gets_no_box():
    g = table(TEXTS)
    tsr = {"cells": [cell(0, c, box=[COLS[c][0], 40, COLS[c][1], 200]) for c in range(3)]}
    assert cellboxes.fill(g, (700, 240), None, tsr)["placed"] == 0 and not any(c.get("box") for c in g["cells"])


def test_empty_row_between_placed_rows_is_interpolated():
    rows = ROWS + [(200, 240)]
    texts = [["Year", "Men", "Women"], ["2019", "1,250", "3,500"], ["", "", ""], ["2020", "1,300", "3,700"],
             ["2021", "1,410", "3,900"]]
    g = table(texts)
    cellboxes.fill(g, (700, 280), ev(words_for(texts, rows=rows), vertical=False, horizontal=False, rows=rows))
    b = boxes(g)
    assert centre_in(b[(2, 1)], COLS[1], rows[2]) and b[(2, 1)]["box_words"] == 0


def test_exact_boxes_kept_and_boxes_of_a_grid_that_does_not_agree_dropped():
    g = table(TEXTS)
    g["box_agrees"], g["box_source"] = True, "pdfgrid"
    exact = [1, 2, 3, 4]
    for c in g["cells"]:
        if c["r"] != 2:
            c["box"] = [COLS[c["c"]][0], ROWS[c["r"]][0], COLS[c["c"]][1], ROWS[c["r"]][1]]
    boxes(g)[(0, 0)]["box"] = exact
    cellboxes.fill(g, (700, 240), ev(words_for(TEXTS), vertical=False, horizontal=False))
    b = boxes(g)
    assert b[(0, 0)]["box"] == exact and "box_how" not in b[(0, 0)]
    assert b[(2, 1)]["box_how"] == "pdf" and centre_in(b[(2, 1)], COLS[1], ROWS[2])
    g = table(TEXTS)
    g["box_source"] = "pdfgrid"
    boxes(g)[(0, 0)]["box"] = exact
    cellboxes.fill(g, (700, 240), ev(words_for(TEXTS)))
    assert boxes(g)[(0, 0)]["box"] != exact and boxes(g)[(0, 0)]["box_how"] == "pdf"


def test_no_evidence_no_box():
    g = table(TEXTS)
    assert cellboxes.fill(g, (700, 240), None, None)["placed"] == 0 and not any(c.get("box") for c in g["cells"])


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setattr(common, "HOST_DATA", tmp_path)
    return tmp_path


def structure_batch(data, monkeypatch, approx):
    db = DB(common.batch_dir("sb") / "tables.db")
    rec = {"id": "P", "source": "gastat", "pdf": "x.pdf", "page": 1, "direction_hint": "ltr"}
    db.add_page(rec, "ok", size=[1000, 1000])
    db.add_table("P_t0", "P", 0, [0, 0, 700, 240], "c.png", 1.0)
    gem = table(TEXTS)
    gem.pop("box_agrees")
    db.put("P_t0", "gemini", True, {"grid": gem})
    db.put("P_t0", "qwen", False, None)
    (common.batch_dir("sb") / "config.yaml").write_text(yaml.safe_dump({"structure": {"approx_boxes": approx}}))
    monkeypatch.setattr(cellboxes, "table_evidence", lambda db, t, rec, size: ev(words_for(TEXTS), vertical=False))
    monkeypatch.setattr("sys.argv", ["structure", "sb"])
    structure.main()
    return db.get("P_t0", "structure")["data"]


def test_structure_setting_off_and_on(data, monkeypatch):
    off = structure_batch(data, monkeypatch, False)
    assert not any(c.get("box") for c in off["grid"]["cells"]) and "boxes" not in off
    on = structure_batch(data, monkeypatch, True)
    assert all(c.get("box_how") == "pdf" for c in on["grid"]["cells"]) and on["boxes"]["placed"] == 12
    assert [c["text"] for c in on["grid"]["cells"]] == [c["text"] for c in off["grid"]["cells"]]


def decided(data, cells, a, b, box_agrees=True, support=("pdfgrid", "gemini")):
    db = DB(common.batch_dir("bd") / "tables.db")
    g = {"dir": "ltr", "box_agrees": box_agrees, "n_rows": 1, "n_cols": len(cells), "problems": [], "cells": cells}
    db.put("T_t0", "structure", True, {"grid": g, "support": list(support), "dir": "ltr", "flags": []})
    db.put("T_t0", "cellsA", True, a)
    db.put("T_t0", "cellsB", True, b)
    vcfg = yaml.safe_load(open(common.REPO / "config.yaml"))["vote"]
    dcfg = {"local_only_confirm": True, "disagreement": "review",
            "accept": {"all_agree": False, "gemini_only_clean": False, "rule_settled": False}}
    return decide.decide_table(db, {"id": "T_t0"}, vcfg, dcfg)


def approx_cell(c, text, words=1, **kw):
    return cell(0, c, text, gemini=text, box=[c * 10, 0, c * 10 + 10, 10], box_how="pdf", box_words=words, **kw)


def test_decide_approximate_box_confirms_never_replaces_and_does_not_flag(data):
    cells = [approx_cell(0, "الرياض"), approx_cell(1, "جدة"), approx_cell(2, "مكة")]
    d = decided(data, cells, {"0,0": "الرياض", "0,1": "الطائف", "0,2": "x"}, {"0,0": "الرياض", "0,1": "الطائف",
                                                                               "0,2": "y"})
    got = {c["c"]: c for c in d["grid"]["cells"]}
    assert got[0]["how"] == "vote" and got[0]["text"] == "الرياض"
    assert got[1]["how"] == "gemini only" and got[1]["text"] == "جدة"
    assert got[2]["how"] == "gemini only" and got[2]["text"] == "مكة"
    assert not [f for f in d["flags"] if f.get("kind") in ("cell", "rule")]
    exact = [cell(0, 1, "جدة", gemini="جدة", box=[10, 0, 20, 10])]
    d = decided(data, exact, {"0,1": "الطائف"}, {"0,1": "الطائف"})
    assert d["grid"]["cells"][0]["text"] == "الطائف" and d["grid"]["cells"][0]["how"] == "vote"


def test_decide_approximate_box_and_pdf_words():
    pdf = {"box_how": "pdf"}
    assert decide.box_can_confirm({**pdf, "box_words": 0}, "") and not decide.box_can_confirm({**pdf, "box_words": 2}, "")
    assert decide.box_can_confirm({**pdf, "box_words": 1}, "جدة")
    assert not decide.box_can_confirm({**pdf, "box_words": 0}, "جدة")
    assert not decide.box_can_confirm({"box_how": "tsr"}, "جدة") and not decide.box_can_confirm({"box_how": "tsr"}, "")
    assert not decide.box_can_confirm({"box_how": "interpolated", "box_words": 1}, "جدة")


def test_decide_approximate_empty_cell(data):
    cells = [approx_cell(0, "", words=0), approx_cell(1, "", words=1), approx_cell(2, "جدة", words=0)]
    d = decided(data, cells, {"0,0": "", "0,1": "", "0,2": "جدة"}, {"0,0": "", "0,1": "", "0,2": "جدة"})
    got = {c["c"]: c["how"] for c in d["grid"]["cells"]}
    assert got == {0: "vote", 1: "gemini only", 2: "gemini only"}
    assert json.dumps(d["flags"]).count('"cell"') == 0


def test_collapsed_band_marks_the_table_interpolated():
    g = table(TEXTS)
    g["box_agrees"], g["box_source"] = True, "pdfgrid"
    for c in g["cells"]:
        if c["c"] == 0:
            c["box"] = [100, ROWS[c["r"]][0], 400, ROWS[c["r"]][1]]
        elif c["c"] == 2:
            c["box"] = [300, ROWS[c["r"]][0], 600, ROWS[c["r"]][1]]
    st = cellboxes.fill(g, (700, 240), None)
    assert st["collapsed"] == 4 and st["placed"] == 0
    g = table(TEXTS)
    g["box_agrees"], g["box_source"] = True, "pdfgrid"
    for c in g["cells"]:
        if c["c"] == 0:
            c["box"] = [100, ROWS[c["r"]][0], 300, ROWS[c["r"]][1]]
        elif c["c"] == 2:
            c["box"] = [450, ROWS[c["r"]][0], 600, ROWS[c["r"]][1]]
    g["cells"].append(cell(4, 1, "x"))
    g["n_rows"] = 5
    st = cellboxes.fill(g, (700, 240), None)
    assert st["collapsed"] > 0 and {c.get("box_how") for c in g["cells"] if c["c"] == 1 and c.get("box")} == \
        {"interpolated"}
