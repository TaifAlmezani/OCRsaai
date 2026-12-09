"""Row check of number cells against the PDF text layer (pdfnumbers.py) on hand-made rows, and its use in decide
with the setting decide.pdf_number_rows on and off: one-source cells, disputed cells overturned by the PDF row,
row layout flags (mirrored, missing, extra, mixed rows) and glyph-code text layers."""
import json

import pytest
import yaml

from ocrsaai.tables import common, decide, pdfnumbers
from ocrsaai.tables.db import DB

H = 10


def tok(text, x, y, w=40):
    return {"text": text, "x0": x, "x1": x + w, "top": y, "bottom": y + H}


def grid(rows, dir_="ltr"):
    """rows: lists of cell texts in logical order (c = 0 first in the table's direction)."""
    cells = [{"r": r, "c": c, "rs": 1, "cs": 1, "th": False, "text": t} for r, row in enumerate(rows)
             for c, t in enumerate(row)]
    return {"dir": dir_, "cells": cells, "n_rows": len(rows), "n_cols": max(len(r) for r in rows)}


def pdf(rows, x0=100, pitch=100, y0=100, step=30):
    """rows: lists of printed numbers left to right (None = nothing printed in that column)."""
    out = []
    for i, row in enumerate(rows):
        for k, t in enumerate(row):
            if t is not None:
                out.append(tok(t, x0 + k * pitch, y0 + i * step))
    return out


BODY = [["Year", "A", "B"], ["2019", "1,250", "3.5"], ["2020", "1,300", "3.7"], ["2021", "1,410", "3.9"],
        ["2022", "1,520", "4.1"]]
PRINTED = [r[:] for r in BODY[1:]]


def verdicts(res):
    return {k: v["verdict"] for k, v in res["cells"].items()}


def test_all_match_ltr_with_boxes_in_crop_pixels():
    res = pdfnumbers.check(grid(BODY), pdf(PRINTED), table_box=(50, 80), scale=2.0)
    assert res["ran"] and res["order"] == "forwards"
    assert set(verdicts(res).values()) == {"match"} and res["counts"]["match"] == 12
    assert res["cells"][(1, 1)]["box"] == [(200 - 50) * 2.0, (100 - 80) * 2.0, (240 - 50) * 2.0, (110 - 80) * 2.0]


def test_rtl_cells_are_read_in_physical_order():
    rtl = [list(reversed(r)) for r in BODY]
    res = pdfnumbers.check(grid(rtl, "rtl"), pdf(PRINTED))
    assert set(verdicts(res).values()) == {"match"}
    res = pdfnumbers.check(grid(rtl, "ltr"), pdf(PRINTED))
    assert "match" not in [v for k, v in verdicts(res).items() if k[1] != 1]


def test_extra_pdf_rows_are_skipped_and_counted():
    printed = [["3"], *PRINTED[:2], ["2013", "100"], *PRINTED[2:]]
    toks = pdf(printed)
    res = pdfnumbers.check(grid(BODY), toks)
    assert set(verdicts(res).values()) == {"match"}
    assert res["counts"]["pdf_rows_left"] == 1 and res["pdf_rows_left"] == ["2013 100"]


def test_missing_pdf_row_leaves_its_cells_unmatched():
    rows = BODY[:3] + [["2023", "9,999", "8.8"]] + BODY[3:]
    res = pdfnumbers.check(grid(rows), pdf(PRINTED))
    v = verdicts(res)
    assert [v[(3, c)] for c in range(3)] == ["unmatched"] * 3
    assert all(x == "match" for k, x in v.items() if k[0] != 3)


def test_one_wrong_digit_differs_and_keeps_the_pdf_token():
    rows = [r[:] for r in BODY]
    rows[2][1] = "1,800"
    res = pdfnumbers.check(grid(rows), pdf(PRINTED))
    assert res["cells"][(2, 1)]["verdict"] == "differs" and res["cells"][(2, 1)]["pdf"] == "1,300"
    assert sum(1 for x in verdicts(res).values() if x == "match") == 11


def test_swapped_pair_differs_on_both_cells():
    rows = [r[:] for r in BODY]
    rows[3][1], rows[3][2] = rows[3][2], rows[3][1]
    res = pdfnumbers.check(grid(rows), pdf(PRINTED))
    assert res["cells"][(3, 1)]["verdict"] == "differs" and res["cells"][(3, 2)]["verdict"] == "differs"


def test_row_whose_only_number_differs_is_paired_between_two_kept_rows():
    rows = [["x", "10"], ["y", "20"], ["z", "35"], ["w", "40"]]
    res = pdfnumbers.check(grid(rows), pdf([[None, "10"], [None, "20"], ["7", "30"], [None, "40"]]))
    assert res["cells"][(2, 1)]["verdict"] == "differs" and res["cells"][(2, 1)]["pdf"] == "30"


def test_separator_differs_is_digits_match_with_both_forms():
    rows = [r[:] for r in BODY]
    rows[1][1] = "1.250"
    res = pdfnumbers.check(grid(rows), pdf(PRINTED))
    c = res["cells"][(1, 1)]
    assert c["verdict"] == "digits_match" and c["pdf"] == "1,250" and c["pdf_form"] == "1,250"


def test_decimal_point_moved_is_not_a_match():
    rows = [r[:] for r in BODY]
    rows[4][2] = "41."
    rows[3][2] = "3.9"
    rows[2][2] = ".37"
    res = pdfnumbers.check(grid(rows), pdf(PRINTED))
    assert res["cells"][(2, 2)]["verdict"] == "digits_match" and res["cells"][(4, 2)]["verdict"] == "digits_match"


def test_numbers_stored_back_to_front_are_read_in_that_order_only():
    back = [[pdfnumbers.backwards(t) for t in r] for r in PRINTED]
    res = pdfnumbers.check(grid(BODY), pdf(back))
    assert res["order"] == "backwards" and set(verdicts(res).values()) == {"match"}
    assert res["cells"][(1, 1)]["pdf"] == "1,250"
    rows = [r[:] for r in BODY]
    rows[1][1] = "052,1"
    res = pdfnumbers.check(grid(rows), pdf(back))
    assert res["cells"][(1, 1)]["verdict"] == "differs"


def test_arabic_indic_digits_match_latin_text_layer_and_choice_keeps_the_script():
    tr = str.maketrans("0123456789.", "٠١٢٣٤٥٦٧٨٩٫")
    rows = [[t.translate(tr) for t in r] for r in BODY]
    res = pdfnumbers.check(grid(rows), pdf(PRINTED))
    assert set(verdicts(res).values()) == {"match"}
    rows[2][2] = "٣,٧"
    res = pdfnumbers.check(grid(rows), pdf(PRINTED))
    assert res["cells"][(2, 2)]["verdict"] == "digits_match" and res["cells"][(2, 2)]["pdf_form"] == "٣٫٧"
    rows[2][2] = "٣٫٧"
    assert pdfnumbers.check(grid(rows), pdf(PRINTED))["cells"][(2, 2)]["verdict"] == "match"
    tr = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
    res = pdfnumbers.check(grid(BODY), pdf([[t.translate(tr) for t in r] for r in PRINTED]))
    assert set(verdicts(res).values()) == {"match"}


def test_brackets_minus_and_percent():
    rows = [["a", "(5.2)", "12%"], ["b", "-3.1", "%7"], ["c", "4", "9"], ["d", "6", "8"]]
    printed = [["(5.2)", "%12"], ["-3.1", "7%"], ["4", "9"], ["6", "8"]]
    res = pdfnumbers.check(grid(rows), pdf(printed, x0=200))
    assert set(verdicts(res).values()) == {"match"}
    printed = [["-5.2", "12"], ["(3.1)", "7%"], ["4", "9"], ["6", "8"]]
    res = pdfnumbers.check(grid(rows), pdf(printed, x0=200))
    v = res["cells"]
    assert v[(0, 1)]["verdict"] == "digits_match" and v[(0, 1)]["pdf_form"] == "-5.2"
    assert v[(0, 2)]["verdict"] == "digits_match" and v[(0, 2)]["pdf_form"] == "12"
    assert v[(1, 1)]["verdict"] == "digits_match" and v[(1, 1)]["pdf_form"] == "(3.1)"
    assert v[(1, 2)]["verdict"] == "match"


def test_value_moved_into_the_next_column_is_never_a_match():
    rows = [["a", "10", "20", "30"], ["b", "11", "21", "31"], ["c", "12", "22", ""], ["d", "13", "23", "33"]]
    printed = [["10", "20", "30"], ["11", "21", "31"], [None, "12", "22"], ["13", "23", "33"]]
    res = pdfnumbers.check(grid(rows), pdf(printed, x0=200))
    v = verdicts(res)
    assert v[(2, 1)] != "match" and v[(2, 2)] != "match"
    assert all(x == "match" for k, x in v.items() if k[0] != 2)


def test_repeated_row_among_equal_rows_is_not_used():
    rows = [["a", "500"], ["b", "500"], ["c", "500"], ["d", "700"]]
    res = pdfnumbers.check(grid(rows), pdf([[None, "500"], [None, "500"], [None, "700"]]))
    v = res["cells"]
    assert all(v[(r, 1)]["verdict"] == "unmatched" for r in range(3))
    assert sum(v[(r, 1)]["why"] == "row pairing not certain" for r in range(3)) == 2


def test_number_written_with_spaces_matches_tokens_split_by_the_text_layer():
    rows = [["a", "1 250"], ["b", "2 300"], ["c", "3 410"]]
    toks = []
    for i, (big, small) in enumerate((("1", "250"), ("2", "300"), ("3", "410"))):
        toks += [tok(big, 300, 100 + 30 * i, w=8), tok(small, 311, 100 + 30 * i, w=24)]
    res = pdfnumbers.check(grid(rows), toks)
    assert set(verdicts(res).values()) == {"match"}


def test_cells_not_checked_and_tables_not_run():
    rows = [["a", "48 31"], ["b", "5"], ["c", "6"], ["d", "7"]]
    res = pdfnumbers.check(grid(rows), pdf([["48", "31"], ["5"], ["6"], ["7"]], x0=200))
    assert res["cells"][(0, 1)] == {"verdict": "unmatched", "why": "several numbers in the cell"}
    assert not pdfnumbers.check(grid([["a", "b"]]), pdf([["1"]]))["ran"]
    r = pdfnumbers.check(grid(BODY), [])
    assert not r["ran"] and r["reason"] == "no digits in the text layer under the box"


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setattr(common, "HOST_DATA", tmp_path)
    return tmp_path


def decide_with(data, monkeypatch, gemini_rows, printed, on, readings=None, readings_b=None, why="",
                pdf_grid=None, box_agrees=False, support=None):
    db = DB(common.batch_dir("bp") / "tables.db")
    g = grid(gemini_rows)
    for c in g["cells"]:
        c["gemini"] = c["text"]
    g.update(box_agrees=box_agrees, problems=[])
    support = support or (["pdfgrid", "gemini"] if pdf_grid else ["gemini"])
    db.put("P_t0", "structure", True, {"grid": g, "support": support, "dir": "ltr", "flags": []})
    if pdf_grid:
        db.put("P_t0", "pdfgrid", True, pdf_grid)
    db.put("P_t0", "cellsA", True, readings or {})
    db.put("P_t0", "cellsB", True, readings if readings_b is None else readings_b)
    toks = pdf(printed)
    monkeypatch.setattr(decide.pdfnumbers, "text_layer", lambda db, t: (None, why) if why else (toks, ""))
    monkeypatch.setattr(decide.pdfnumbers, "check_table",
                        lambda db, t, g, layer=None: {"ran": False, "reason": layer[1], "cells": {}, "counts": {}}
                        if layer[1] else pdfnumbers.check(g, layer[0], (0, 0), 1.0))
    vcfg = yaml.safe_load(open(common.REPO / "config.yaml"))["vote"]
    dcfg = {"local_only_confirm": True, "disagreement": "pdf_then_gemini",
            "accept": {"all_agree": False, "gemini_only_clean": False, "rule_settled": False}}
    if on is not None:
        dcfg["pdf_number_rows"] = on
    return decide.decide_table(db, {"id": "P_t0"}, vcfg, dcfg)


def test_decide_off_is_unchanged(data, monkeypatch):
    rows = [r[:] for r in BODY]
    rows[2][1] = "1,800"
    absent = decide_with(data, monkeypatch, rows, PRINTED, None)
    off = decide_with(data, monkeypatch, rows, PRINTED, False)
    assert json.dumps(absent, sort_keys=True) == json.dumps(off, sort_keys=True)
    assert "pdf_rows" not in off and not any("pdf_row" in c for c in off["grid"]["cells"])
    assert {c["how"] for c in off["grid"]["cells"]} == {"gemini only"}
    assert off["flags"] == [{"kind": "gemini_only",
                             "note": "15 cells were read by Gemini only: compare them with the scan"}]


def test_decide_on_settles_flags_and_offers_the_pdf_form(data, monkeypatch):
    rows = [r[:] for r in BODY]
    rows[2][1] = "1,800"
    rows[3][2] = "3,9"
    d = decide_with(data, monkeypatch, rows, PRINTED, True)
    cells = {(c["r"], c["c"]): c for c in d["grid"]["cells"]}
    assert cells[(1, 1)]["how"] == "gemini+pdf row" and cells[(1, 1)]["box"] == [200, 100, 240, 110]
    assert cells[(1, 1)]["pdf_row"]["verdict"] == "match"
    assert cells[(3, 2)]["how"] == "gemini+pdf row (digits)" and cells[(3, 2)]["text"] == "3,9"
    assert cells[(2, 1)]["how"] == "gemini only" and cells[(2, 1)]["text"] == "1,800"
    cell_flags = [f for f in d["flags"] if "r" in f]
    assert {"r": 3, "c": 2, "kind": "form", "note": "PDF prints 3.9", "choice": "3.9"} in cell_flags
    assert {"r": 2, "c": 1, "kind": "digits", "note": "PDF digits in this row: 1,300", "choice": "1,300"} in cell_flags
    assert len(cell_flags) == 2
    note = [f["note"] for f in d["flags"] if f["kind"] == "gemini_only"]
    assert note == ["4 cells were read by Gemini only (1 numbers, 3 text, 0 empty): compare them with the scan"]
    assert d["pdf_rows"]["ran"] and d["pdf_rows"]["counts"]["match"] == 10
    assert d["pdf_rows"]["one_source"] == {"match": 10, "digits_match": 1, "differs": 1}
    assert d["accept"] is None and not d["clean"]


def test_decide_on_keeps_cells_settled_by_two_sources_and_flags_them_red(data, monkeypatch):
    rows = [r[:] for r in BODY]
    rows[2][1] = "1,800"
    d = decide_with(data, monkeypatch, rows, PRINTED, True, readings={"2,1": "1,800"})
    c = next(c for c in d["grid"]["cells"] if (c["r"], c["c"]) == (2, 1))
    assert c["how"] == "vote" and c["text"] == "1,800"
    assert c["pdf_row"]["verdict"] == "differs" and c["pdf_row"]["pdf"] == "1,300"
    assert [f for f in d["flags"] if f.get("kind") == "digits"] == [
        {"r": 2, "c": 1, "kind": "digits", "note": "PDF digits in this row: 1,300", "choice": "1,300"}]


def cell_of(d, r, c):
    return next(x for x in d["grid"]["cells"] if (x["r"], x["c"]) == (r, c))


FREE = {"support": ["gemini", "tsr"], "box_agrees": True}


def test_vote_against_the_pdf_row_is_overturned_by_the_reading_that_matches(data, monkeypatch):
    rows = [r[:] for r in BODY]
    rows[2][1] = "1,300"
    d = decide_with(data, monkeypatch, rows, PRINTED, False, readings={"2,1": "1,800"}, **FREE)
    assert cell_of(d, 2, 1)["text"] == "1,800" and cell_of(d, 2, 1)["how"] == "vote"
    d = decide_with(data, monkeypatch, rows, PRINTED, True, readings={"2,1": "1,800"}, **FREE)
    c = cell_of(d, 2, 1)
    assert c["text"] == "1,300" and c["how"] == "rule: gemini matches the PDF row"
    assert c["pdf_row"]["verdict"] == "match" and c["pdf_row"]["replaced"] == "1,800"
    assert {"r": 2, "c": 1, "kind": "rule", "note": "rule: gemini matches the PDF row"} in d["flags"]
    assert not [f for f in d["flags"] if f["kind"] == "digits"]
    assert d["pdf_rows"]["disputed"] == {"reading matches the PDF row": 1}


def test_vote_against_the_pdf_row_with_no_matching_reading_is_red(data, monkeypatch):
    rows = [r[:] for r in BODY]
    rows[2][1] = "1,900"
    d = decide_with(data, monkeypatch, rows, PRINTED, True, readings={"2,1": "1,800"}, **FREE)
    c = cell_of(d, 2, 1)
    assert c["text"] == "1,800" and c["how"] == "vote"
    assert {"r": 2, "c": 1, "kind": "digits", "note": "PDF digits in this row: 1,300", "choice": "1,300"} in d["flags"]
    assert d["pdf_rows"]["disputed"] == {"no reading matches the PDF row": 1}


def test_reading_with_the_pdf_digits_but_another_form_does_not_win(data, monkeypatch):
    rows = [r[:] for r in BODY]
    rows[2][1] = "1.300"
    d = decide_with(data, monkeypatch, rows, PRINTED, True, readings={"2,1": "1,800"}, **FREE)
    c = cell_of(d, 2, 1)
    assert c["text"] == "1,800" and c["how"] == "vote"
    assert [f["choice"] for f in d["flags"] if f["kind"] == "digits"] == ["1,300"]


def test_disputed_cell_settled_by_the_rule_is_overturned_by_a_local_reading(data, monkeypatch):
    rows = [r[:] for r in BODY]
    rows[2][1] = "1,900"
    d = decide_with(data, monkeypatch, rows, PRINTED, True, readings={"2,1": "1,800"}, readings_b={"2,1": "1,300"},
                    **FREE)
    c = cell_of(d, 2, 1)
    assert c["text"] == "1,300" and c["how"] == "rule: ain matches the PDF row"
    assert c["readings"] == {"gemini": "1,900", "nuqta": "1,800", "ain": "1,300"}
    d = decide_with(data, monkeypatch, rows, PRINTED, False, readings={"2,1": "1,800"}, readings_b={"2,1": "1,300"},
                    **FREE)
    assert cell_of(d, 2, 1)["how"] == "rule: Gemini (no reading matches the PDF)"


def test_glyph_code_text_layer_drops_the_grid_digits(data, monkeypatch):
    pg = {"cells": [{"r": r, "c": c, "digits": ["20"]} for r in range(5) for c in range(3)], "n_rows": 5, "n_cols": 3}
    rows = [r[:] for r in BODY]
    on = decide_with(data, monkeypatch, rows, PRINTED, True, why=pdfnumbers.GLYPHS, pdf_grid=pg)
    assert not [f for f in on["flags"] if f["kind"] == "digits"]
    assert on["pdf_rows"]["reason"] == pdfnumbers.GLYPHS and not on["pdf_rows"]["ran"]
    other = decide_with(data, monkeypatch, rows, PRINTED, True, why="scan", pdf_grid=pg)
    assert len([f for f in other["flags"] if f["kind"] == "digits"]) == 12
    off = decide_with(data, monkeypatch, rows, PRINTED, False, pdf_grid=pg)
    assert len([f for f in off["flags"] if f["kind"] == "digits"]) == 12
    pg["cells"] = [{**c, "digits": [pdfnumbers.key_of(rows[c["r"]][c["c"]])]} for c in pg["cells"]]
    assert {cell_of(decide_with(data, monkeypatch, rows, PRINTED, False, pdf_grid=pg), 1, 1)["how"]} == {"gemini+pdf"}
    assert cell_of(decide_with(data, monkeypatch, rows, PRINTED, True, why=pdfnumbers.GLYPHS, pdf_grid=pg),
                   1, 1)["how"] == "gemini only"


def test_glyph_codes_rule():
    cid = [{"text": "(cid:20)"}] * 4 + [{"text": "a"}] * 6
    words = [{"text": "(cid:20)(cid:21)"}, {"text": "abc"}]
    assert pdfnumbers.glyph_codes(cid, words)
    assert not pdfnumbers.glyph_codes(cid, words + [{"text": "12"}])
    assert not pdfnumbers.glyph_codes([{"text": "(cid:20)"}] * 3 + [{"text": "a"}] * 7, words)
    assert not pdfnumbers.glyph_codes([], [])


WIDE = [["Item", "A", "B", "C"]] + [[f"x{i}", f"{i}1", f"{i}2", f"{i}3"] for i in range(1, 9)]
WIDE_PRINTED = [r[1:] for r in WIDE[1:]]


def layout(rows, printed, x0=200):
    return pdfnumbers.check(grid(rows), pdf(printed, x0=x0))["layout"]


def test_layout_clean_table_has_no_row_flags():
    assert layout(WIDE, WIDE_PRINTED) == {"mirrored": [], "missing": [], "extra": [], "mixed": []}


def test_layout_mirrored_rows():
    rows = [r[:] for r in WIDE]
    for i in (4, 5, 6):
        rows[i] = [rows[i][0]] + rows[i][1:][::-1]
    assert layout(rows, WIDE_PRINTED)["mirrored"] == [5, 6, 7]
    rows = [r[:] for r in WIDE]
    rows[4] = [rows[4][0]] + rows[4][1:][::-1]
    assert layout(rows, WIDE_PRINTED)["mirrored"] == [5]
    rows[6][2] = "99"
    rows[7][2] = "98"
    assert layout(rows, WIDE_PRINTED)["mirrored"] == []


def test_layout_rows_that_read_the_same_backwards_are_not_mirrored():
    rows = [r[:] for r in WIDE]
    printed = [r[:] for r in WIDE_PRINTED]
    for i in (4, 5):
        rows[i] = [rows[i][0], "7", rows[i][2], "8"]
        printed[i - 1] = ["8", rows[i][2], "7"]
    lay = layout(rows, printed)
    assert lay["mirrored"] == [5, 6]
    for i in (4, 5):
        rows[i] = [rows[i][0], "7", rows[i][2], "7"]
        printed[i - 1] = ["7", rows[i][2], "7"]
    assert layout(rows, printed)["mirrored"] == []


def test_layout_missing_pdf_rows_are_placed_after_their_label_row():
    rows = WIDE[:4] + WIDE[6:]
    lay = layout(rows, WIDE_PRINTED)
    assert lay["missing"] == [{"after": 4, "rows": ["41 42 43", "51 52 53"]}] and not lay["extra"]


def test_layout_bilingual_heading_numbers_are_not_missing_rows():
    printed = WIDE_PRINTED[:3] + [["10", None, "١٠"]] + WIDE_PRINTED[3:]
    assert layout(WIDE, printed)["missing"] == []


def test_layout_extra_and_mixed_label_rows():
    rows = WIDE[:4] + [["new", "71", "72", "73"], ["new2", "81", "82", "83"]] + WIDE[4:]
    printed = WIDE_PRINTED
    lay = layout(rows, printed)
    assert lay["extra"] == [5, 6] and not lay["missing"]
    rows = [r[:] for r in WIDE]
    rows[4] = ["x4", "91", "92"]
    lay = layout(rows, WIDE_PRINTED)
    assert lay["mixed"] == [{"after": 4, "label_rows": [5], "rows": ["41 42 43"]}]


def test_layout_gap_with_an_unchecked_cell_is_left_out():
    rows = WIDE[:4] + [["x", "48 31", "", ""]] + WIDE[6:]
    assert layout(rows, WIDE_PRINTED)["missing"] == []


def test_layout_flags_in_decide(data, monkeypatch):
    rows = [r[:] for r in WIDE]
    for i in (4, 5, 6):
        rows[i] = [rows[i][0]] + rows[i][1:][::-1]
    rows = rows[:2] + rows[3:]
    d = decide_with(data, monkeypatch, rows, [r[:] for r in WIDE_PRINTED], True)
    notes = [f["note"] for f in d["flags"] if f["kind"] == "structure"]
    assert notes == ["columns: label rows 4-6 are written in mirrored column order (the PDF row has the same "
                     "numbers right to left)",
                     "rows: the PDF text has 1 number row that the label does not have, after label row 2 (21 22 23)"]
    assert decide.layout_flags({"extra": [3, 4, 5, 9], "mixed": [{"after": 2, "label_rows": [3], "rows": ["1 2"]}]}) == [
        {"kind": "structure", "note": "rows: label rows 3-5, 9 have numbers but no PDF row"},
        {"kind": "structure", "note": "rows: label row 3 and the 1 PDF number row after label row 2 do not line up"}]
    off = decide_with(data, monkeypatch, rows, [r[:] for r in WIDE_PRINTED], False)
    assert not [f for f in off["flags"] if f["kind"] == "structure"]


def test_form_of_requires_both_parentheses():
    assert pdfnumbers.form_of("5)") != pdfnumbers.form_of("(5)") != pdfnumbers.form_of("(5")
    assert pdfnumbers.form_of("(5)") == pdfnumbers.form_of("( 5 )")
    for label in ("5)", "(5"):
        rows = [["a", label], ["b", "6"], ["c", "7"], ["d", "8"]]
        res = pdfnumbers.check(grid(rows), pdf([["(5)"], ["6"], ["7"], ["8"]], x0=200))
        assert res["cells"][(0, 1)]["verdict"] == "digits_match" and res["cells"][(0, 1)]["pdf_form"] == "(5)"
    rows = [["a", "(5)"], ["b", "6"], ["c", "7"], ["d", "8"]]
    res = pdfnumbers.check(grid(rows), pdf([["5)"], ["6"], ["7"], ["8"]], x0=200))
    assert res["cells"][(0, 1)]["verdict"] == "digits_match" and res["cells"][(0, 1)]["pdf_form"] == "5)"


@pytest.mark.parametrize("label,printed,default", [
    ("١,٢٥٠", "١٫٢٥٠", "١٫٢٥٠"),
    ("١,٢٥٠", "1.250", "١,٢٥٠"),
    ("١٬٢٥٠", "1.250", "١,٢٥٠"),
    ("١٬٢٥٠", "1٫250", "١٫٢٥٠"),
])
def test_separator_rule_sets_the_default_of_a_blue_cell(data, monkeypatch, label, printed, default):
    tr = str.maketrans("0123456789,", "٠١٢٣٤٥٦٧٨٩,")
    rows = [r[:2] for r in BODY]
    for r in rows[1:]:
        r[1] = r[1].translate(tr)
    rows[1][1] = label
    pdf_rows = [[r[0], r[1].replace(",", ".")] for r in PRINTED]
    pdf_rows[0][1] = printed
    d = decide_with(data, monkeypatch, rows, pdf_rows, True)
    c = cell_of(d, 1, 1)
    assert c["how"] == "gemini+pdf row (digits)" and c["text"] == default
    f = [f for f in d["flags"] if (f.get("r"), f.get("c")) == (1, 1)]
    assert [x["kind"] for x in f] == ["form"]
    assert ("separator set by T's rule" in f[0]["note"]) == (default != label)
    off = decide_with(data, monkeypatch, rows, pdf_rows, False)
    assert cell_of(off, 1, 1)["text"] == label


def test_separator_rule_leaves_other_forms_alone():
    assert pdfnumbers.separator_default("٢,٥", "2.5") is None
    assert pdfnumbers.separator_default("٢,٢", "٢٫٢") == "٢٫٢"
    assert pdfnumbers.separator_default("١,٢٣٤٫٥", "١٬٢٣٤٫٥") is None
    assert pdfnumbers.separator_default("١٬٢٣٤٫٥", "1,234.5") == "١,٢٣٤٫٥"
    assert pdfnumbers.separator_default("١ ٢٣٤٬٥", "1234٫5") == "١ ٢٣٤٫٥"
    assert pdfnumbers.separator_default("١٢٣٤٬٥", "1234٫5") == "١٢٣٤٫٥"
    assert pdfnumbers.separator_default("1,250", "1٫250") is None
    assert pdfnumbers.separator_default("(١,٢٥٠)", "1٫250") is None
    assert pdfnumbers.separator_default("١,٢٥٠", "1,250") is None
