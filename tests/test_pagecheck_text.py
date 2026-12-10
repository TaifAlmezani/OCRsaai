"""The text check of the page check (pagecheck.text_check, setting structure.text_check, off by default) on a small
hand-made word table with no numbers: right grid verified, wrong grids not, direction proved by the mirror test,
text layer words back to front and in presentation forms, and the rule of r3_confirm.py reading its answer."""
import json

import yaml

from ocrsaai.tables import grid, pagecheck, pdfnumbers, r3_confirm
from ocrsaai.tables.common import REPO

H = 20
COLS = [(100, 260), (260, 400), (400, 540)]
ROWS = [(40, 80), (80, 120), (120, 160), (160, 200)]
TEXT = [("Name", "City", "Job"), ("Ali", "Riyadh", "Teacher"), ("Omar", "Jeddah", "Doctor"),
        ("Sara", "Dammam", "Nurse")]
NO_NUMBERS = {"ran": False, "reason": "no number token"}


def cell(r, c, text="", rs=1, cs=1, th=False):
    return {"r": r, "c": c, "rs": rs, "cs": cs, "th": th, "text": text}


def table(rows=TEXT):
    return {"dir": "ltr", "cells": [cell(r, c, x, th=r == 0) for r, row in enumerate(rows) for c, x in enumerate(row)]}


def page(rows=TEXT, layer=lambda s: s):
    words = []
    for r, row in enumerate(rows):
        for c, x in enumerate(row):
            xc, yc = sum(COLS[c]) / 2, sum(ROWS[r]) / 2
            words.append({"text": layer(x), "x0": xc - 30, "x1": xc + 30, "top": yc - H / 2, "bottom": yc + H / 2})
    x0, x1, y0, y1 = COLS[0][0], COLS[-1][1], ROWS[0][0], ROWS[-1][1]
    h = [(y, x0, x1) for y in [a for a, _ in ROWS] + [y1]]
    v = [(x, y0, y1) for x in [a for a, _ in COLS] + [x1]]
    return {"words": words, "page_words": [], "h_rules": h, "v_rules": v}


def check(g, ev=None, numbers=NO_NUMBERS, text=True):
    return pagecheck.check(g, ev or page(), (640, 240), numbers, text=text)


def test_setting_is_off_by_default():
    cfg = yaml.safe_load(open(REPO / "tables.yaml"))
    assert cfg["structure"]["text_check"] is False and pagecheck.TEXT is False
    out = check(table(), text=False)
    assert out["verdict"] == "unsure" and out["why"] == "no number check" and "text" not in out


def test_text_check_verifies_a_word_table_and_proves_its_direction():
    out = check(table())
    assert out["verdict"] == "verified" and out["rows_by"] == "text", out
    t = out["text"]
    assert (t["ok"], t["direction"], t["cells"], t["match"], t["rows"], t["distinct_rows"]) == \
        (True, "proved", 12, 12, 3, 3)
    assert t["mirror"]["ok"] is False


def test_text_layer_back_to_front_and_in_presentation_forms():
    rows = [("الاسم", "المدينة", "العمل"), ("علي", "الرياض", "معلم"), ("عمر", "جدة", "طبيب"),
            ("سارة", "الدمام", "ممرضة")]
    forms = {"المدينة": "ﺔﻨﻳﺪﻤﻟﺍ"}
    out = check(table(rows), page(rows, layer=lambda s: forms.get(s, s[::-1])))
    assert out["verdict"] == "verified" and out["text"]["direction"] == "proved", out
    assert pagecheck.same_text(pagecheck.bag("سارة"), pagecheck.bag("ﺓﺭﺎﺳ")) == 1.0


def test_wrong_grids_are_not_verified():
    g = grid.from_cells(table())
    assert check(grid.mirror(g))["verdict"] != "verified"
    swapped = table([TEXT[0]] + [(a, c, b) for a, b, c in TEXT[1:]])
    assert check(swapped)["verdict"] != "verified"
    assert check(table(TEXT[:-1]))["verdict"] != "verified"
    rows_swapped = table([TEXT[0], TEXT[2], TEXT[1], TEXT[3]])
    assert check(rows_swapped)["verdict"] != "verified"
    merged = table(TEXT[:2] + [tuple(f"{a} {b}" for a, b in zip(TEXT[2], TEXT[3]))])
    assert check(merged)["verdict"] != "verified"


def test_digits_must_match_exactly():
    rows = [TEXT[0]] + [(a, b, f"{c} 50,000") for a, b, c in TEXT[1:]]
    assert check(table(rows), page(rows))["verdict"] == "verified"
    printed = [TEXT[0]] + [(a, b, f"{c} 20,000") for a, b, c in TEXT[1:]]
    out = check(table(rows), page(printed))
    assert out["verdict"] == "unsure" and not out["text"]["ok"] and "text differs" in out["text"]["why"][0]


def test_a_header_row_taken_for_a_title_still_counts():
    ev = page()
    head = [w for w in ev["words"] if w["top"] < ROWS[0][1]]
    body = dict(ev, words=[w for w in ev["words"] if w not in head], title_words=head,
                h_rules=[r for r in ev["h_rules"] if r[0] >= ROWS[1][0]])
    g = table(TEXT[1:])
    out = check(g, body)
    assert out["verdict"] != "verified" and "title block" in out["text"]["why"][-1], out
    assert check(g, dict(body, title_words=[]))["verdict"] == "verified"


def test_no_text_check_on_a_glyph_code_layer_and_numbers_come_first():
    out = check(table(), numbers={"ran": False, "reason": pdfnumbers.GLYPHS})
    assert out["verdict"] == "unsure" and "text" not in out
    bad = {"ran": True, "counts": {"number_cells": 4, "match": 1}, "layout": {}}
    out = check(table(), numbers=bad)
    assert out["verdict"] == "unsure" and out["rows_ok"] is False and "rows_by" not in out


def confirm(page, flags=(), agree=1.0):
    src = {"gemini": grid.from_cells(table())}
    s = {"support": ["gemini"], "flags": list(flags), "agree": {"pdfgrid~gemini": agree}}
    return r3_confirm.rule({"k": 0}, {"direction_hint": "ltr"}, src, s, page, None)


def test_rule_takes_the_text_check_for_direction_and_column_order():
    text = {"ok": True, "direction": "proved", "cells": 9, "match": 9, "rows": 3, "rows_ok": 3, "distinct_rows": 3}
    d = confirm({"verdict": "verified", "rows_by": "text", "order": {"rows_ok": 0}, "text": text},
                ["direction: no layout signal, Gemini proposes ltr; confirm on the image"])
    assert (d["confirmed"], d["step"]) == (True, 6)
    assert d["checks"][1].startswith("text check: 9 of 9 cells") and "direction proved" in d["checks"][1]
    d = confirm({"verdict": "unsure", "order": {"rows_ok": 0}, "text": text})
    assert (d["confirmed"], d["step"]) == (True, 8)
    d = confirm({"verdict": "unsure", "order": {"rows_ok": 0}, "text": text}, agree=0.991)
    assert (d["confirmed"], d["step"]) == (False, 10)
    d = confirm({"verdict": "unsure", "order": {"rows_ok": 2}, "text": text}, agree=0.991)
    assert (d["confirmed"], d["step"]) == (True, 8)
    for t in ({**text, "direction": "both ways"}, {**text, "ok": False}):
        assert confirm({"verdict": "unsure", "order": {"rows_ok": 0}, "text": t})["step"] == 7
    assert json.dumps(d)


def test_a_bilingual_header_cell_may_match_one_language():
    rows = [("Name الاسم", "City", "Job")] + TEXT[1:]
    printed = [("الاسم", "City", "Job")] + TEXT[1:]
    assert check(table(rows), page(printed))["verdict"] == "verified"
    body = [TEXT[0], ("Ali علي", "Riyadh", "Teacher")] + TEXT[2:]
    printed = [TEXT[0], ("علي", "Riyadh", "Teacher")] + TEXT[2:]
    assert check(table(body), page(printed))["verdict"] != "verified"
