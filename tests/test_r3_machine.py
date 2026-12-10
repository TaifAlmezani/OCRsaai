"""Structure rule r3v2 and machine-confirmed tables (T's decisions of 10 Dec 2026) on small hand-made tables and a
batch built in a temp folder: the page check (pagecheck.py) on synthetic pages, the column order check, the
PaddleOCR-VL answer parser and its cut answers, every branch of the rule (r3_confirm.py), the red flags of decide.py,
T's review queue across batches (r3_queue.py), the review page's machine and draft jobs, and the export and checker
of machine-confirmed rows."""
import asyncio
import json
import sys

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ocrsaai.tables import (cellboxes, common, decide, grid, pagecheck, pocrvl, r3_check, r3_confirm, r3_export,
                            r3_repair, r3_reread,
                            r3_queue, r3_review)
from ocrsaai.tables.db import DB

H = 20
COLS = [(100, 260), (260, 400), (400, 540)]
ROWS = [(40, 80), (80, 120), (120, 160), (160, 200)]


def cell(r, c, text="", rs=1, cs=1, th=False, **kw):
    return {"r": r, "c": c, "rs": rs, "cs": cs, "th": th, "text": text, **kw}


def word(text, x0, x1, y0, h=H):
    return {"text": text, "x0": x0, "x1": x1, "top": y0, "bottom": y0 + h}


def centred(text, x0, x1, y0, y1, w=60):
    xc, yc = (x0 + x1) / 2, (y0 + y1) / 2
    return word(text, xc - w / 2, xc + w / 2, yc - H / 2)


def table():
    """Region (2 header rows) | Population over Men and Women; two body rows. Left to right."""
    return {"dir": "ltr", "cells": [
        cell(0, 0, "Region", rs=2, th=True), cell(0, 1, "Population", cs=2, th=True),
        cell(1, 1, "Men", th=True), cell(1, 2, "Women", th=True),
        cell(2, 0, "Riyadh"), cell(2, 1, "1,250"), cell(2, 2, "3,500"),
        cell(3, 0, "Jeddah"), cell(3, 1, "1,300"), cell(3, 2, "3,700")]}


def page(region_rule=False, population_rule=False, drop=()):
    """Words and rules of table() as printed: a rule around every cell, none inside a merged cell unless asked."""
    words = [centred("Region", *COLS[0], ROWS[0][0], ROWS[1][1]), centred("Population", COLS[1][0], COLS[2][1], *ROWS[0]),
             centred("Men", *COLS[1], *ROWS[1]), centred("Women", *COLS[2], *ROWS[1])]
    for r, (name, a, b) in enumerate((("Riyadh", "1,250", "3,500"), ("Jeddah", "1,300", "3,700")), 2):
        words += [centred(name, *COLS[0], *ROWS[r]), centred(a, *COLS[1], *ROWS[r]), centred(b, *COLS[2], *ROWS[r])]
    words = [w for w in words if w["text"] not in drop]
    x0, x1, y0, y1 = COLS[0][0], COLS[-1][1], ROWS[0][0], ROWS[-1][1]
    h = [(y0, x0, x1), (y1, x0, x1), (ROWS[2][0], x0, x1), (ROWS[3][0], x0, x1),
         (ROWS[1][0], COLS[1][0] if not region_rule else x0, x1)]
    v = [(x0, y0, y1), (x1, y0, y1), (COLS[1][0], y0, y1),
         (COLS[2][0], ROWS[1][0] if not population_rule else y0, y1)]
    return {"words": words, "page_words": [], "h_rules": h, "v_rules": v}


NUMBERS = {"ran": True, "counts": {"number_cells": 4, "match": 4}, "layout": {}}


def test_page_check_verifies_a_ruled_table_with_merged_header_cells():
    out = pagecheck.check(table(), page(), (640, 240), NUMBERS)
    assert out["verdict"] == "verified", out
    assert out["spans"] == {"n": 2, "rules": 2, "text": 0, "none": 0, "cut": 0}


def test_page_check_contradictions():
    g = table()
    g["cells"] = [c for c in g["cells"] if c["text"] != "Women"]
    assert pagecheck.check(g, page(), (640, 240), NUMBERS)["contra"][0].startswith("width")
    ev = page(region_rule=True)
    ev["words"] = [w for w in ev["words"] if w["text"] != "Region"] + [word("Admin", 150, 210, 50),
                                                                         word("region", 150, 210, 90)]
    g = table()
    g["cells"][0]["text"] = "Admin region"
    out = pagecheck.check(g, ev, (640, 240), NUMBERS)
    assert out["verdict"] == "contradicted" and any(x.startswith("span_cut: r0 c0") for x in out["contra"]), out
    ev = page(population_rule=True)
    ev["words"] = [w for w in ev["words"] if w["text"] != "Population"] + [word("Total", 300, 360, 50),
                                                                             word("population", 440, 500, 50)]
    out = pagecheck.check(table(), ev, (640, 240), NUMBERS)
    assert out["verdict"] == "contradicted" and any(x.startswith("span_cut: r0 c1") for x in out["contra"]), out
    out = pagecheck.check(table(), page(population_rule=True), (640, 240), NUMBERS)
    assert out["verdict"] == "unsure" and "span_empty_part: r0 c1" in out["soft"]


def test_page_check_rule_through_a_header_cell_with_words_on_both_sides():
    g = table()
    g["cells"][0]["text"] = "Administrative region"
    ev = page()
    ev["words"] = [w for w in ev["words"] if w["text"] != "Region"] + [
        word("Administrative", 130, 230, 48), word("region", 150, 210, 92)]
    ev["h_rules"].append((ROWS[1][0], COLS[0][0], COLS[0][1]))
    out = pagecheck.check(g, ev, (640, 240), NUMBERS)
    assert out["verdict"] == "contradicted" and any("r0 c0" in x for x in out["contra"]), out


def test_title_block_inside_the_frame_is_left_out_of_the_page_check():
    ev = page()
    x0, x1 = COLS[0][0], COLS[-1][1]
    title = [centred("MONETARY", x0, x1, 5, 35)]
    framed = dict(ev, words=title + ev["words"], h_rules=ev["h_rules"] + [(2, x0, x1)])
    out = pagecheck.without_title(framed, table())
    assert out["title_cut"] == ROWS[0][0] and [w["text"] for w in out["words"]] == [w["text"] for w in ev["words"]]
    assert all(p >= ROWS[0][0] - 1 for p, _, _ in out["h_rules"])
    assert "title_cut" not in pagecheck.without_title(ev, table())
    back = [dict(w, text=w["text"][::-1]) for w in ev["words"]]
    assert "title_cut" not in pagecheck.without_title(dict(ev, words=back), table())
    header_above_rule = dict(ev, h_rules=ev["h_rules"] + [(ROWS[1][1], x0, x1)])
    assert "title_cut" not in pagecheck.without_title(header_above_rule, table())


def test_page_check_unsure_and_no_evidence():
    assert pagecheck.check(table(), page(), (640, 240), None)["why"] == "no number check"
    bad = {**NUMBERS, "layout": {"missing": [{"after": 1, "rows": ["9 9"]}]}}
    out = pagecheck.check(table(), page(), (640, 240), bad)
    assert out["verdict"] == "unsure" and "pdf_rows: missing 1" in out["soft"][0]
    assert pagecheck.check(table(), {**page(), "words": []}, (640, 240), NUMBERS)["verdict"] == "no_evidence"


def test_page_check_holes():
    g = table()
    for c in g["cells"]:
        if c["r"] >= 2:
            c["text"] = ""
    out = pagecheck.check(g, page(), (640, 240), NUMBERS)
    assert out["verdict"] == "contradicted" and out["contra"][-1].startswith("holes: 6")


def test_visible_rules_drops_a_rule_under_a_filled_area(tmp_path):
    img = np.full((200, 300, 3), 255, np.uint8)
    img[49:52, 20:280] = 0
    img[100:180, 20:280] = 90
    path = tmp_path / "crop.png"
    cv2.imwrite(str(path), img)
    ev = {"h_rules": [(50.0, 20.0, 280.0), (140.0, 20.0, 280.0)], "v_rules": []}
    out = pagecheck.visible_rules(ev, str(path))
    assert [round(p) for p, _, _ in out["h_rules"]] == [50]


def test_text_owners_tie_a_word_cluster_to_the_column_whose_words_it_has():
    """Batch 1, GASTAT 890fc9c2687f page 191: the "sex" column's words (ذكور, إناث; the text layer stores them in
    visual order) went to the name column next to it; a cluster made of one column's cell words now belongs to it."""
    g = grid.from_cells({"dir": "rtl", "cells": [
        cell(0, 0, "طفيله", rs=2), cell(0, 1, "ذكور"), cell(0, 2, "12"), cell(1, 1, "إناث"), cell(1, 2, "21"),
        cell(2, 0, "المجموع"), cell(2, 1, "كلاهما"), cell(2, 2, "33")]})
    split = [{"words": [word("12", 0, 1, 0)]}, {"words": [word("ذكور"[::-1], 0, 1, 0), word("إناث"[::-1], 0, 1, 0)]},
             {"words": [word("المجموع"[::-1], 0, 1, 0)]}, {"words": [word("كلام", 0, 1, 0)]}]
    owner = [{0}, set(), set(), set()]
    cellboxes.text_owners(g, [0, 1, 2], split, owner, True)
    assert owner == [{0}, {1}, {2}, set()]


def test_column_order_finds_a_reversed_row():
    g = {"dir": "ltr", "cells": [cell(0, 0, "2021"), cell(0, 1, "1,250"), cell(0, 2, "3,500"), cell(0, 3, "4,750"),
                                 cell(1, 0, "2022"), cell(1, 1, "3,700"), cell(1, 2, "1,300"), cell(1, 3, "5,000"),
                                 cell(2, 0, "2023"), cell(2, 1, "7"), cell(2, 2, "8"), cell(2, 3, "9")]}
    words = [word(t, x, x + 40, y) for y, row in ((10, ("2021", "1,250", "3,500", "4,750")),
                                                  (40, ("2022", "1,300", "3,700", "5,000")),
                                                  (70, ("2023", "7", "8", "9")))
             for x, t in zip((10, 60, 110, 160), row)]
    words = [w for w in words if not (w["top"] == 40 and w["text"] == "5,000")]
    words.append(word("5,000", 10, 50, 40))
    out = pagecheck.column_order(g, words)
    assert out == {"rows_ok": 1, "rows_reversed": 1, "rows_unknown": 0, "reversed": [1]}
    assert pagecheck.column_order({**g, "dir": "rtl"}, words)["rows_reversed"] == 1


def test_otsl_grid_and_cut_answers(tmp_path, monkeypatch):
    g = pocrvl.otsl_grid("<fcel>Region<fcel>Population<lcel><nl><ucel><fcel>Men<fcel>Women<nl>"
                         "<fcel>Riyadh<fcel>1<fcel>2<nl>")
    assert (g["n_rows"], g["n_cols"]) == (3, 3) and not g["problems"]
    assert {(c["r"], c["c"], c["rs"], c["cs"]) for c in g["cells"] if c["rs"] > 1 or c["cs"] > 1} == \
        {(0, 0, 2, 1), (0, 1, 1, 2)}
    assert grid.structure_agree(g, grid.from_cells({**table(), "cells": table()["cells"][:7]})) == 1.0
    db = DB(tmp_path / "t.db")
    crop = tmp_path / "c.png"
    cv2.imwrite(str(crop), np.full((10, 10, 3), 255, np.uint8))
    db.add_table("a", "P", 0, [0, 0, 1, 1], str(crop), 1.0)
    db.add_table("b", "P", 1, [0, 0, 1, 1], str(crop), 1.0)

    class Client:
        def __init__(self, finish):
            self.finish = finish

        async def post(self, url, json=None):
            class R:
                def raise_for_status(self):
                    pass

                def json(s):
                    return {"choices": [{"message": {"content": "<fcel>a<fcel>b<nl>"}, "finish_reason": self.finish}]}
            return R()

    for tid, finish in (("a", "stop"), ("b", "length")):
        asyncio.run(pocrvl.read_one(Client(finish), asyncio.Semaphore(1), db, db.table(tid)))
    assert db.get("a", "pocrvl")["ok"] and db.get("a", "pocrvl")["data"]["grid"]["n_cols"] == 2
    assert not db.get("b", "pocrvl")["ok"] and db.get("b", "pocrvl")["error"] == "length"


def confirm(gem=None, s=None, page=None, pocrvl=None, page_dir="ltr", **src):
    t = {"k": 0}
    rec = {"direction_hint": page_dir}
    src = {"gemini": grid.from_cells(gem if gem is not None else table()) if gem is not False else None, **src}
    s = {"support": ["gemini", "pdfgrid"], "flags": [], "agree": {}} if s is None else s
    return r3_confirm.rule(t, rec, src, s, page, pocrvl)


ORDER_OK = {"rows_ok": 2, "rows_reversed": 0, "rows_unknown": 0}


def pvl(g, ok=True, error=None):
    return {"ok": ok, "error": error, "data": {"grid": g} if ok else None}


def test_rule_sends_to_a_person_when_gemini_s_grid_cannot_be_used():
    assert confirm(gem=False)["step"] == 1
    bad = {**table(), "cells": [c for c in table()["cells"] if (c["r"], c["c"]) != (3, 2)]}
    d = confirm(gem=bad, page={"verdict": "verified", "order": ORDER_OK})
    assert (d["confirmed"], d["step"], d["why"]) == (False, 2, "a row of Gemini's grid does not add up")
    d = confirm(s={"support": ["tsr", "qwen"], "flags": []}, page={"verdict": "verified", "order": ORDER_OK})
    assert (d["confirmed"], d["why"]) == (False, "the vote chose another grid than Gemini's")


def test_rule_page_check_and_column_order_come_first():
    d = confirm(page={"verdict": "contradicted", "contra": ["span_cut: r0 c1"], "order": ORDER_OK},
                s={"support": ["gemini"], "flags": [], "agree": {"pdfgrid~gemini": 1.0}})
    assert (d["confirmed"], d["step"]) == (False, 3) and "span_cut" in d["why"]
    d = confirm(page={"verdict": "verified", "order": {**ORDER_OK, "rows_reversed": 1}})
    assert (d["confirmed"], d["step"]) == (False, 4)
    d = confirm(page={"verdict": "verified", "order": ORDER_OK})
    assert (d["confirmed"], d["step"]) == (True, 6)
    assert d["checks"] == ["page check: verified", "column order: 2 rows in order"]
    d = confirm(page={"verdict": "verified", "order": {"rows_ok": 0}})
    assert (d["confirmed"], d["checks"]) == (True, ["page check: verified"])


def test_rule_direction_disagreement_needs_a_verified_page_check():
    rtl = {**table(), "dir": "rtl"}
    d = confirm(gem=rtl, page={"verdict": "unsure", "order": ORDER_OK},
                s={"support": ["gemini"], "flags": ["direction: Gemini says rtl, page check says ltr"],
                   "agree": {"pdfgrid~gemini": 1.0}})
    assert (d["confirmed"], d["step"]) == (False, 5) and d["why"].startswith("direction: Gemini says rtl")
    d = confirm(gem=rtl, page={"verdict": "verified", "order": ORDER_OK},
                s={"support": ["gemini"], "flags": ["direction: Gemini says rtl, page check says ltr"]})
    assert (d["confirmed"], d["step"]) == (True, 6)


def test_rule_second_sources_need_a_tested_column_order():
    s = {"support": ["gemini"], "flags": [], "agree": {"pdfgrid~gemini": 1.0}}
    d = confirm(s=s, page={"verdict": "unsure", "order": {"rows_ok": 0, "rows_unknown": 2}})
    assert (d["confirmed"], d["step"]) == (False, 7)
    assert confirm(s=s, page=None)["step"] == 7
    d = confirm(s=s, page={"verdict": "unsure", "order": ORDER_OK})
    assert (d["confirmed"], d["step"], d["checks"][0]) == (True, 8, "PDF grid agrees (1.0)")
    low = {"support": ["gemini"], "flags": [], "agree": {"pdfgrid~gemini": 0.9}}
    d = confirm(s=low, page={"verdict": "no_evidence", "order": ORDER_OK}, pocrvl=pvl(grid.from_cells(table())))
    assert (d["confirmed"], d["step"], d["checks"][0]) == (True, 9, "PaddleOCR-VL agrees (1.0)")
    d = confirm(s=low, page={"verdict": "unsure", "order": ORDER_OK}, pocrvl=pvl(None, False, "length"))
    assert (d["confirmed"], d["step"], d["pocrvl"]) == (False, 10, "length")
    assert confirm(s=low, page={"verdict": "unsure", "order": ORDER_OK})["pocrvl"] == "not run"
    other = grid.from_cells({"dir": "ltr", "cells": [cell(r, c, "x") for r in range(4) for c in range(3)]})
    d = confirm(s=low, page={"verdict": "unsure", "order": ORDER_OK}, pocrvl=pvl(other))
    assert (d["confirmed"], d["step"]) == (False, 10) and d["pocrvl"] < 0.95


def test_rule_mirrors_paddleocr_vl_for_a_right_to_left_table():
    rtl = grid.from_cells({**table(), "dir": "rtl"})
    s = {"support": ["gemini"], "flags": [], "agree": {}}
    d = confirm(gem={**table(), "dir": "rtl"}, page_dir="rtl", s=s, page={"verdict": "unsure", "order": ORDER_OK},
                pocrvl=pvl(grid.mirror(rtl)))
    assert (d["confirmed"], d["step"]) == (True, 9)


def blockers_db(tmp_path):
    db = DB(tmp_path / "t.db")
    db.add_table("a", "P", 0, [0, 0, 1, 1], "", 1.0)
    db.put("a", "gemini", True, {"finish": "stop"})
    return db


def test_machine_blockers_each_red_flag(tmp_path):
    db = blockers_db(tmp_path)
    g = grid.from_cells(table())
    t = db.table("a")
    assert decide.machine_blockers(db, t, g, [{"kind": "gemini_only", "note": "3 cells"},
                                               {"kind": "structure", "note": "structure: sources disagree"}]) == []
    flags = [{"kind": "digits", "r": 2, "c": 1}, {"kind": "total", "r": 3}, {"kind": "digits", "r": 3, "c": 1},
             {"kind": "structure", "note": "rows: the PDF text has 1 number row that the label does not have"}]
    assert decide.machine_blockers(db, t, g, flags) == [
        "2 cells whose digits differ from the PDF number", "1 totals that do not add up",
        "PDF row check: rows: the PDF text has 1 number row that the label does not have"]
    db.put("a", "gemini", True, {"retry": "char_loop", "finish": "length"})
    assert decide.machine_blockers(db, t, g, []) == ["Gemini was read again after a character loop",
                                                    "Gemini's answer was cut at the token cap"]
    db.put("a", "gemini", False, None, error="not_table")
    assert decide.machine_blockers(db, t, g, []) == ["Gemini answered not a table"]
    db.put("a", "gemini", True, {})
    marked = grid.from_cells({**table(), "cells": [cell(**{**c, "text": "[غير مقروء]"}) if (c["r"], c["c"]) == (3, 2)
                                                    else c for c in table()["cells"]]})
    assert decide.machine_blockers(db, t, marked, []) == ["a cell is marked unreadable"]
    db.set_table("a", final={**g, "edited_by": "A"})
    assert decide.machine_blockers(db, db.table("a"), g, []) == ["edited in the review page by A"]


def test_machine_of_needs_the_structure_rule_and_no_red_flag(tmp_path):
    db = blockers_db(tmp_path)
    g = grid.from_cells(table())
    t = db.table("a")
    m = decide.machine_of(db, t, g, [])
    assert (m["confirmed"], m["why"]) == (False, "the structure rule did not run")
    db.put("a", "confirm", True, {"confirmed": True, "why": "page check verified", "checks": ["page check: verified"]})
    m = decide.machine_of(db, t, g, [])
    assert (m["confirmed"], m["checks"], m["blockers"]) == (True, ["page check: verified"], [])
    m = decide.machine_of(db, t, g, [{"kind": "total", "r": 3}])
    assert (m["confirmed"], m["structure_confirmed"]) == (False, True)
    db.put("a", "confirm", True, {"confirmed": False, "why": "no second source agrees", "checks": []})
    assert not decide.machine_of(db, t, g, [])["confirmed"]


def qt(batch, tid, page, status="needs_review", person=False, source="gastat", split="train", dir="rtl",
       spans=False, cells=10, checks=("page check: verified",), why=None, blockers=(), repaired=False):
    confirmed = status == "machine_confirmed" or (person and why is None)
    machine = {"confirmed": confirmed, "structure_confirmed": confirmed or (why is None and bool(blockers)),
               "checks": list(checks) if confirmed else [], "why": why or "page check verified",
               "blockers": list(blockers), "repaired": repaired}
    return {"batch": batch, "id": tid, "page": page, "status": status, "person": person, "source": source,
            "split": split, "dir": dir, "spans": spans, "header_rows": 2 if spans else 1, "totals": False,
            "cells": cells, "merged": 2 if spans else 0, "to_look": 0, "scan": False, "turned": False,
            "reread": False, "final": None, "machine": machine, "decided": {"machine": machine}, "inventory": {},
            "queue": None, "usd": 0.02}


def test_upper_bound():
    assert r3_queue.upper(0, 12) == pytest.approx(0.221, abs=0.002)
    assert r3_queue.upper(1, 20) == pytest.approx(0.216, abs=0.002)
    assert (r3_queue.upper(0, 0), r3_queue.upper(3, 3)) == (None, 1.0)


def test_plan_covers_every_case_once_before_a_second_page():
    tables = [qt("b1", "d_t0", "D", status="reviewed", person=True, why="direction: Gemini says ltr"),
              qt("b1", "a_t0", "A", status="machine_confirmed"),
              qt("b2", "b_t0", "B", status="machine_confirmed", source="sama", dir="ltr", spans=True,
                 checks=("PDF grid agrees (1.0)",)),
              qt("b1", "c_t0", "C", why="direction: Gemini says ltr, page check says rtl"),
              qt("b1", "e_t0", "E", status="machine_confirmed", cells=40),
              qt("b1", "s_t0", "S", status="skipped")]
    pl = r3_queue.plan(tables, budget=4, reserved={"r3c1": 1})
    assert pl["done"] == [("b1", "D")]
    assert [(p, k) for p, k, _ in pl["queue"]] == [(None, None), (("b2", "B"), "audit"), (("b1", "E"), "audit")]
    assert pl["queue"][0][2] == "reserved for r3c1 (not labelled yet)"
    assert pl["queue"][1][2] == ("first for: confirmed by PDF grid, direction ltr, shape merged cells, "
                                 "shape several header rows, source sama")
    pl = r3_queue.plan(tables, budget=6, reserved={})
    assert [p for p, _, _ in pl["queue"]] == [("b2", "B"), ("b1", "E"), ("b1", "A"), ("b1", "C")]
    assert pl["queue"][1][2] == "first for: confirmed by page check"
    assert pl["queue"][2][1:] == ("audit", "page 2 for: confirmed by page check")
    assert pl["queue"][3][1:] == ("review", "page 2 for: not confirmed: structure: direction")
    assert r3_queue.plan(tables, budget=1)["queue"] == []
    assert r3_queue.plan(tables, budget=4, reserved={"b1": 1})["queue"][0][0] == ("b1", "E")
    rep = r3_queue.report(tables, pl, {"b1": 7871})
    assert "| 1 | audit | b2 | B |" in rep and "http://127.0.0.1:7871/?page=E" in rep


def test_reason_and_outcome():
    t = qt("b", "x", "P", why="column order: 3 rows in mirrored column order")
    assert r3_queue.reason(t) == "structure: column order" and r3_queue.outcome(t, False) == \
        "marked for a Gemini re-read"
    assert r3_queue.outcome(t, True) == "on T's pages"
    t["reread"] = True
    assert r3_queue.outcome(t, False) == "left out: re-read, still not confirmed"
    t = qt("b", "x", "P", blockers=["12 totals that do not add up"])
    assert r3_queue.reason(t) == "red flag: totals that do not add up"
    assert r3_queue.outcome(t, False) == "left out: red flag: totals that do not add up"
    t = qt("b", "x", "P", status="machine_confirmed", repaired=True,
           checks=("page check: verified", "repaired: column order (3 rows)"))
    assert r3_queue.outcome(t, False) == "machine-confirmed after a free repair"
    assert r3_queue.check_kind(t["machine"]) == "repair: column order"


USERS = {"A": "pa"}


def rtl_grid(n=0):
    return {"dir": "rtl", "cells": [cell(0, 0, "المنطقة", th=True), cell(0, 1, "السكان", th=True),
                                    cell(1, 0, "الرياض"), cell(1, 1, f"1,25{n}"), cell(2, 0, "جدة"),
                                    cell(2, 1, f"1,30{n}")]}


def stem(side, prefix):
    return next(f"{prefix}{i}" for i in range(400) if r3_export.draw(f"gastat:{prefix}{i}") == side)


@pytest.fixture
def mbatch(tmp_path, monkeypatch):
    """Batch "bm": page M (eval) holds a machine-confirmed table, M2 (train) another, W1 and W2 (train) one table
    each waiting for a person."""
    data = tmp_path / "data"
    for mod in (common, r3_export):
        monkeypatch.setattr(mod, "DATA", data)
    monkeypatch.setattr(common, "HOST_DATA", data)
    monkeypatch.setattr(r3_export, "SPLITS", data / "tables" / "r3" / "splits.json")
    monkeypatch.setattr(r3_export, "MANIFEST", data / "none.jsonl")
    monkeypatch.setattr(r3_export, "PEOPLE", data / "people.yaml")
    monkeypatch.setenv("REVIEW_USERS", "A:pa")
    monkeypatch.setattr(r3_queue, "settings", lambda: {"batches": ["bm"], "budget_pages": 30})
    (data / "tables" / "r3").mkdir(parents=True)
    (data / "people.yaml").write_text("A: L01\n")
    db = DB(common.batch_dir("bm") / "tables.db")
    machine = {"confirmed": True, "checks": ["page check: verified", "column order: 2 rows in order"]}
    pdf_rows = {"ran": True, "counts": {"number_cells": 2, "match": 2}}
    pages = {"M": (stem("eval", "m_"), "machine_confirmed"), "M2": (stem("train", "n_"), "machine_confirmed"),
             "W1": (stem("train", "w_"), "needs_review"), "W2": (stem("train", "x_"), "needs_review")}
    for k, (pid, (s, status)) in enumerate(pages.items()):
        img = data / f"{pid}.png"
        cv2.imwrite(str(img), np.random.default_rng(k).integers(0, 255, (100, 200, 3), dtype=np.uint8))
        db.add_page({"id": pid, "source": "gastat", "pdf": str(data / f"{s}.pdf"), "page": 1}, "ok", image=str(img),
                    size=[200, 100])
        tid = f"{pid}_t0"
        db.add_table(tid, pid, 0, [10 + k, 10, 150, 80], "", 1.0)
        db.put(tid, "decided", True, {"grid": rtl_grid(k), "dir": "rtl", "clean": False, "pdf_rows": pdf_rows,
                                      **({"machine": machine} if status == "machine_confirmed" else {})})
        db.set_table(tid, status=status)
    db.c.close()
    return data


def set_batch(data, **r3e):
    (data / "tables" / "bm" / "config.yaml").write_text(json.dumps({"r3_export": r3e}))


def export(data, tmp_path, name="out"):
    out = tmp_path / name
    m = r3_export.main(["--batches", "bm", "--out", str(out), "--people", str(data / "people.yaml")])
    rows = {json.loads(x)["id"]: json.loads(x) for x in (out / "r3_tables.jsonl").read_text().splitlines()}
    return out, m, rows


def check(out, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["r3_check", str(out)])
    with pytest.raises(SystemExit) as e:
        r3_check.main()
    return e.value.code, (out / "check_report.md").read_text()


def test_review_page_machine_and_draft_jobs(mbatch):
    c = TestClient(r3_review.make_app("bm"))
    c.auth = ("A", "pa")
    q = c.get("/api/queue").json()
    assert (q["machine"], q["draft"], q["queue"]) == (2, 0, False)
    assert {p["id"]: p["first"] for p in q["pages"]} == {"M": 0, "M2": 0, "W1": 1, "W2": 1}
    assert c.get("/api/page/M").json()["tables"][0]["job"] == "machine"
    r3_queue.main(["--batches", "bm", "--budget", "2", "--write", "--people", str(mbatch / "people.yaml"),
                   "--list", str(mbatch / "t_pages.md")])
    q = c.get("/api/queue").json()
    assert (q["machine"], q["draft"], q["queue"]) == (1, 1, True)
    first = [p["id"] for p in q["pages"] if p["first"]]
    assert first[0] == "M" and len(first) == 2 and [p["rank"] for p in q["pages"]][:2] == [1, 2]
    t = c.get("/api/page/M").json()["tables"][0]
    assert t["job"] == "first" and t["queue"]["kind"] == "audit" and t["machine"]["confirmed"]
    assert t["queue"]["why"].startswith("first for: ")
    draft = next(p["id"] for p in q["pages"] if p["draft"])
    assert c.get(f"/api/page/{draft}").json()["tables"][0]["job"] == "draft"
    r = c.post("/api/table/M_t0", json={"action": "accept", "grid": rtl_grid(0), "dir_confirmed": True})
    assert r.status_code == 200 and r.json()["status"] == "reviewed"
    r3_queue.main(["--batches", "bm", "--budget", "2", "--write", "--people", str(mbatch / "people.yaml"),
                   "--list", str(mbatch / "t_pages.md")])
    db = DB(common.batch_dir("bm") / "tables.db")
    assert db.get("M_t0", "queue")["data"]["kind"] == "audit"
    tables = r3_queue.load("bm", common.batch_dir("bm") / "tables.db", {"A": "L01"})
    a = r3_queue.audit_result(tables)
    assert (a["audit_tables"], a["saved"], a["unchanged"], a["changed"]) == (1, 1, 1, 0)
    assert a["per_case"]["confirmed by page check"] == {"saved": 1, "changed": 0, "upper_95": 0.95,
                                                        "trust": "no change found"}
    assert "W1" in (mbatch / "t_pages.md").read_text()


def test_export_and_check_of_machine_confirmed_rows(mbatch, tmp_path, monkeypatch):
    out, m, rows = export(mbatch, tmp_path, "off")
    assert rows == {} and "machine" not in (out / "export_report.md").read_text().lower().split("left out")[0]
    set_batch(mbatch, machine_confirmed=True)
    out, m, rows = export(mbatch, tmp_path, "on")
    assert sorted(rows) == ["R3_M2_t0", "R3_M_t0"] and m["machine"] == {"eval": 1, "train": 1}
    row = rows["R3_M_t0"]
    assert (row["split"], row["label_method"], row["labeller"], row["checked_by"]) == \
        ("eval", "model+machine_check", "machine", None)
    assert row["machine_checks"] == ["page check: verified", "column order: 2 rows in order",
                                     "PDF numbers: 2 of 2 number cells match the text layer"]
    code, rep = check(out, monkeypatch)
    assert code == 0, rep
    assert "## Who checked the rows" in rep and "model+machine_check" in rep
    bad = {**row, "machine_checks": []}
    assert any("machine_checks" in e for e in r3_check.check_row(bad, out)[0])
    set_batch(mbatch, machine_confirmed=True, machine_eval=False)
    _, _, rows = export(mbatch, tmp_path, "no_eval")
    assert sorted(rows) == ["R3_M2_t0"]
    set_batch(mbatch, machine_confirmed=True)
    db = DB(common.batch_dir("bm") / "tables.db")
    db.set_table("M2_t0", final={**rtl_grid(), "edited_by": "A", "edited_ts": 1.0})
    db.c.close()
    _, _, rows = export(mbatch, tmp_path, "edited")
    assert sorted(rows) == ["R3_M_t0"]


def test_collect_counts_machine_confirmed_rows_apart(mbatch):
    from ocrsaai.tables import r3_collect
    set_batch(mbatch, machine_confirmed=True)
    m = r3_collect.main(["--batches", "bm", "--out", str(mbatch / "coll")])
    s = m["per_batch"]["bm"]
    assert s["counts"]["machine-confirmed"] == 2 and s["in_final"] == 2 and s["machine_in_final"] == 2
    draft = {json.loads(x)["id"]: json.loads(x) for x in open(mbatch / "coll" / "draft" / "r3_draft.jsonl")}
    assert draft["R3_M_t0"]["label_method"] == "model+machine_check" and draft["R3_M_t0"]["machine_confirmed"]
    assert draft["R3_W1_t0"]["label_method"] == "model" and "machine_confirmed" not in draft["R3_W1_t0"]
    assert m["final"]["check_exit"] == 0
    assert "| bm | 4 |" in (mbatch / "coll" / "MANIFEST.md").read_text()


def year_rows():
    """Left to right, label first; row 2 written by Gemini in mirrored order (label at the end), row 3 with two
    numbers swapped."""
    g = grid.from_cells({"dir": "ltr", "cells": [
        cell(0, 0, "Quarter", th=True), cell(0, 1, "Total", th=True), cell(0, 2, "Men", th=True),
        cell(0, 3, "Women", th=True),
        cell(1, 0, "Q1 2024"), cell(1, 1, "4,750"), cell(1, 2, "3,500"), cell(1, 3, "1,250"),
        cell(2, 0, "1,300"), cell(2, 1, "3,700"), cell(2, 2, "5,000"), cell(2, 3, "Q2 2024"),
        cell(3, 0, "Q3 2024"), cell(3, 1, "5,100"), cell(3, 2, "1,400"), cell(3, 3, "3,700")]})
    xs = [40, 140, 240, 340]
    words = []
    for r, row in enumerate((("Q1", "4,750", "3,500", "1,250"), ("Q2", "5,000", "3,700", "1,300"),
                             ("Q3", "5,100", "3,700", "1,400")), 1):
        y = 40 * r
        words += [word(row[0], 10, 30, y), word("2024", 32, 60, y)]
        words += [word(v, x + 50, x + 90, y) for v, x in zip(row[1:], xs[1:])]
    return g, words


def test_repair_column_order_mirrors_a_whole_row_and_reorders_numbers():
    g, words = year_rows()
    order = pagecheck.column_order(g, words)
    assert order["reversed"] == [2] and order["rows_unknown"] == 1
    fixed, done, notes = r3_repair.column_order(g, [2, 3], words)
    row = {c["c"]: c["text"] for c in fixed["cells"] if c["r"] == 2}
    assert row == {0: "Q2 2024", 1: "5,000", 2: "3,700", 3: "1,300"}
    assert {c["c"]: c["text"] for c in fixed["cells"] if c["r"] == 3} == {0: "Q3 2024", 1: "5,100", 2: "3,700",
                                                                          3: "1,400"}
    assert done == [2, 3] and notes == []
    assert pagecheck.column_order(fixed, words)["rows_reversed"] == 0
    g2 = json.loads(json.dumps(g))
    next(c for c in g2["cells"] if (c["r"], c["c"]) == (3, 2))["text"] = "1,401"
    _, done, notes = r3_repair.column_order(g2, [3], words)
    assert done == [] and notes == ["row 3: 1 of 3 numbers not found once in the printed line"]


def test_repair_rows_extends_the_header_cell_that_lacks_its_span():
    t = table()
    t["cells"][0] = cell(0, 0, "Region", th=True)
    cands = r3_repair.span_candidates(grid.from_cells(t))
    slots = [{(c["text"], c["r"], c["c"], c["rs"], c["cs"]) for c in g["cells"]} for g in cands]
    assert len(cands) == 4 and all(not g["problems"] for g in cands)
    assert ("", 1, 0, 1, 1) in slots[0] and ("Region", 0, 0, 2, 1) in slots[1]
    assert {("Riyadh", 1, 0, 2, 1), ("Men", 1, 0, 1, 2)} <= set().union(*slots[2:])
    assert r3_repair.span_candidates(grid.from_cells(table())) == []
    slid = grid.from_cells({"dir": "rtl", "cells": [cell(0, 0, "Country", th=True), cell(0, 1, "2015", th=True),
                                                    cell(0, 2, "2016", th=True)] +
                            [cell(r, c, f"{r}{c}") for r in (1, 2) for c in range(4)]})
    shifted = r3_repair.span_candidates(slid)[-1]
    assert {(c["c"], c["text"]) for c in shifted["cells"] if c["r"] == 0} == {(0, ""), (1, "Country"), (2, "2015"),
                                                                              (3, "2016")}


def test_rule_on_a_repaired_grid():
    s = {"support": ["tsr", "qwen"], "flags": [], "agree": {}}
    pdf = grid.from_cells(table())
    t, rec = {"k": 0}, {"direction_hint": "ltr"}
    src = {"gemini": grid.from_cells(table()), "pdfgrid": pdf}
    d = r3_confirm.rule(t, rec, src, s, {"verdict": "unsure", "order": ORDER_OK}, None,
                        repaired=grid.from_cells(table()))
    assert (d["confirmed"], d["step"], d["checks"][0]) == (True, 8, "PDF grid agrees (1.0)")
    turned = {"support": ["gemini"], "flags": ["direction: Gemini says rtl, page check says ltr"], "agree": {}}
    as_rtl = {**grid.mirror(grid.from_cells(table())), "dir": "rtl"}
    src = {"gemini": json.loads(json.dumps(as_rtl))}
    page = {"verdict": "unsure", "order": ORDER_OK}
    assert r3_confirm.rule(t, rec, src, turned, page, pvl(grid.from_cells(table())))["step"] == 5
    src = {"gemini": json.loads(json.dumps(as_rtl))}
    d = r3_confirm.rule(t, rec, src, turned, page, pvl(grid.from_cells(table())), page_direction=True)
    assert (d["confirmed"], d["step"]) == (True, 9)


def test_decide_uses_a_confirmed_repair(tmp_path):
    db = blockers_db(tmp_path)
    g = grid.from_cells(table())
    db.put("a", "structure", True, {"grid": g, "support": ["gemini", "pdfgrid"],
                                    "flags": ["direction: Gemini says rtl, page check says ltr", "rows: x"]})
    db.put("a", "confirm", True, {"confirmed": False, "why": "direction: Gemini says rtl", "checks": []})
    assert decide.repaired(db, db.table("a")) is None
    db.put("a", "repair", True, {"grid": g, "kinds": ["column order (2 rows)"],
                                 "confirm": {"confirmed": True, "why": "page check verified",
                                             "checks": ["page check: verified"]}})
    rep = decide.repaired(db, db.table("a"))
    assert decide.confirmed_grid(db, db.table("a")) == (rep["grid"], True)
    s = decide.repaired_structure(db, db.table("a"), rep["grid"])
    assert (s["support"], s["local_readings"], s["flags"]) == (["gemini"], False, ["rows: x"])
    m = decide.machine_of(db, db.table("a"), g, [])
    assert m["confirmed"] and m["repaired"]
    assert m["checks"] == ["page check: verified", "repaired: column order (2 rows)"]
    db.put("a", "repair", False, {"grid": g, "kinds": ["rows"], "confirm": {"confirmed": False, "why": "x"}})
    assert decide.repaired(db, db.table("a")) is None and not decide.machine_of(db, db.table("a"), g, [])["confirmed"]


def test_reread_plan_hint_and_caps(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA", tmp_path)
    db = DB(common.batch_dir("rb") / "tables.db")
    crop = tmp_path / "c.png"
    cv2.imwrite(str(crop), np.full((10, 10, 3), 255, np.uint8))
    rows = {"a": ("needs_review", {"confirmed": False, "structure_confirmed": False,
                                   "why": "column order: 2 rows in mirrored column order", "blockers": []}),
            "b": ("needs_review", {"confirmed": False, "structure_confirmed": True, "why": "page check verified",
                                   "blockers": ["3 totals that do not add up"]}),
            "c": ("machine_confirmed", {"confirmed": True}),
            "d": ("needs_review", {"confirmed": False, "structure_confirmed": True, "why": "page check verified",
                                   "blockers": ["2 cells whose digits differ from the PDF number"]})}
    for k, (tid, (status, m)) in enumerate(rows.items()):
        db.add_table(tid, "P", k, [0, 0, 1, 1], str(crop), 1.0)
        db.put(tid, "decided", True, {"grid": grid.from_cells(table()), "machine": m,
                                      "flags": [{"kind": "digits", "r": 2, "c": 1}] if tid == "d" else []})
        db.put(tid, "gemini", True, {}, usd=0.04)
        db.set_table(tid, status=status)
    db.put("a", "pdfgrid", True, grid.from_cells(table()))
    db.put("d", "queue", True, {"rank": 1})
    db.c.close()
    out = r3_reread.main(["rb"])
    assert [x["id"] for x in out["todo"]] == ["a"] and out["usd"] == 0.04
    assert out["todo"][0]["hint"] == ["The table reads left to right: its first column is at the left.",
                                      "The printed table has 4 rows and 3 columns.",
                                      "Every row is written in the same column order as the header row."]
    assert out["left"] == {"red flags a second read does not change": 1, "on T's pages": 1}
    with pytest.raises(SystemExit):
        r3_reread.main(["rb", "--run"])
    db = DB(common.batch_dir("rb") / "tables.db")
    d = json.loads(json.dumps(db.get("d", "decided")["data"]))
    assert r3_reread.hint(db, db.table("d"), d)[-1] == "Read the digits again in rows 3 (counted from the top)."

    class Caller:
        cfg = {"model": "m", "max_tokens": 100, "min_tokens": 100, "tokens_per_cell": 1, "tokens_base": 1}

        async def ask(self, text, url, max_tokens):
            assert text.endswith("\n- one")
            return {"text": "<table><tr><td>a</td></tr></table>", "finish": "stop", "usd": 0.05, "usage": {}}

    text = r3_reread.prompt("r3d", "ltr", out["todo"][0]["hint"])
    assert "laid out left to right" in text and "The table reads " not in text
    asyncio.run(r3_reread.read_one(Caller(), db, db.table("a"), "r3", ["one"]))
    r = db.get("a", "gemini_reread")
    assert r["ok"] and r["data"]["hint"] == ["one"] and r["usd"] == 0.05 and db.get("a", "gemini")["ok"]


def test_decide_delivers_the_grid_the_rule_confirmed(tmp_path):
    """r3p1 ummalqura 4613 p17: the structure step carried the PDF grid's shape (two body rows merged, agreement
    0.958); the rule confirmed Gemini's grid, which is what goes out."""
    db = blockers_db(tmp_path)
    gem = grid.from_cells(table())
    merged = grid.from_cells({**table(), "cells": [c for c in table()["cells"] if (c["r"], c["c"]) != (3, 2)]})
    next(c for c in merged["cells"] if (c["r"], c["c"]) == (2, 2))["rs"] = 2
    db.put("a", "structure", True, {"grid": merged, "support": ["pdfgrid", "gemini"], "flags": []})
    d = r3_confirm.rule({"k": 0}, {"direction_hint": "ltr"}, {"gemini": json.loads(json.dumps(gem))},
                        {"support": ["pdfgrid", "gemini"], "flags": []}, {"verdict": "verified", "order": {}}, None)
    db.put("a", "confirm", True, d)
    g, is_repair = decide.confirmed_grid(db, db.table("a"))
    assert not is_repair and grid.structure_agree(g, gem) == 1.0
    assert decide.repaired_structure(db, db.table("a"), g, False)["local_readings"] is False
    db.put("a", "structure", True, {"grid": gem, "support": ["pdfgrid", "gemini"], "flags": []})
    assert decide.confirmed_grid(db, db.table("a")) is None


def test_totals_do_not_block_when_every_number_is_the_pdf_number(tmp_path):
    db = blockers_db(tmp_path)
    g = grid.from_cells(table())
    t = db.table("a")
    flags = [{"kind": "total", "r": 3}]
    assert decide.machine_blockers(db, t, g, flags) == ["1 totals that do not add up"]
    printed = json.loads(json.dumps(g))
    for c in printed["cells"]:
        if decide.NUMERIC.match(c.get("text") or "") and any(ch.isdigit() for ch in c["text"]):
            c["pdf_row"] = {"verdict": "match"}
    assert decide.numbers_as_printed(printed)
    assert decide.machine_blockers(db, t, printed, flags) == []
    one = json.loads(json.dumps(printed))
    nums = [c for c in one["cells"] if c.get("pdf_row")]
    nums[0]["pdf_row"] = {"verdict": "unmatched"}
    assert decide.machine_blockers(db, t, one, flags) == ["1 totals that do not add up"]
