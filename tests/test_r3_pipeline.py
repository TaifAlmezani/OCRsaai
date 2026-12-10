"""R3 machine steps on small batches built in a temp folder (no real batch, no network): Gemini answers of prompt r3
read with the R3 parser (whole and in bands), per-table direction hints in the structure vote, decide dropping
lines of cells whose text is not Gemini's and accepting nothing when every accept rule is off, crops with a page
image path and the inventory result, the R3 page pick, the mirror flag in the review page and the export, prompt r3d
(direction lines per hint, bands, re-reading some tables with the old answers kept) and the steps after Gemini run on
chosen tables only; prompts t1, t2 and r3 are checked against digests of the request bodies made before r3d existed."""
import asyncio
import json
import sys

import cv2
import numpy as np
import pytest
import yaml

from ocrsaai.tables import common, crops, decide, gemini, r3_export, r3_pick, r3_review, structure
from ocrsaai.tables.db import DB

R3_ANSWER = ('<table dir="ltr"><caption>جدول ١: السكان</caption><thead><tr><th>السنة</th><th>العدد<br>(ألف)</th></tr>'
             '</thead><tbody><tr><th>2021</th><td>1,250<br>تقديري</td></tr><tr><th>2022</th><td>980</td></tr></tbody></table>')


def cell(r, c, text="", th=False, **kw):
    return {"r": r, "c": c, "rs": 1, "cs": 1, "th": th, "text": text, **kw}


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setattr(common, "HOST_DATA", tmp_path)
    return tmp_path


def png(path, h=120, w=200):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((h, w, 3), 255, np.uint8)
    img[20:22, 10:190] = 0
    cv2.imwrite(str(path), img)
    return path


TABLES_YAML = yaml.safe_load(open(common.REPO / "tables.yaml"))
R3_CAP = {"max_tokens": 16000, "min_tokens": 2000, "tokens_per_cell": 40, "tokens_base": 1000, "char_loop_run": 40}


class FakeCaller:
    """Answers are strings (finish "stop", no cost) or dicts with text, finish and usd."""

    def __init__(self, answers, **cfg):
        self.answers, self.prompts, self.caps = list(answers), [], []
        self.cfg = {**TABLES_YAML["gemini"], "model": "m", "effort": "low", **cfg}

    async def ask(self, text, image_url, max_tokens=16000):
        self.prompts.append(text)
        self.caps.append(max_tokens)
        a = self.answers.pop(0)
        return {"finish": "stop", "usd": 0.0, "usage": {}, **({"text": a} if isinstance(a, str) else a)}


def test_gemini_r3_answer_keeps_lines_th_caption(data):
    g = gemini.parse(gemini.grid.extract_table(R3_ANSWER), "r3")
    assert g["dir"] == "ltr" and g["caption"] == "جدول ١: السكان" and not g["problems"]
    cells = {(c["r"], c["c"]): c for c in g["cells"]}
    assert cells[(0, 1)]["lines"] == ["العدد", "(ألف)"] and cells[(1, 0)]["th"] and not cells[(1, 1)]["th"]
    assert cells[(1, 1)]["lines"] == ["1,250", "تقديري"] and cells[(1, 1)]["text"] == "1,250 تقديري"
    old = gemini.parse(gemini.grid.extract_table(R3_ANSWER), "t2")
    assert "caption" not in old and not any("lines" in c for c in old["cells"])
    db = DB(data / "t.db")
    t = {"id": "x_t0", "crop": str(png(data / "crop.png"))}
    caller = FakeCaller([R3_ANSWER])
    asyncio.run(gemini.read_whole(caller, db, t, "r3"))
    r = db.get("x_t0", "gemini")
    assert r["ok"] and r["data"]["prompt"] == "r3" and r["data"]["grid"]["caption"] == "جدول ١: السكان"
    assert 'dir="ltr"' in caller.prompts[0] and "<caption>" in caller.prompts[0] and "<not_table/>" in caller.prompts[0]


def test_gemini_r3_bands_join_body_rows_and_keep_lines(data):
    db = DB(data / "t.db")
    t = {"id": "x_t0", "crop": str(png(data / "crop.png", h=200)), "box": "[0, 0, 200, 200]", "scale": 1.0,
         "rotation": 0}
    band2 = ('<table dir="ltr"><thead><tr><th>السنة</th><th>العدد</th></tr></thead><tbody>'
             '<tr><th>2023</th><td>1<br>2</td></tr><tr><th>2024</th><td>3</td></tr></tbody></table>')
    caller = FakeCaller([R3_ANSWER, band2])
    asyncio.run(gemini.read_banded(caller, db, t, "r3", 20))
    g = db.get("x_t0", "gemini")["data"]["grid"]
    assert g["n_rows"] == 5 and g["caption"] == "جدول ١: السكان" and not g["problems"]
    cells = {(c["r"], c["c"]): c for c in g["cells"]}
    assert cells[(3, 0)]["text"] == "2023" and cells[(3, 0)]["th"] and cells[(3, 1)]["lines"] == ["1", "2"]
    assert cells[(0, 1)]["lines"] == ["العدد", "(ألف)"]
    assert "Write no caption" in caller.prompts[1] and "all as <td>" not in caller.prompts[1]


def banded_table(data, n_rows=40, n_cols=5):
    db = DB(data / "t.db")
    t = {"id": "x_t0", "crop": str(png(data / "crop.png", h=400)), "box": "[0, 0, 200, 400]", "scale": 1.0,
         "rotation": 0}
    db.put("x_t0", "tsr", True, {"grid": plain_grid(n_rows, n_cols)})
    return db, t


def test_gemini_bands_use_the_token_cap_for_their_share(data):
    db, t = banded_table(data)
    band2 = R3_ANSWER.replace("2021", "2023").replace("2022", "2024")
    caller = FakeCaller([R3_ANSWER, band2], **R3_CAP)
    asyncio.run(gemini.read_banded(caller, db, t, "r3", 20))
    bands = db.get("x_t0", "gemini")["data"]["bands"]
    assert len(bands) == 2 and db.get("x_t0", "gemini")["ok"]
    want = [int(max(2000, 200 * (b - a) / 400 * 40 + 1000)) for a, b in bands]
    assert caller.caps == want and all(c < 16000 for c in caller.caps)
    db, t = banded_table(data)
    caller = FakeCaller([R3_ANSWER, band2])
    asyncio.run(gemini.read_banded(caller, db, t, "r3", 20))
    assert caller.caps == [16000, 16000]


def test_gemini_char_loop_in_a_band_is_stored_with_its_band(data):
    db, t = banded_table(data)
    caller = FakeCaller([{**GOOD_TATWEEL, "usd": 0.03}, LOOP], **R3_CAP)
    asyncio.run(gemini.read_banded(caller, db, t, "r3", 20))
    r = db.get("x_t0", "gemini")
    assert not r["ok"] and r["error"] == "char_loop" and r["data"]["band"] == 2 and r["data"]["char"] == "ـ"
    assert r["data"]["prompt"] == "r3" and r["data"]["banded"] and len(r["data"]["raw"]) == 4000
    assert r["usd"] == pytest.approx(0.23) and len(caller.prompts) == 2
    db, t = banded_table(data)
    caller = FakeCaller([LOOP], **R3_CAP)
    asyncio.run(gemini.read_banded(caller, db, t, "r3", 20))
    r = db.get("x_t0", "gemini")
    assert r["error"] == "char_loop" and r["data"]["band"] == 1 and len(caller.prompts) == 1
    db, t = banded_table(data)
    caller = FakeCaller([GOOD_TATWEEL, LOOP])
    asyncio.run(gemini.read_banded(caller, db, t, "r3", 20))
    r = db.get("x_t0", "gemini")
    assert r["error"] == "band 2: no_table" and "band" not in r["data"]


def test_gemini_run_does_not_call_again_after_a_band_char_loop(data, monkeypatch):
    db = DB(common.batch_dir("bl") / "tables.db")
    db.add_table("A", "P", 0, [0, 0, 200, 120], str(png(data / "A.png")), 1.0)
    db.put("A", "pdfgrid", True, plain_grid(40, 3))
    db.put("A", "gemini", False, {"raw": "x", "prompt": "r3", "banded": True, "band": 2, "char": "ـ", "run": 900},
           error="char_loop", usd=0.1)
    cfg = common.load_cfg("bl", save=False)
    cfg["gemini"].update(prompt_version="r3", reuse_prompt_versions=[], **R3_CAP)
    fake = FakeCaller([])
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setattr(gemini, "Caller", lambda client, sem, budget, g: fake)
    asyncio.run(gemini.run("bl", cfg, [], 0))
    assert fake.prompts == [] and db.get("A", "gemini")["data"]["band"] == 2


def test_report_names_new_how_values_and_flags(data):
    from ocrsaai.tables import report
    db = DB(common.batch_dir("br") / "tables.db")
    db.add_page({"id": "P", "source": "gastat", "pdf": "x.pdf", "page": 1}, "new", image="p.png", size=[30, 20])
    db.add_table("P_t0", "P", 0, [0, 0, 30, 20], "c.png", 1.0)
    g = {"cells": [cell(0, 0, "1", how="rule: nuqta matches the PDF row"), cell(0, 1, "2", how="gemini+pdf row")]}
    flags = [{"kind": "structure", "note": "columns: label rows 5-13 are written in mirrored column order"},
             {"kind": "structure", "note": "rows: the PDF text has 1 number row that the label does not have"},
             {"r": 0, "c": 1, "kind": "form", "note": "PDF prints 2", "choice": "2"}]
    db.put("P_t0", "decided", True, {"grid": g, "flags": flags,
                                      "pdf_rows": {"ran": False, "reason": "text layer is glyph codes (cid)"}})
    db.set_table("P_t0", status="needs_review", flags=flags)
    text = report.build("br")
    assert "vote or rule overturned: Nuqta matches the PDF number in its row (not shown as confirmed)" in text
    assert "blue: digits match the PDF in their row, printed form differs (PDF form offered)" in text
    assert "| label rows in mirrored column order (PDF row check) | 1 |" in text
    assert "| rows missing, extra or out of line against the PDF text (PDF row check) | 1 |" in text
    assert "| text layer is glyph codes (cid) | 1 |" in text


def plain_grid(n_rows, n_cols):
    return {"dir": None, "cells": [cell(r, c) for r in range(n_rows) for c in range(n_cols)], "n_rows": n_rows,
            "n_cols": n_cols, "problems": []}


def test_gemini_token_cap(data):
    db = DB(data / "t.db")
    t = {"id": "x_t0"}
    r3 = {**TABLES_YAML["gemini"], **R3_CAP}
    states = [
        (lambda: None, 16000),
        (lambda: db.put("x_t0", "tsr", True, {"grid": plain_grid(10, 5)}), 50 * 40 + 1000),
        (lambda: db.put("x_t0", "pdfgrid", True, plain_grid(10, 8)), 80 * 40 + 1000),
        (lambda: db.put("x_t0", "tsr", False, None, error="x"), 80 * 40 + 1000),
        (lambda: db.put("x_t0", "pdfgrid", True, plain_grid(2, 2)), 2000),
        (lambda: db.put("x_t0", "pdfgrid", True, plain_grid(30, 20)), 16000),
    ]
    for change, want in states:
        change()
        assert gemini.token_cap(db, t, r3) == want
        assert gemini.token_cap(db, t, TABLES_YAML["gemini"]) == 16000


def test_gemini_char_loop_detection():
    table = '<table dir="rtl"><tbody><tr><td>{}</td></tr></tbody></table>'
    assert gemini.char_loop(table.format("الجملـ" + "ـ" * 39), "stop", 40) == {"char": "ـ", "run": 40}
    assert gemini.char_loop(table.format("الجملـ" + "ـ" * 38), "stop", 40) is None
    assert gemini.char_loop(table.format("التوقيع " + "." * 45), "stop", 40) == {"char": ".", "run": 45}
    assert gemini.char_loop(table.format("-" * 60), "stop", 40) == {"char": "-", "run": 60}
    assert gemini.char_loop(table.format("1234567890" * 20 + " 1000000 ٣٣٣٣"), "stop", 40) is None
    assert gemini.char_loop('<table><tr><td>12</td><td>3', "length", 40) == {"char": "<", "run": 1}
    assert gemini.char_loop(table.format("12"), "length", 40) is None
    assert gemini.char_loop(table.format("ـ" * 500), "stop", 0) is None
    assert gemini.char_loop('<table><tr><td>12', "length", 0) is None


LOOP = {"text": '<table dir="rtl"><thead><tr><th>مـ' + "ـ" * 5000, "finish": "length", "usd": 0.2}
GOOD_TATWEEL = {"text": R3_ANSWER.replace("السنة", "الجملـة"), "usd": 0.05}


def test_gemini_char_loop_retry_ok(data):
    db = DB(data / "t.db")
    t = {"id": "x_t0", "crop": str(png(data / "crop.png"))}
    db.put("x_t0", "pdfgrid", True, plain_grid(5, 4))
    caller = FakeCaller([LOOP, GOOD_TATWEEL], **R3_CAP)
    asyncio.run(gemini.read_whole(caller, db, t, "r3"))
    r, first = db.get("x_t0", "gemini"), db.get("x_t0", "gemini_charloop")
    assert r["ok"] and r["data"]["retry"] == "char_loop" and r["usd"] == 0.05 and "الجملـة" in r["data"]["html"]
    assert not first["ok"] and first["error"] == "char_loop" and first["usd"] == 0.2
    assert first["data"]["char"] == "ـ" and first["data"]["run"] == 5001 and len(first["data"]["raw"]) == 4000
    assert "retry" not in first["data"] and first["data"]["max_tokens"] == 2000
    assert db.cost("gemini") == pytest.approx(0.25)
    assert caller.caps == [2000, 2000] and not caller.answers
    assert caller.prompts == [gemini.PROMPTS["r3"], gemini.PROMPTS["r3"] + gemini.RETRY_LINE]


def test_gemini_char_loop_retry_loops_again(data):
    db = DB(data / "t.db")
    t = {"id": "x_t0", "crop": str(png(data / "crop.png"))}
    dots = {"text": '<table dir="rtl"><tbody><tr><td>' + "." * 80 + "</td></tr></tbody></table>", "usd": 0.01}
    caller = FakeCaller([dots, {**LOOP, "usd": 0.15}], **R3_CAP)
    asyncio.run(gemini.read_whole(caller, db, t, "r3"))
    r, first = db.get("x_t0", "gemini"), db.get("x_t0", "gemini_charloop")
    assert not r["ok"] and r["error"] == "char_loop" and r["data"]["retry"] == "char_loop" and r["usd"] == 0.15
    assert r["data"]["char"] == "ـ" and len(r["data"]["raw"]) == 4000
    assert first["data"]["char"] == "." and first["data"]["run"] == 80 and first["usd"] == 0.01
    assert len(caller.prompts) == 2 and caller.caps == [16000, 16000]


def test_gemini_char_loop_off_keeps_no_table(data):
    db = DB(data / "t.db")
    t = {"id": "x_t0", "crop": str(png(data / "crop.png"))}
    db.put("x_t0", "pdfgrid", True, plain_grid(5, 4))
    caller = FakeCaller([LOOP])
    asyncio.run(gemini.read_whole(caller, db, t, "t2"))
    r = db.get("x_t0", "gemini")
    assert r["error"] == "no_table" and r["data"]["finish"] == "length" and db.get("x_t0", "gemini_charloop") is None
    assert caller.caps == [16000] and caller.prompts == [gemini.PROMPTS["t2"]]


def gemini_batch(data, monkeypatch, batch, answers, **gcfg):
    db = DB(common.batch_dir(batch) / "tables.db")
    for tid in "ABCD":
        db.add_table(tid, "P", 0, [0, 0, 200, 120], str(png(data / f"{tid}.png")), 1.0)
    cut = {"raw": '<table dir="rtl"><thead><tr><th>جمـ' + "ـ" * 3990, "finish": "length", "prompt": "r3",
           "model": "m", "effort": "low", "usage": {"completion_tokens": 15996}}
    db.put("A", "gemini", False, cut, error="no_table", usd=0.195, seconds=300)
    db.put("B", "gemini_charloop", False, {**cut, "char": "ـ", "run": 3990}, error="char_loop", usd=0.19)
    db.put("B", "gemini", False, {**cut, "retry": "char_loop", "char": "ـ", "run": 3990}, error="char_loop", usd=0.06)
    db.put("C", "gemini", True, {"html": R3_ANSWER, "grid": {}, "prompt": "r3"}, usd=0.02)
    db.put("D", "gemini_charloop", False, {**cut, "char": "ـ", "run": 3990}, error="char_loop", usd=0.18)
    db.put("D", "gemini", False, {"retry": "char_loop"}, error="budget_stop")
    cfg = common.load_cfg(batch, save=False)
    cfg["gemini"].update(prompt_version="r3", reuse_prompt_versions=[], **gcfg)
    fake = FakeCaller(answers)
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setattr(gemini, "Caller", lambda client, sem, budget, g: setattr(fake, "cfg", g) or fake)
    asyncio.run(gemini.run(batch, cfg, [], 0))
    return db, fake


def test_gemini_rerun_retries_stored_cut_answers(data, monkeypatch):
    db, fake = gemini_batch(data, monkeypatch, "bg", [GOOD_TATWEEL, GOOD_TATWEEL], **R3_CAP)
    assert fake.prompts == [gemini.PROMPTS["r3"] + gemini.RETRY_LINE] * 2 and not fake.answers
    for tid in "AD":
        r = db.get(tid, "gemini")
        assert r["ok"] and r["data"]["retry"] == "char_loop" and r["usd"] == 0.05
    first = db.get("A", "gemini_charloop")
    assert first["usd"] == 0.195 and first["seconds"] == 300 and first["data"]["finish"] == "length"
    assert first["data"]["char"] == "ـ" and first["data"]["run"] == 3991 and first["data"]["raw"].startswith("<table")
    assert db.get("B", "gemini")["error"] == "char_loop" and db.get("B", "gemini")["usd"] == 0.06
    assert db.cost("gemini") == pytest.approx(0.195 + 0.19 + 0.06 + 0.02 + 0.18 + 2 * 0.05)


def test_gemini_rerun_with_char_loop_off_reads_whole_as_before(data, monkeypatch):
    db, fake = gemini_batch(data, monkeypatch, "bo", [R3_ANSWER] * 2)
    assert fake.prompts == [gemini.PROMPTS["r3"]] * 2 and fake.caps == [16000] * 2 and not fake.answers
    assert all(db.get(tid, "gemini")["ok"] and "retry" not in db.get(tid, "gemini")["data"] for tid in "AD")
    assert db.get("A", "gemini_charloop") is None and db.get("B", "gemini")["error"] == "char_loop"


@pytest.mark.parametrize("data_kw,flagged", [
    ({"retry": "char_loop", "html": "<table><tr><th>الجملـة</th></tr></table>"}, True),
    ({"retry": "char_loop", "html": "<table><tr><th>الجملة</th></tr></table>"}, False),
    ({"html": "<table><tr><th>الجملـة</th></tr></table>"}, False),
])
def test_structure_tatweel_flag_after_retry(data, monkeypatch, data_kw, flagged):
    db = DB(common.batch_dir("bt") / "tables.db")
    db.add_page({"id": "P", "source": "gastat", "pdf": "x.pdf", "page": 1, "table_dirs": {"0": "rtl"}}, "new",
                image="p.png", size=[30, 20])
    db.add_table("P_t0", "P", 0, [0, 0, 30, 20], "c.png", 1.0)
    db.put("P_t0", "pdfgrid", True, pdf_grid(rtl=True))
    db.put("P_t0", "gemini", True, {"grid": gem_grid("rtl"), "prompt": "r3", **data_kw})
    db.put("P_t0", "qwen", False, None, error="x")
    monkeypatch.setattr(sys, "argv", ["structure", "bt"])
    structure.main()
    flags = db.get("P_t0", "structure")["data"]["flags"]
    assert (structure.TATWEEL_FLAG in flags) == flagged
    assert (structure.TATWEEL_FLAG in json.loads(db.table("P_t0")["flags"])) == flagged


def pdf_grid(rtl):
    """Two rows, three columns, built the way pdfgrid stores it (logical order for its direction)."""
    cells = []
    for r in range(2):
        for x in range(3):
            c = 2 - x if rtl else x
            cells.append({"r": r, "c": c, "rs": 1, "cs": 1, "th": False, "text": "", "box": [x * 10, r * 10, x * 10 + 10, r * 10 + 10],
                          "digits": [str(10 * r + x)] if r else []})
    return {"dir": "rtl" if rtl else None, "cells": cells, "n_rows": 2, "n_cols": 3, "problems": []}


def gem_grid(dir_):
    """Gemini's grid of the same table; the leftmost column is the year column."""
    order = [0, 1, 2] if dir_ == "ltr" else [2, 1, 0]
    cells = [cell(0, order[x], f"h{x}", True) for x in range(3)]
    cells += [cell(1, order[x], str(10 + x), lines=None) for x in range(3)]
    cells[3]["th"] = True
    cells[1]["lines"], cells[1]["text"] = ["h", "1"], "h 1"
    return {"dir": dir_, "cells": cells, "n_rows": 2, "n_cols": 3, "problems": [], "caption": "عنوان"}


@pytest.mark.parametrize("own,gdir,want,flag", [
    ("ltr", "ltr", "ltr", None),
    ("rtl", "ltr", "rtl", "direction: Gemini says ltr, page check says rtl"),
    ("unsure", "ltr", "ltr", "direction: no layout signal, Gemini proposes ltr; confirm on the image"),
    ("unsure", "rtl", "rtl", "direction: no layout signal, Gemini proposes rtl; confirm on the image"),
])
def test_structure_per_table_hint(own, gdir, want, flag):
    rec = {"table_dirs": {"0": own}}
    src = {"pdfgrid": pdf_grid(rtl=own != "ltr"), "gemini": gem_grid(gdir), "tsr": gem_grid("ltr")}
    d = structure.decide({"k": 0}, rec, src, qwen_tried=True)
    assert d["status"] == "structured" and d["dir"] == want and d["grid"]["dir"] == want
    assert d["support"][:2] == ["pdfgrid", "gemini"], d
    assert (flag in d["flags"]) if flag else not [f for f in d["flags"] if f.startswith("direction")]
    g = d["grid"]
    first = {c["r"]: c for c in g["cells"] if c["c"] == 0}
    assert first[0]["text"] == ("h0" if want == "ltr" else "h2")
    assert first[1].get("box")[0] == (0 if want == "ltr" else 20)
    h1 = next(c for c in g["cells"] if c["text"] == "h 1")
    assert h1["lines"] == ["h", "1"] and g["caption"] == "عنوان"


def test_structure_without_table_hints_keeps_old_behaviour():
    src = {"pdfgrid": pdf_grid(rtl=True), "gemini": {**gem_grid("rtl"), "caption": None}}
    for c in src["gemini"]["cells"]:
        c.pop("lines", None)
    d = structure.decide({"k": 0}, {"direction_hint": None}, src, qwen_tried=True)
    assert d["dir"] == "rtl" and d["grid"]["dir"] == "rtl" and "caption" not in d["grid"]
    src = {"pdfgrid": pdf_grid(rtl=False), "gemini": gem_grid("ltr")}
    d = structure.decide({"k": 0}, {"direction_hint": "ltr"}, src, qwen_tried=True)
    assert d["dir"] == "ltr" and d["grid"]["dir"] is None


def test_structure_main_stores_pdfgrid_in_chosen_direction(data, monkeypatch):
    db = DB(common.batch_dir("bx") / "tables.db")
    db.add_page({"id": "P", "source": "gastat", "pdf": "x.pdf", "page": 1, "table_dirs": {"0": "unsure"}}, "new",
                image="p.png", size=[30, 20])
    db.add_table("P_t0", "P", 0, [0, 0, 30, 20], "c.png", 1.0)
    db.put("P_t0", "pdfgrid", True, pdf_grid(rtl=True))
    db.put("P_t0", "gemini", True, {"grid": gem_grid("ltr"), "prompt": "r3"})
    db.put("P_t0", "qwen", False, None, error="x")
    monkeypatch.setattr(sys, "argv", ["structure", "bx"])
    structure.main()
    s = db.get("P_t0", "structure")["data"]
    p = db.get("P_t0", "pdfgrid")["data"]
    assert s["dir"] == "ltr" and p["dir"] == "ltr"
    assert {(c["r"], c["c"]): c["digits"] for c in p["cells"]}[(1, 0)] == ["10"]
    structure.main()
    assert db.get("P_t0", "pdfgrid")["data"]["cells"] == p["cells"]


def decided(data, readings_a, readings_b, accept):
    db = DB(common.batch_dir("bd") / "tables.db")
    g = {"dir": "rtl", "caption": "عنوان", "box_agrees": True, "n_rows": 1, "n_cols": 2, "problems": [],
         "cells": [cell(0, 0, "a b", gemini="a b", lines=["a", "b"], box=[0, 0, 5, 5]),
                   cell(0, 1, "c d", gemini="c d", lines=["c", "d"], box=[5, 0, 10, 5])]}
    db.put("T_t0", "structure", True, {"grid": g, "support": ["pdfgrid", "gemini"], "dir": "rtl", "flags": []})
    db.put("T_t0", "cellsA", True, readings_a)
    db.put("T_t0", "cellsB", True, readings_b)
    vcfg = yaml.safe_load(open(common.REPO / "config.yaml"))["vote"]
    dcfg = {"local_only_confirm": True, "disagreement": "review", "accept": accept}
    return decide.decide_table(db, {"id": "T_t0"}, vcfg, dcfg)


def test_decide_drops_lines_of_cells_not_gemini_and_accepts_nothing(data):
    off = {"all_agree": False, "gemini_only_clean": False, "rule_settled": False}
    d = decided(data, {"0,0": "x", "0,1": "c d"}, {"0,0": "x", "0,1": "c d"}, off)
    cells = {c["c"]: c for c in d["grid"]["cells"]}
    assert cells[0]["text"] == "x" and "lines" not in cells[0]
    assert cells[1]["text"] == "c d" and cells[1]["lines"] == ["c", "d"] and d["grid"]["caption"] == "عنوان"
    d = decided(data, {"0,0": "a b", "0,1": "c d"}, {"0,0": "a b", "0,1": "c d"}, off)
    assert not d["flags"] and d["accept"] is None
    on = {"all_agree": True, "gemini_only_clean": True, "rule_settled": True}
    assert decided(data, {"0,0": "a b", "0,1": "c d"}, {"0,0": "a b", "0,1": "c d"}, on)["accept"] == \
        "all sources agree"


def test_crops_uses_page_image_and_stores_inventory(data, monkeypatch):
    img = png(data / "elsewhere" / "page.png", h=400, w=300)
    inv = {"styled": ["column_fill"], "stub_both": True, "bilingual": True}
    row = {"id": "gastat__x_p0001", "source": "gastat", "pdf": str(data / "x.pdf"), "page": 1, "scan": True,
           "layout_wh": [150, 200], "tables_layout": [[10, 10, 140, 90], [10, 110, 140, 190]], "image": str(img),
           "table_inventory": {"1": inv}}
    common.write_jsonl(common.batch_dir("bc") / "pages.jsonl", [row])
    monkeypatch.setattr(sys, "argv", ["crops", "bc"])
    crops.main()
    db = DB(common.batch_dir("bc") / "tables.db")
    assert db.page("gastat__x_p0001")["image"] == str(img)
    assert [t["id"] for t in db.tables()] == ["gastat__x_p0001_t0", "gastat__x_p0001_t1"]
    assert cv2.imread(db.table("gastat__x_p0001_t1")["crop"]).shape[:2] == (184, 284)
    assert db.get("gastat__x_p0001_t1", "inventory")["data"] == inv and db.get("gastat__x_p0001_t0", "inventory") is None


def inv_row(source, pdf, page, k, box, **kw):
    base = {"tid": f"{source}__{pdf}_p{page:04d}_t{k}", "source": source, "pdf": f"{source}/raw/{pdf}.pdf", "page": page,
            "page_id": None, "rotation": 0, "layout_wh": [100, 140], "k": k, "box": box, "chart_overlap": 0.0,
            "scan": False, "orient": "0", "grid": {"n_rows": 5, "n_cols": 4}, "n_body_lines": 4, "n_header_lines": 1,
            "dir_guess": "unsure", "dir_evidence": [], "style": ["header_fill"]}
    return {**base, **kw}


@pytest.fixture
def pool(data, monkeypatch):
    import pypdfium2 as pdfium
    mining = {s: data / "mining" / s for s in ("gastat", "ummalqura")}
    layouts = {s: [] for s in mining}
    pages = {s: [] for s in mining}
    for s, name, page, n_boxes, rendered in [("gastat", "a", 1, 1, True), ("gastat", "b", 1, 2, False),
                                             ("gastat", "c", 1, 1, True), ("gastat", "d", 1, 1, True),
                                             ("gastat", "e", 1, 1, True), ("ummalqura", "u", 1, 4, True),
                                             ("ummalqura", "v", 1, 1, True)]:
        pdf = data / s / "raw" / f"{name}.pdf"
        pdf.parent.mkdir(parents=True, exist_ok=True)
        doc = pdfium.PdfDocument.new()
        doc.new_page(100 * 72 / 200 * 4, 140 * 72 / 200 * 4)
        doc.save(str(pdf))
        layouts[s].append({"pdf": f"{s}/raw/{name}.pdf", "page": page, "w": 100, "h": 140, "rotation": 0,
                           "text_chars": 0, "boxes": []})
        if rendered:
            pid = f"{s}__{name}_p{page:04d}"
            png(mining[s] / "images" / f"{pid}.png", h=560, w=400)
            pages[s].append({"id": pid, "source": s, "pdf": str(pdf), "page": page, "scan": True, "page_url": f"u/{name}"})
    for s in mining:
        common.write_jsonl(mining[s] / "layout.jsonl", layouts[s])
        common.write_jsonl(mining[s] / "pages.jsonl", pages[s])
    years = ["year column on the left -> ltr", "script: arabic 60%, latin 40%"]
    inv = {"gastat": [
        inv_row("gastat", "a", 1, 0, [10, 10, 90, 60], dir_guess="ltr", dir_evidence=years),
        inv_row("gastat", "b", 1, 0, [10, 10, 90, 60], dir_guess="rtl", dir_evidence=["label column on the right -> rtl"],
                style=["column_fill"]),
        inv_row("gastat", "b", 1, 1, [10, 70, 90, 130], chart_overlap=0.9),
        inv_row("gastat", "c", 1, 0, [10, 10, 90, 60], dir_guess="ltr", dir_evidence=["label column on the left -> ltr"]),
        inv_row("gastat", "d", 1, 0, [10, 10, 90, 60], dir_guess="ltr", dir_evidence=years),
        inv_row("gastat", "e", 1, 0, [10, 10, 90, 60], dir_guess="ltr", dir_evidence=years, orient="90")],
        "ummalqura": [inv_row("ummalqura", "u", 1, k, [10, 10 + 30 * k, 90, 30 + 30 * k], scan=True) for k in range(4)] +
        [inv_row("ummalqura", "v", 1, 0, [10, 10, 90, 60], scan=True, orient=None, grid=None)]}
    out = data / "tables" / "r3" / "inventory"
    for s, rows in inv.items():
        out.mkdir(parents=True, exist_ok=True)
        common.write_jsonl(out / f"{s}.jsonl", rows)
    common.write_jsonl(common.batch_dir("batch1") / "pages.jsonl", [{"id": "gastat__d_p0001"}])
    monkeypatch.setattr(common, "SOURCES", mining)
    monkeypatch.setattr(r3_pick, "SOURCES", mining)
    monkeypatch.setattr(r3_pick, "OUT", out)
    monkeypatch.setattr(r3_pick, "DATA", data)
    monkeypatch.setattr(r3_pick, "PAGES", data / "tables" / "r3" / "pages")
    monkeypatch.setattr(r3_export, "MANIFEST", data / "gastat" / "manifest.jsonl")
    monkeypatch.setattr(r3_export, "SPLITS", data / "tables" / "r3" / "splits.json")
    (data / "gastat" / "manifest.jsonl").write_text(json.dumps({"file": "raw/b.pdf", "series": "S", "page_url": "u/b",
                                                                "title": "T"}) + "\n")
    common.load_pages.cache_clear()
    yield data
    common.load_pages.cache_clear()


def pick_cfg(**kw):
    cfg = common.load_cfg("rp", save=False)
    cfg["r3_pick"] = {"seed": 1, "kinds": [["ltr_years", "gastat", 2, "ltr_years"], ["rtl_styled_g", "gastat", 1, "rtl_styled"],
                                           ["scan", "ummalqura", 1, "scan"]], **kw}
    return cfg


def test_r3_pick_small_inventory(pool):
    rows = {r["id"]: r for r in r3_pick.pick("rp", pick_cfg())}
    assert set(rows) == {"gastat__a_p0001", "gastat__b_p0001", "ummalqura__v_p0001"}
    a, b = rows["gastat__a_p0001"], rows["gastat__b_p0001"]
    assert a["kind"] == "ltr_years" and a["table_dirs"] == {"0": "ltr"} and a["src"] == {"page_url": "u/a"}
    assert a["image"].endswith("mining/gastat/images/gastat__a_p0001.png") and a["dropped_boxes"] == []
    assert b["kind"] == "rtl_styled_g" and b["n_tables"] == 2 and b["table_dirs"] == {"0": "rtl", "1": "unsure"}
    assert b["tables_layout"] == [[10, 10, 90, 60], [10, 70, 90, 130]] and b["reason"] == "rtl_styled: table 0"
    assert b["image"] == str(pool / "tables" / "r3" / "pages" / "gastat__b_p0001.png")
    h, w = cv2.imread(b["image"]).shape[:2]
    assert abs(h - 560) <= 1 and abs(w - 400) <= 1
    assert b["src"] == {"page_url": "u/b", "title": "T"} and b["group_name"] == "S" and b["split"] in ("train", "eval")
    assert b["table_inventory"]["0"]["styled"] == ["column_fill"] and "tid" not in b["table_inventory"]["0"]
    assert b["table_dir_why"]["0"] == ["inventory guess rtl: label column on the right -> rtl"]
    assert not (pool / "tables" / "r3" / "splits.json").exists()
    rep = (common.batch_dir("rp") / "pick_report.md").read_text()
    assert "Kind ltr_years is 1 tables short and no other kind could take its places." in rep
    rows = {r["id"] for r in r3_pick.pick("rp", pick_cfg(skip_pages=["gastat__b_p0001"]))}
    assert rows == {"gastat__a_p0001", "ummalqura__v_p0001"}


def test_r3_pick_kind_options_and_cell_caps(pool):
    rows = r3_pick.pick("rp", pick_cfg(kinds=[["scan", "ummalqura", 4, "scan"]]))
    assert [r["id"] for r in rows] == ["ummalqura__v_p0001"]
    rows = r3_pick.pick("rp", pick_cfg(kinds=[["scan", "ummalqura", 5, "scan", {"max_tables_per_page": 4}]]))
    assert {r["id"]: r["n_tables"] for r in rows} == {"ummalqura__u_p0001": 4, "ummalqura__v_p0001": 1}
    rows = r3_pick.pick("rp", pick_cfg(kinds=[["scan", "ummalqura", 5, "scan", {"max_tables_per_page": 4,
                                                                               "max_cells": 200}]]))
    assert [r["id"] for r in rows] == ["ummalqura__u_p0001"]
    rows = r3_pick.pick("rp", pick_cfg(kinds=[["ltr_years", "gastat", 2, "ltr_years"]], max_cells=19))
    assert rows == []
    rows = r3_pick.pick("rp", pick_cfg(kinds=[["ltr_years", "gastat", 2, "ltr_years", {"max_cells": None}]],
                                       max_cells=19))
    assert [r["id"] for r in rows] == ["gastat__a_p0001"]
    rep = (common.batch_dir("rp") / "pick_report.md").read_text()
    assert "Cells per table (inventory rows x columns): all tables on the pages median 20, 90th percentile 20, max 20, " \
           "total 20 (0 without a known size)" in rep
    with pytest.raises(SystemExit):
        r3_pick.pick("rp", pick_cfg(kinds=[["scan", "ummalqura", 1, "scan", {"max_pages": 3}]]))


def test_r3_pick_extra_source(pool):
    import pypdfium2 as pdfium
    pdf = pool / "xs" / "raw" / "m.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument.new()
    doc.new_page(100 * 72 / 200 * 4, 140 * 72 / 200 * 4)
    doc.save(str(pdf))
    mdir = pool / "mining" / "xs"
    png(mdir / "images" / "xs__m_p0001.png", h=560, w=400)
    common.write_jsonl(mdir / "layout.jsonl", [{"pdf": "xs/raw/m.pdf", "page": 1, "w": 100, "h": 140, "rotation": 0,
                                                "text_chars": 0, "boxes": []}])
    common.write_jsonl(mdir / "pages.jsonl", [{"id": "xs__m_p0001", "source": "XS", "pdf": str(pdf), "page": 1,
                                               "scan": False, "page_url": "u/m", "notice": "with permission"}])
    common.write_jsonl(pool / "tables" / "r3" / "inventory" / "xs.jsonl",
                       [inv_row("xs", "m", 1, 0, [10, 10, 90, 60], dir_guess="ltr",
                                dir_evidence=["year column on the left -> ltr"])])
    kinds = [["ltr_x", "xs", 1, "ltr_years"]]
    assert r3_pick.pick("rp", pick_cfg(kinds=kinds)) == []
    rows = r3_pick.pick("rp", pick_cfg(kinds=kinds, sources=["xs"]))
    assert [r["id"] for r in rows] == ["xs__m_p0001"]
    r = rows[0]
    assert r["source"] == "xs" and r["table_dirs"] == {"0": "ltr"} and r["group"] == "xs:m"
    assert r["src"] == {"page_url": "u/m", "notice": "with permission"}
    assert r["image"].endswith("mining/xs/images/xs__m_p0001.png")


def test_r3_pick_listed_tables_and_pool_without_pages(pool, monkeypatch):
    import pypdfium2 as pdfium
    pdf = pool / "jr" / "raw" / "1999" / "A1999001.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument.new()
    doc.new_page(100 * 72 / 200 * 4, 140 * 72 / 200 * 4)
    doc.save(str(pdf))
    (pool / "mining" / "joradp").mkdir(parents=True)
    common.write_jsonl(pool / "mining" / "joradp" / "layout.jsonl", [
        {"pdf": "jr/raw/1999/A1999001.pdf", "page": 1, "w": 100, "h": 140, "rotation": 0, "text_chars": 0, "boxes": []}])
    common.write_jsonl(pool / "tables" / "r3" / "inventory" / "joradp.jsonl", [
        {**inv_row("joradp", "A1999001", 1, k, [10, 10 + 60 * k, 90, 60 + 60 * k], dir_guess="rtl"),
         "pdf": "jr/raw/1999/A1999001.pdf", "tid": f"joradp__A1999001_p0001_t{k}"} for k in range(2)])
    tags = pool / "jr" / "manifest.json"
    tags.write_text(json.dumps({"issues": {"A1999001": {"year": 1999, "issue": 1, "url": "u/A1999001"}}}))
    monkeypatch.setattr(r3_pick, "TAG_FILES", {"joradp": tags})
    kinds = [["shape_a", "joradp", 9, "listed", {"tables": ["joradp__A1999001_p0001_t1"]}]]
    rows = r3_pick.pick("rp", pick_cfg(kinds=kinds, sources=["joradp"]))
    assert [r["id"] for r in rows] == ["joradp__A1999001_p0001"]
    r = rows[0]
    assert r["reason"] == "listed: table 1" and r["n_tables"] == 2 and r["group"] == "joradp:A1999001"
    assert r["src"]["source_url"] == "u/A1999001" and r["src"]["issue"] == 1 and r["src"]["usage"] == "open"
    assert r["image"] == str(pool / "tables" / "r3" / "pages" / "joradp__A1999001_p0001.png")
    assert r["table_dirs"] == {"0": "rtl", "1": "rtl"}
    kinds = [["shape_a", "joradp", 9, "listed", {"tables": ["joradp__A1999001_p0001_t1"], "dir": "ltr"}]]
    r = r3_pick.pick("rp", pick_cfg(kinds=kinds, sources=["joradp"]))[0]
    assert r["table_dirs"] == {"0": "rtl", "1": "ltr"}
    assert r["table_dir_why"]["1"][0] == "set by a person for the listed table (kind option dir): ltr"
    assert r["table_dir_why"]["0"] == r3_pick.hint(r["table_inventory"]["0"])[1]
    for bad in (["shape_a", "joradp", 9, "listed", {"tables": ["joradp__A1999001_p0001_t1"], "dir": "up"}],
                ["shape_a", "joradp", 9, "rtl_spans", {"dir": "ltr"}]):
        with pytest.raises(SystemExit):
            r3_pick.pick("rp", pick_cfg(kinds=[bad], sources=["joradp"]))
    assert r3_pick.pick("rp", pick_cfg(kinds=[["shape_a", "joradp", 9, "listed", {"tables": ["joradp__x_t0"]}]],
                                       sources=["joradp"])) == []
    with pytest.raises(SystemExit):
        r3_pick.pick("rp", pick_cfg(kinds=[["shape_a", "joradp", 9, "listed"]], sources=["joradp"]))


def test_r3_pick_cells_and_preference():
    r = inv_row("gastat", "a", 1, 0, [0, 0, 1, 1])
    assert r3_pick.cells(r) == 20 and r3_pick.cells({**r, "n_body_lines": 30}) == 124
    assert r3_pick.cells({**r, "grid": None}) is None
    kc = {"prefer_cells": [20, 150]}
    assert r3_pick.preferred([r], [0], kc) and not r3_pick.preferred([{**r, "n_body_lines": 40}], [0], kc)
    assert r3_pick.preferred([{**r, "n_body_lines": 40}], [1], kc) and r3_pick.preferred([r], [0], {"prefer_cells": None})


def test_r3_pick_new_filters_and_serial_sources():
    serial = {"dir_guess": "ltr", "dir_evidence": ["index column (numbers or codes going up) on the left -> ltr"]}
    assert r3_pick.hint({**serial, "source": "gastat"})[0] == "ltr"
    h = r3_pick.hint({**serial, "source": "gastat"}, ["ummalqura"])
    assert h[0] == "unsure" and h[2] is None and "not used for this source" in h[1][0]
    assert r3_pick.hint({**serial, "source": "ummalqura"}, ["ummalqura"])[0] == "ltr"
    years = {"dir_guess": "ltr", "dir_evidence": ["year column on the left -> ltr"], "source": "gastat"}
    assert r3_pick.hint(years, ["ummalqura"])[0] == "ltr"
    rtl = ("rtl", [], None)
    f = r3_pick.FILTERS
    assert f["rtl_totals"]({"totals_row": True}, rtl) and not f["rtl_totals"]({"totals_row": None}, rtl)
    assert not f["rtl_totals"]({"totals_row": True}, ("unsure", [], None))
    plain = {"stub_right": True, "stub_left": False, "has_spans": False, "multi_header": False}
    assert f["rtl_rowheader_plain"](plain, rtl)
    assert not f["rtl_rowheader_plain"]({**plain, "stub_left": True}, rtl)
    assert not f["rtl_rowheader_plain"]({**plain, "multi_header": True}, rtl)
    assert not f["rtl_rowheader_plain"]({**plain, "stub_right": None}, rtl)


def test_r3_pick_hint_rules():
    assert r3_pick.hint({"dir_guess": "ltr", "dir_evidence": ["label column on the left -> ltr"]})[0] == "unsure"
    assert r3_pick.hint({"dir_guess": "ltr", "dir_evidence": ["serial column (header م/No.) on the left -> ltr"]})[2] == \
        "serial"
    assert r3_pick.hint({"dir_guess": "unsure", "dir_evidence": []}) == ("unsure", ["inventory: no signal"], None)


def review_batch(data, monkeypatch, inv):
    monkeypatch.setattr(r3_export, "DATA", data)
    monkeypatch.setattr(r3_export, "SPLITS", data / "tables" / "r3" / "splits.json")
    monkeypatch.setattr(r3_export, "MANIFEST", data / "none.jsonl")
    monkeypatch.setattr(r3_export, "PEOPLE", data / "people.yaml")
    (data / "people.yaml").write_text("A: L01\n")
    reg = data / "tables" / "r3" / "splits.json"
    reg.parent.mkdir(parents=True, exist_ok=True)
    reg.write_text(json.dumps({"seed": 20261206, "groups": {"ummalqura:T": {"split": "train"}}}))
    db = DB(common.batch_dir("bm") / "tables.db")
    img = png(data / "page.png")
    db.add_page({"id": "T", "source": "ummalqura", "pdf": "/x/T.pdf", "page": 1, "table_dirs": {"0": "unsure"},
                 "table_dir_why": {"0": ["label columns on both sides (mirror layout)"]}}, "new", image=str(img),
                size=[200, 120])
    db.add_table("T_t0", "T", 0, [0, 0, 100, 60], str(img), 1.0)
    g = {"dir": "rtl", "cells": [cell(0, 0, "الاسم", True), cell(0, 1, "Name", True), cell(1, 0, "١"), cell(1, 1, "1")]}
    db.put("T_t0", "decided", True, {"grid": g, "flags": [], "dir": "rtl"})
    if inv:
        db.put("T_t0", "inventory", True, inv)
    db.set_table("T_t0", status="needs_review")
    return db, g


def test_review_mirror_flag_and_export(data, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    db, g = review_batch(data, monkeypatch, {"stub_both": True, "bilingual": True, "styled": ["column_fill"]})
    c = TestClient(r3_review.make_app("bm", no_login=True, reviewer="A"))
    t = c.get("/api/page/T").json()["tables"][0]
    assert t["grid"]["mirror"] is True and t["grid"]["styled"] == ["coloured_column"]
    assert t["dir_hint"] == "unsure" and t["dir_why"] == ["label columns on both sides (mirror layout)"]
    r = c.post("/api/table/T_t0", json={"action": "accept", "grid": {**t["grid"], "mirror": "yes"}, "dir_confirmed": True})
    assert r.status_code == 200, r.text
    assert json.loads(db.table("T_t0")["final"])["mirror"] is True
    out = tmp_path / "export"
    monkeypatch.setattr(sys, "argv", ["r3_export", "--batches", "bm", "--out", str(out), "--people", str(data / "people.yaml")])
    r3_export.main()
    row = json.loads((out / "r3_tables.jsonl").read_text().splitlines()[0])
    assert row["mirror_layout"] is True and row["labeller"] == "L01"
    assert c.get("/api/page/T").json()["tables"][0]["grid"]["mirror"] is True


def test_export_person_is_a_name_in_the_people_file():
    people = {"T": "L01"}
    assert r3_export.why_out({"status": "reviewed"}, {"by": "T"}, people) is None
    assert r3_export.why_out({"status": "reviewed"}, {"by": "model (rule)"}, people) == \
        "saved by a name not in the people file (model (rule))"
    assert r3_export.why_out({"status": "reviewed"}, {"by": "auto: all agree"}, people) == \
        "saved by a name not in the people file (auto: all agree)"
    assert r3_export.why_out({"status": "reviewed"}, {}, people) == "not finished (status reviewed)"
    assert r3_export.why_out({"status": "auto_ok"}, {"by": "T"}, people) == "accepted by a rule"


def test_review_mirror_default_false_and_check_edit(data, monkeypatch):
    from fastapi.testclient import TestClient
    db, g = review_batch(data, monkeypatch, None)
    c = TestClient(r3_review.make_app("bm", no_login=True, reviewer="A"))
    t = c.get("/api/page/T").json()["tables"][0]
    assert t["grid"]["mirror"] is False and t["grid"]["styled"] == []
    old = {**g, "mirror": False}
    assert r3_review.check_edits(old, {**g, "mirror": True}) == \
        [{"r": None, "c": None, "field": "mirror", "old": False, "new": True}]


def test_content_key_rules():
    nums = ["1,250", "3.5", "980", "12", "7", "44", "(5)", "2021"]
    k = r3_pick.content_key([{"text": t} for t in nums + ["السكان"]])
    assert k["key"].startswith("n8:") and k["n_tokens"] == 8
    back = r3_pick.content_key([{"text": t[::-1].translate(str.maketrans("()", ")("))} for t in reversed(nums)])
    assert back["key"] == k["key"]
    assert r3_pick.content_key([{"text": t} for t in nums[:-1] + ["2022"]])["key"] != k["key"]
    few = r3_pick.content_key([{"text": "12"}, {"text": "إعلان " * 10}])
    assert few["key"].startswith("n1a50l0:") and few["ar"] == 50
    assert r3_pick.content_key([{"text": "12"}, {"text": "نص"}])["key"] is None


def keyed(pool, rows):
    out = pool / "tables" / "r3" / "inventory" / "content_keys.jsonl"
    common.write_jsonl(out, [{"source": "gastat", "pdf": f"gastat/raw/{n}.pdf", "page": 1, "k": k, "box": box,
                              "key": key, "n_tokens": 9, "ar": 0, "lat": 0, "why": "", "rows": nums}
                             for n, k, box, key, *more in rows for nums in [more[0] if more else []]])


def series(first_year, years, seed=0, changed=()):
    """Number rows of a price time series: year and 13 prices between 2.00 and 9.99, the same prices for the same
    year whatever the first year; rows in changed get other prices."""
    import random
    out = []
    for y in range(first_year, first_year + years):
        rng = random.Random(f"{seed}:{y}:{y in changed}")
        out.append([str(y)] + [f"{rng.uniform(2, 9.99):.2f}" for _ in range(13)])
    return r3_pick.number_rows(out)


def test_near_repeat_measure():
    a = r3_pick.number_pairs(series(2009, 14))
    near = r3_pick.Near(0.4)
    near.add(a, "a", "train")
    shifted = r3_pick.number_pairs(series(2011, 14, changed={2022}))
    assert near.match(shifted)[0][:2][1] == "a" and 0.7 < near.match(shifted)[0][0] < 0.9
    half = r3_pick.number_pairs(series(2016, 14))
    assert 0.4 <= near.match(half)[0][0] < 0.6
    back = r3_pick.number_pairs(r3_pick.number_rows([[t[::-1] for t in reversed(r)] for r in series(2009, 14)]))
    assert back == a
    other = series(2009, 14, seed=1)
    assert near.match(r3_pick.number_pairs(other)) == []
    assert len({t for r in other for t in r} & {t for r in series(2009, 14) for t in r}) > 20
    small = r3_pick.Near(0.4)
    serial = r3_pick.number_rows([[str(i), "500"] for i in range(1, 10)])
    small.add(r3_pick.number_pairs(serial), "s", "train")
    assert small.match(r3_pick.number_pairs(serial)) == []
    assert r3_pick.rows_of([{"text": "2.5", "x0": 50, "x1": 60, "top": 10, "bottom": 20},
                            {"text": "2021", "x0": 5, "x1": 20, "top": 11, "bottom": 21},
                            {"text": "السعر", "x0": 70, "x1": 90, "top": 10, "bottom": 20},
                            {"text": "7", "x0": 5, "x1": 20, "top": 40, "bottom": 50}]) == [["1202", "25"], ["7"]]


def test_r3_pick_refuses_a_table_picked_before(pool):
    keyed(pool, [("a", 0, [10, 10, 90, 60], "n9:same"), ("b", 0, [10, 10, 90, 60], "n9:same"),
                 ("z", 0, [5, 5, 50, 50], "n9:old")])
    rows = {r["id"] for r in r3_pick.pick("rp", pick_cfg())}
    assert "gastat__a_p0001" in rows and "gastat__b_p0001" not in rows
    rep = (common.batch_dir("rp") / "pick_report.md").read_text()
    assert "- gastat__b_p0001_t0 repeats rp: gastat__a_p0001_t0" in rep and "1 pages refused" in rep
    old = common.batch_dir("r3old")
    common.write_jsonl(old / "pages.jsonl", [{"id": "gastat__z_p0001", "source": "gastat", "pdf": "gastat/raw/z.pdf",
                                              "page": 1, "layout_wh": [100, 140], "tables_layout": [[5, 5, 50, 50]]}])
    (old / "tables.db").write_bytes(b"")
    common.batch_dir("r3old_copy")
    assert r3_pick.dedupe_batches("rp", None) == ["r3old"] and r3_pick.dedupe_batches("rp", ["rp", "x"]) == ["x"]
    keyed(pool, [("a", 0, [10, 10, 90, 60], "n9:old"), ("z", 0, [5, 5, 50, 50], "n9:old")])
    rows = {r["id"] for r in r3_pick.pick("rp", pick_cfg())}
    assert "gastat__a_p0001" not in rows
    assert "- gastat__a_p0001_t0 repeats r3old: gastat__z_p0001_t0" in \
        (common.batch_dir("rp") / "pick_report.md").read_text()
    assert "gastat__a_p0001" in {r["id"] for r in r3_pick.pick("rp", pick_cfg(dedupe_batches=[]))}


def test_r3_pick_refuses_a_near_repeat_across_the_split(pool):
    keyed(pool, [("a", 0, [10, 10, 90, 60], "n9:a", series(2009, 14))])
    rows = {r["id"]: r for r in r3_pick.pick("rp", pick_cfg())}
    side = rows["gastat__a_p0001"]["split"]
    other = "eval" if side == "train" else "train"
    old = common.batch_dir("r3old")
    page = {"id": "gastat__z_p0001", "source": "gastat", "pdf": "gastat/raw/z.pdf", "page": 1, "layout_wh": [100, 140],
            "tables_layout": [[5, 5, 50, 50]], "split": other}
    common.write_jsonl(old / "pages.jsonl", [page])
    (old / "tables.db").write_bytes(b"")
    keyed(pool, [("a", 0, [10, 10, 90, 60], "n9:a", series(2009, 14)),
                 ("z", 0, [5, 5, 50, 50], "n9:z", series(2011, 14, changed={2020}))])
    rows = {r["id"] for r in r3_pick.pick("rp", pick_cfg())}
    rep = (common.batch_dir("rp") / "pick_report.md").read_text()
    assert "gastat__a_p0001" not in rows
    assert f"- gastat__a_p0001_t0 repeats r3old: gastat__z_p0001_t0 (" in rep and f"{other} against {side})" in rep
    assert "gastat__a_p0001" in {r["id"] for r in r3_pick.pick("rp", pick_cfg(near_share=None))}
    assert "gastat__a_p0001" in {r["id"] for r in r3_pick.pick("rp", pick_cfg(near_share=0.95))}
    common.write_jsonl(old / "pages.jsonl", [{**page, "split": side}])
    assert "gastat__a_p0001" in {r["id"] for r in r3_pick.pick("rp", pick_cfg())}
    rep = (common.batch_dir("rp") / "pick_report.md").read_text()
    assert "same side of the split (at least 40% of the number pairs shared, kept): 1." in rep
    assert f"- gastat__a_p0001_t0 nearly repeats r3old: gastat__z_p0001_t0 (" in rep and f"both {side})" in rep
    keyed(pool, [("a", 0, [10, 10, 90, 60], "n9:a", series(2009, 14)),
                 ("z", 0, [5, 5, 50, 50], "n9:z", series(2009, 14, seed=7))])
    common.write_jsonl(old / "pages.jsonl", [page])
    assert "gastat__a_p0001" in {r["id"] for r in r3_pick.pick("rp", pick_cfg())}


def test_r3_pick_reads_number_rows_missing_from_the_cache(pool):
    out = pool / "tables" / "r3" / "inventory" / "content_keys.jsonl"
    common.write_jsonl(out, [{"source": "ummalqura", "pdf": "ummalqura/raw/u.pdf", "page": 1, "k": 0,
                              "box": [10, 10, 90, 40], "key": "n9:old", "n_tokens": 9, "ar": 0, "lat": 0, "why": ""}])
    rec = r3_pick.Keys().of("ummalqura", "ummalqura/raw/u.pdf", 1, 0, [10, 10, 90, 40], [100, 140], True)
    assert rec["rows"] == [] and rec["why"] == "scan"
    assert len(out.read_text().splitlines()) == 2 and "rows" in r3_pick.Keys().rows[
        r3_pick.Keys.ident("ummalqura/raw/u.pdf", 1, [10, 10, 90, 40])]


def test_r3_pick_computes_and_caches_keys_of_scans(pool):
    k = r3_pick.Keys()
    rec = k.of("ummalqura", "ummalqura/raw/u.pdf", 1, 0, [10, 10, 90, 40], [100, 140], True)
    assert rec["key"] is None and rec["why"] == "scan"
    assert r3_pick.Keys().rows[r3_pick.Keys.ident("ummalqura/raw/u.pdf", 1, [10, 10, 90, 40])]["why"] == "scan"


class BodyCaller(FakeCaller):
    """FakeCaller that also keeps the request body each call would send."""

    def __init__(self, answers, **cfg):
        super().__init__(answers, **cfg)
        self.bodies = []

    async def ask(self, text, image_url, max_tokens=16000):
        self.bodies.append(gemini.request_body(self.cfg, text, image_url, max_tokens))
        return await super().ask(text, image_url, max_tokens)


def hinted_table(data, hint, name="t.db", h=120, n_rows=0):
    db = DB(data / name)
    rec = {"id": "P", "source": "sama", "pdf": "x.pdf", "page": 1}
    if hint is not None:
        rec["table_dirs"] = {"0": hint}
    db.add_page(rec, "new", image="p.png", size=[200, h])
    db.add_table("P_t0", "P", 0, [0, 0, 200, h], str(png(data / f"{name}.png", h=h)), 1.0)
    if n_rows:
        db.put("P_t0", "tsr", True, {"grid": plain_grid(n_rows, 2)})
    return db, db.table("P_t0")


def bodies_digest(bodies):
    import hashlib
    for b in bodies:
        b["messages"][0]["content"][1]["image_url"]["url"] = "img"
    return hashlib.sha256(json.dumps(bodies, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def old_version_bodies(data, pv):
    """Whole read, character-loop retry and a read in two bands of a table whose page row says ltr."""
    bodies = []
    db, t = hinted_table(data, "ltr", f"{pv}w.db")
    caller = BodyCaller([LOOP, R3_ANSWER], **R3_CAP)
    asyncio.run(gemini.read_whole(caller, db, t, pv))
    bodies += caller.bodies
    db, t = hinted_table(data, "ltr", f"{pv}b.db", h=400, n_rows=40)
    band2 = R3_ANSWER.replace("2021", "2023").replace("2022", "2024")
    caller = BodyCaller([R3_ANSWER, band2], **R3_CAP)
    asyncio.run(gemini.read_banded(caller, db, t, pv, 20))
    return bodies + caller.bodies


def test_gemini_old_prompt_versions_send_what_they_sent_before(data):
    got = {}
    for pv in ("t1", "t2", "r3"):
        bodies = old_version_bodies(data, pv)
        assert len(bodies) == 4
        got[pv] = bodies_digest(bodies)
    assert got == OLD_BODIES


OLD_BODIES = {"t1": "0172c68808597b89a322ed244f356139b4c5284c7af7456d6e379cbb5f90c421",
              "t2": "32eb4f3d4585da072ee114a0ee91468324d3f3479acd984d42dfa6add9e88e10",
              "r3": "a2075fab0a9e8aaa2fe27d1ad6474f3e2aaf597196c031be17b9c5fdcd1878df"}


def r3d_answer(dir_, years=("2021", "2022")):
    return R3_ANSWER.replace('dir="ltr"', f'dir="{dir_}"').replace("2021", years[0]).replace("2022", years[1])


def test_gemini_r3d_is_r3_plus_one_sentence_in_rule_2():
    r3, r3d = gemini.PROMPTS["r3"], gemini.PROMPTS["r3d"]
    assert r3d.replace(gemini.ONE_CELL, "") == r3 and r3d.count(gemini.ONE_CELL) == 1
    rule2 = next(line for line in r3d.splitlines() if line.startswith("2. "))
    assert rule2.endswith("Arabic above English is one cell; it does not mean label columns on both sides.")


@pytest.mark.parametrize("hint", ["ltr", "rtl", "unsure", None])
def test_gemini_r3d_whole_read_sends_the_hint_line(data, hint):
    db, t = hinted_table(data, hint)
    caller = FakeCaller([LOOP, r3d_answer("ltr")], **R3_CAP)
    asyncio.run(gemini.read_whole(caller, db, t, "r3d"))
    line = gemini.DIR_LINES.get(hint, "")
    assert caller.prompts == [gemini.PROMPTS["r3d"] + line, gemini.PROMPTS["r3d"] + line + gemini.RETRY_LINE]
    if hint == "ltr":
        assert 'Write <table dir="ltr"> and start every row, header rows included, with its leftmost cell.' in line
    if hint in ("unsure", None):
        assert "laid out" not in caller.prompts[0].split("10. ")[1]
    r = db.get("P_t0", "gemini")
    assert r["ok"] and r["data"]["prompt"] == "r3d" and r["data"]["hint"] == hint
    assert r["data"]["retry"] == "char_loop" and db.get("P_t0", "gemini_charloop")["data"]["hint"] == hint


def r3d_bands(data, hint, answers):
    db, t = hinted_table(data, hint, h=400, n_rows=40)
    caller = FakeCaller(answers, **R3_CAP)
    asyncio.run(gemini.read_banded(caller, db, t, "r3d", 20))
    return db.get("P_t0", "gemini"), caller


@pytest.mark.parametrize("hint,band1,told", [("unsure", "rtl", "rtl"), (None, "ltr", "ltr"), ("unsure", "ltr", "ltr")])
def test_gemini_r3d_later_bands_get_band_1_direction(data, hint, band1, told):
    r, caller = r3d_bands(data, hint, [r3d_answer(band1), r3d_answer(band1, ("2023", "2024"))])
    p = gemini.PROMPTS["r3d"]
    assert caller.prompts[0] == p + gemini.BAND_FIRST
    assert caller.prompts[1] == p + gemini.DIR_LINES[told] + gemini.BAND_PLAIN_R3
    assert r["ok"] and r["data"]["band_dirs"] == [band1, band1] and r["data"]["want_dir"] == told
    assert r["data"]["grid"]["dir"] == told and r["data"]["dir_retry"] == [] and not r["data"]["grid"]["problems"]


def test_gemini_r3d_unsure_bands_that_disagree_are_flagged_not_retried(data):
    r, caller = r3d_bands(data, "unsure", [r3d_answer("ltr"), r3d_answer("rtl", ("2023", "2024"))])
    assert len(caller.prompts) == 2 and r["ok"]
    assert r["data"]["grid"]["problems"][0] == "bands disagree in direction: the table is ltr, band 2 wrote rtl"
    assert structure.band_dir_flags(r) == ["direction: Gemini's bands disagree (table ltr, band 2 wrote the other "
                                           "way); check the column order of every row"]


def test_gemini_r3d_hinted_band_answering_the_other_way_is_asked_again(data):
    later = gemini.PROMPTS["r3d"] + gemini.DIR_LINES["ltr"] + gemini.BAND_PLAIN_R3
    r, caller = r3d_bands(data, "ltr", [{"text": r3d_answer("ltr"), "usd": 0.02},
                                        {"text": r3d_answer("rtl", ("2023", "2024")), "usd": 0.01},
                                        {"text": r3d_answer("ltr", ("2023", "2024")), "usd": 0.01}])
    assert caller.prompts[0] == gemini.PROMPTS["r3d"] + gemini.DIR_LINES["ltr"] + gemini.BAND_FIRST
    assert caller.prompts[1:] == [later, later + gemini.again_line("rtl", "ltr")]
    assert gemini.again_line("rtl", "ltr") == ('\n\nAn earlier answer for this image wrote dir="rtl", but this table '
                                               'is laid out left to right. Write <table dir="ltr"> and start every '
                                               'row, header rows included, with its leftmost cell.')
    assert r["ok"] and r["data"]["dir_retry"] == [2] and r["data"]["band_dirs"] == ["ltr", "ltr"]
    assert r["usd"] == pytest.approx(0.04) and not r["data"]["grid"]["problems"] and not structure.band_dir_flags(r)
    assert [c["text"] for c in r["data"]["grid"]["cells"] if c["c"] == 0][-2:] == ["2023", "2024"]


def test_gemini_r3d_hinted_bands_still_disagreeing_are_flagged(data):
    r, caller = r3d_bands(data, "ltr", [r3d_answer("rtl"), r3d_answer("rtl"), r3d_answer("ltr", ("2023", "2024"))])
    first = gemini.PROMPTS["r3d"] + gemini.DIR_LINES["ltr"] + gemini.BAND_FIRST
    assert caller.prompts[:2] == [first, first + gemini.again_line("rtl", "ltr")]
    assert gemini.DIR_LINES["ltr"] in caller.prompts[2] and len(caller.prompts) == 3
    d = r["data"]
    assert r["ok"] and d["dir_retry"] == [1] and d["band_dirs"] == ["rtl", "ltr"] and d["grid"]["dir"] == "ltr"
    assert d["grid"]["problems"][0] == "bands disagree in direction: the table is ltr, band 1 wrote rtl"
    assert structure.band_dir_flags(r)[0].startswith("direction: Gemini's bands disagree (table ltr, band 1 wrote")


def test_gemini_r3d_band_retry_that_fails_keeps_the_first_answer(data):
    r, caller = r3d_bands(data, "rtl", [r3d_answer("rtl"), r3d_answer("ltr", ("2023", "2024")),
                                        {"error": "call_failed: x", "usd": 0.0}])
    assert len(caller.prompts) == 3 and r["ok"] and r["data"]["band_dirs"] == ["rtl", "ltr"]
    assert "band 2 wrote ltr" in r["data"]["grid"]["problems"][0]


def test_gemini_rerun_of_some_tables_with_r3d_keeps_the_old_answers(data, monkeypatch):
    db = DB(common.batch_dir("bk") / "tables.db")
    db.add_page({"id": "P", "source": "sama", "pdf": "x.pdf", "page": 1, "table_dirs": {"0": "ltr", "1": "ltr"}},
                "new", image="p.png", size=[200, 120])
    for k in (0, 1):
        db.add_table(f"P_t{k}", "P", k, [0, 0, 200, 120], str(png(data / f"{k}.png")), 1.0)
        db.put(f"P_t{k}", "gemini", True, {"html": R3_ANSWER, "grid": {}, "prompt": "r3"}, usd=0.03)
    db.put("P_t0", "gemini_loop", False, {"raw": "x", "prompt": "r3"}, error="loop", usd=0.05)
    cfg = common.load_cfg("bk", save=False)
    cfg["gemini"].update(prompt_version="r3d", reuse_prompt_versions=[], budget_usd=1.0, **R3_CAP)
    fake = FakeCaller([r3d_answer("ltr")])
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setattr(gemini, "Caller", lambda client, sem, budget, g: setattr(fake, "cfg", g) or fake)
    asyncio.run(gemini.run("bk", cfg, ["P_t0"], 0))
    assert fake.prompts == [gemini.PROMPTS["r3d"] + gemini.DIR_LINES["ltr"]]
    new, old = db.get("P_t0", "gemini"), db.get("P_t0", "gemini_was_r3")
    assert new["ok"] and new["data"]["prompt"] == "r3d" and old["data"]["prompt"] == "r3" and old["usd"] == 0.03
    assert db.get("P_t0", "gemini_loop") is None and db.get("P_t0", "gemini_loop_was_r3")["usd"] == 0.05
    assert db.get("P_t1", "gemini")["data"]["prompt"] == "r3" and db.get("P_t1", "gemini_was_r3") is None
    assert db.cost("gemini") == pytest.approx(0.03 + 0.05 + 0.03)
    assert gemini.keep_old(db, "P_t0", {"r3d"}) == []
    db.put("P_t0", "gemini", True, {"prompt": "r3"}, usd=0.01)
    assert gemini.keep_old(db, "P_t0", {"r3d"}) == ["gemini_was_r3_2"]
    assert db.get("P_t0", "gemini_was_r3")["usd"] == 0.03


def test_gemini_rerun_with_r3_overwrites_as_before(data, monkeypatch):
    db = DB(common.batch_dir("bw") / "tables.db")
    db.add_table("A", "P", 0, [0, 0, 200, 120], str(png(data / "A.png")), 1.0)
    db.put("A", "gemini", True, {"html": R3_ANSWER, "grid": {}, "prompt": "t2"}, usd=0.03)
    cfg = common.load_cfg("bw", save=False)
    cfg["gemini"].update(prompt_version="r3", reuse_prompt_versions=[])
    fake = FakeCaller([R3_ANSWER])
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setattr(gemini, "Caller", lambda client, sem, budget, g: setattr(fake, "cfg", g) or fake)
    asyncio.run(gemini.run("bw", cfg, [], 0))
    assert db.get("A", "gemini")["data"]["prompt"] == "r3" and db.get("A", "gemini_was_t2") is None


def test_later_steps_run_on_chosen_tables_only(data, monkeypatch):
    db = DB(common.batch_dir("bs") / "tables.db")
    db.add_page({"id": "P", "source": "sama", "pdf": "x.pdf", "page": 1, "table_dirs": {"0": "ltr", "1": "ltr"}},
                "new", image="p.png", size=[30, 20])
    for k in (0, 1):
        tid = f"P_t{k}"
        db.add_table(tid, "P", k, [0, 0, 30, 20], "c.png", 1.0)
        db.put(tid, "pdfgrid", True, pdf_grid(rtl=False))
        db.put(tid, "qwen", False, None, error="x")
        db.put(tid, "cellsA", True, {"old": "x"})
    db.put("P_t0", "gemini", True, {"grid": gem_grid("ltr"), "prompt": "r3d", "band_dirs": ["ltr", "rtl"],
                                    "want_dir": "ltr"})
    db.put("P_t1", "gemini", True, {"grid": gem_grid("ltr"), "prompt": "r3"})
    db.set_table("P_t1", status="needs_review", flags=["kept"])
    monkeypatch.setattr(sys, "argv", ["structure", "bs", "--only", "P_t0"])
    structure.main()
    assert any(f.startswith("direction: Gemini's bands disagree") for f in json.loads(db.table("P_t0")["flags"]))
    assert db.table("P_t0")["status"] == "structured" and db.get("P_t1", "structure") is None
    assert db.table("P_t1")["status"] == "needs_review" and json.loads(db.table("P_t1")["flags"]) == ["kept"]
    monkeypatch.setattr(sys, "argv", ["decide", "bs", "--only", "P_t0"])
    decide.main()
    assert db.get("P_t0", "decided") and db.get("P_t1", "decided") is None
    assert json.loads(db.table("P_t1")["flags"]) == ["kept"]

    class Rec:
        def __init__(self, *a):
            pass

        async def wait_ready(self, *a):
            pass

        async def close(self):
            pass

    import ocrsaai.voters.vllm_rec as vr
    from ocrsaai.tables import cells
    monkeypatch.setattr(vr, "VLLMRec", Rec)
    asyncio.run(cells.run("bs", "A", 0, TABLES_YAML["cells"], ["P_t0"]))
    assert db.get("P_t0", "cellsA")["error"] == "crop missing" and db.get("P_t1", "cellsA")["data"] == {"old": "x"}
    asyncio.run(cells.run("bs", "A", 0, TABLES_YAML["cells"]))
    assert db.get("P_t1", "cellsA")["data"] == {"old": "x"}
