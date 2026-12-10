"""Full-page rows (r3_pagerow.py, r3_export --rows page, r3_check, r3_collect, the page-text box of the review page) on
small fake batches in a temp data root: no network, no real batch, no PDF."""
import json
import sys
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ocrsaai.tables import common, r3_check, r3_collect, r3_export, r3_format, r3_pagetext as pt, r3_review
from ocrsaai.tables.db import DB

W, H = 800, 1000
PEOPLE = "A: L01\nB: L02\n"


def cell(r, c, text, th=False):
    return {"r": r, "c": c, "rs": 1, "cs": 1, "th": th, "text": text}


def grid(dir_, head, value):
    return {"dir": dir_, "cells": [cell(0, 0, head, True), cell(0, 1, "القيمة", True), cell(1, 0, "الرياض"),
                                   cell(1, 1, value)]}


def stem(side, prefix, source="gastat"):
    return next(f"{prefix}{i}" for i in range(400) if r3_export.draw(f"{source}:{prefix}{i}") == side)


@pytest.fixture
def data(tmp_path, monkeypatch):
    d = tmp_path / "data"
    for mod in (common, r3_export):
        monkeypatch.setattr(mod, "DATA", d)
    monkeypatch.setattr(common, "HOST_DATA", d)
    monkeypatch.setattr(r3_export, "SPLITS", d / "tables" / "r3" / "splits.json")
    monkeypatch.setattr(r3_export, "MANIFEST", d / "none.jsonl")
    monkeypatch.setattr(r3_export, "PEOPLE", d / "people.yaml")
    monkeypatch.setenv("REVIEW_USERS", "A:pa,Z:pz")
    (d / "tables" / "r3").mkdir(parents=True)
    (d / "people.yaml").write_text(PEOPLE)
    return d


def person(g, by="A"):
    return {**g, "by": by, "ts": 1796900000.0, "dir_confirmed_by": by}


MACHINE = {"confirmed": True, "checks": ["page check: verified", "column order: 1 rows in order"]}


def add_page(d, batch, pid, tables, markdown, figures=(), side="train", source="gastat", src=None, prompt="p1",
             ok=True, prefix=None):
    """tables: [(status, final, decided grid)], table k gets mark TABLE k+1 unless its status is not_table."""
    db = DB(common.batch_dir(batch) / "tables.db")
    s = stem(side, prefix or f"{pid}_", source)
    img = d / f"{pid}.png"
    cv2.imwrite(str(img), np.random.default_rng(sum(map(ord, pid))).integers(0, 255, (H, W, 3), dtype=np.uint8))
    rec = {"id": pid, "source": source, "pdf": str(d / f"{s}.pdf"), "page": 2, **({"src": src} if src else {})}
    db.add_page(rec, "ok", image=str(img), size=[W, H])
    marks = {"size": [W, H]}
    n = 0
    for k, (status, final, decided) in enumerate(tables):
        tid = f"{pid}_t{k}"
        db.add_table(tid, pid, k, [50, 100 + 200 * k, 750, 250 + 200 * k], "", 1.0)
        if decided:
            db.put(tid, "decided", True, {"grid": decided, "dir": decided["dir"], "clean": False,
                                          "pdf_rows": {"ran": True, "counts": {"number_cells": 1, "match": 1}},
                                          **({"machine": MACHINE} if status == "machine_confirmed" else {})})
        db.set_table(tid, status=status, **({"final": final} if final else {}))
        if status != "not_table":
            n += 1
            marks[f"TABLE {n}"] = {"table": tid, "box": [50, 100 + 200 * k, 750, 250 + 200 * k]}
    for j, b in enumerate(figures, 1):
        marks[f"FIGURE {j}"] = {"box": [0, 0, 1, 1], "box1000": b, "from": "layout:chart"}
    pt.ensure_table(db)
    db.c.execute("INSERT INTO pagetext VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                 (pid, prompt, 1, int(ok), "" if ok else "[[TABLE 1]] missing", markdown, markdown,
                  json.dumps(marks, ensure_ascii=False), "[]", "stop", 2000, 2000, 300, 0.005, 1.0, "{}", "m", "low",
                  time.time()))
    db.c.commit()
    db.c.close()


def export(d, tmp_path, name="out", *extra):
    out = tmp_path / name
    m = r3_export.main(["--batches", "b", "--out", str(out), "--people", str(d / "people.yaml"), *extra])
    rows = {}
    if (out / "r3_tables.jsonl").exists():
        rows = {json.loads(x)["id"]: json.loads(x) for x in (out / "r3_tables.jsonl").read_text().splitlines()}
    return out, m, rows


def check(out, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["r3_check", str(out)])
    with pytest.raises(SystemExit) as e:
        r3_check.main()
    return e.value.code, (out / "check_report.md").read_text()


def html(g):
    return r3_format.to_html(r3_format.delivered(g))


def set_rows(d, **kw):
    (d / "tables" / "b" / "config.yaml").write_text(json.dumps({"r3_export": {"rows": "page", "page_text_check": False,
                                                                             **kw}}))


def test_one_table_page_row_with_a_saved_page_text(data, tmp_path, monkeypatch):
    g = grid("rtl", "المنطقة", "13.5%")
    md = "رأس الصفحة\n\nجدول ١: السكان بالمنطقة\n\n[[TABLE 1]]\n\nالمصدر: الهيئة\n\n١٢"
    add_page(data, "b", "P", [("reviewed", person(g), g)], md)
    set_rows(data)
    db = DB(common.batch_dir("b") / "tables.db")
    assert pt.save_text(db, "P", md.replace("[[TABLE 1]]\n\n", ""), "A") == ["[[TABLE 1]] missing"]
    assert pt.save_text(db, "P", md.replace("رأس الصفحة", "رأس الصفحـــة"), "A") == []
    db.c.close()
    out, m, rows = export(data, tmp_path)
    row = rows["R3_P"]
    assert row["image"] == "images/R3_P.png" and (out / "images" / "R3_P.png").read_bytes() == \
        (data / "P.png").read_bytes()
    assert row["text"] == "رأس الصفحة\n\nجدول ١: السكان بالمنطقة\n\n" + html(g) + "\n\nالمصدر: الهيئة\n\n١٢"
    assert (row["doc_type"], row["label_method"], row["labeller"], row["page_text_by"]) == \
        ("table_page", "model+person", "L01", "L01")
    assert row["tables"] == [{"dir": "rtl", "row_header": False, "totals_row": False}]
    assert row["label_parts"] == {"tables": ["model+person"], "page_text": "model+person"}
    assert "machine_checks" not in row and m["exported"] == 1 and m["tables_exported"] == 1
    code, rep = check(out, monkeypatch)
    assert code == 0, rep
    assert "Full-page rows: 1, holding 1 tables" in rep


def test_three_tables_in_text_order_not_number_order(data, tmp_path, monkeypatch):
    g0, g1, g2 = grid("rtl", "أ", "1"), grid("ltr", "ب", "2"), grid("rtl", "ج", "3")
    g1 = {**g1, "styled": ["coloured_column"]}
    md = "عنوان\n\n[[TABLE 2]]\n\n[[TABLE 3]]\n\nنص بين الجداول\n\n[[TABLE 1]]"
    add_page(data, "b", "P3", [("reviewed", person(g0), g0), ("reviewed", person(g1), g1),
                               ("reviewed", person(g2), g2)], md)
    set_rows(data)
    out, m, rows = export(data, tmp_path)
    row = rows["R3_P3"]
    assert [t["dir"] for t in row["tables"]] == ["ltr", "rtl", "rtl"]
    assert [x["table"] for x in row["table_details"]] == ["P3_t1", "P3_t2", "P3_t0"]
    assert row["text"].split("\n\n") == ["عنوان", html(g1), html(g2), "نص بين الجداول", html(g0)]
    assert row["label_method"] == "model+machine_check" and row["label_parts"]["page_text"] == "model"
    assert row["machine_checks"][-1].startswith("page text: Gemini draft (prompt p1)")
    code, rep = check(out, monkeypatch)
    assert code == 0, rep
    assert "| Tables | 3 |" in rep and "| Laid out left to right | 1 | 33.3% |" in rep and "| Styled | 1 |" in rep
    bad = {**row, "tables": row["tables"][:2]}
    assert any("2 entries for 3 HTML tables" in e for e in r3_check.check_row(bad, out)[0])
    swapped = {**row, "tables": [row["tables"][1], row["tables"][0], row["tables"][2]]}
    assert any("entry 1: dir rtl differs" in e for e in r3_check.check_row(swapped, out)[0])


def test_chart_figure_and_not_table_figure(data, tmp_path, monkeypatch):
    g = grid("rtl", "البند", "5")
    md = "عنوان\n\n[[FIGURE 1]]\n\nالشكل ١: النمو\n\n[[TABLE 1]]\n\n[[FIGURE 2]]"
    add_page(data, "b", "PF", [("not_table", None, None), ("reviewed", person(g), g)], md,
             figures=([100, 50, 900, 300], [10, 800, 300, 990]))
    set_rows(data)
    out, m, rows = export(data, tmp_path)
    t = rows["R3_PF"]["text"]
    assert t.split("\n\n") == ["عنوان", '<img src="images/bbox_100_50_900_300.jpg" />', "الشكل ١: النمو", html(g),
                               '<img src="images/bbox_10_800_300_990.jpg" />']
    assert len(rows["R3_PF"]["tables"]) == 1
    fig = json.loads((out / "figure_text.jsonl").read_text())
    assert fig["id"] == "R3_PF" and fig["layer"].startswith("text layer unreadable")
    code, rep = check(out, monkeypatch)
    assert code == 0, rep
    r = rows["R3_PF"]
    ev = {"layer": "ok", "figures": [{"box": [100, 50, 900, 300], "only": ["2019", "growth"]}]}
    assert r3_check.check_row(r, out, ev)[0] == []
    leaked = {**r, "text": t.replace("الشكل ١: النمو", "الشكل ١: Growth 2019")}
    assert any("inside the figure at [100, 50, 900, 300]: 2019, growth" in e
               for e in r3_check.check_row(leaked, out, ev)[0])
    for text, why in ((t + "\n\n[[TABLE 1]]", "mark is left"), (t + "\n\n| a | b |\n|---|---|", "Markdown table"),
                      (t.replace("عنوان", "عنوان <b>x</b>"), "HTML tag outside"),
                      (t.replace("عنوان\n\n<img", "عنوان <img"), "not alone on its line"),
                      (t.replace("\n\n<table", "\n<table"), "not a block of its own"),
                      (t.replace("عنوان", "عنوان %13.5"), "percent sign before")):
        assert any(why in e for e in r3_check.check_row({**r, "text": text}, out)[0]), why


def test_page_with_a_table_not_approved_is_held_with_its_reason(data, tmp_path, monkeypatch):
    g = grid("rtl", "أ", "1")
    add_page(data, "b", "PH", [("reviewed", person(g), g), ("needs_review", None, g)], "[[TABLE 1]]\n\n[[TABLE 2]]")
    add_page(data, "b", "PN", [("reviewed", person(g), g)], "x", ok=False)
    set_rows(data)
    out, m, rows = export(data, tmp_path)
    assert rows == {} and m["left"] == {"a table: not finished (status needs_review)": 1,
                                        "page-text draft failed ([[TABLE 1]] missing)": 1}
    rep = (out / "export_report.md").read_text()
    assert "- PH: table PH_t1: not finished (status needs_review)" in rep
    code, _ = check(out, monkeypatch)
    assert code == 0


def test_mixed_person_and_machine_tables(data, tmp_path, monkeypatch):
    g0, g1 = grid("rtl", "أ", "1"), grid("ltr", "ب", "2")
    add_page(data, "b", "PM", [("reviewed", person(g0), g0), ("machine_confirmed", None, g1)],
             "[[TABLE 1]]\n\n[[TABLE 2]]")
    set_rows(data)
    out, m, rows = export(data, tmp_path)
    assert rows == {} and "machine-confirmed, the batch does not deliver" in json.dumps(m["left"])
    set_rows(data, machine_confirmed=True)
    out, m, rows = export(data, tmp_path, "on")
    row = rows["R3_PM"]
    assert (row["label_method"], row["labeller"], row["checked_by"]) == ("model+machine_check", "L01", None)
    assert row["label_parts"] == {"tables": ["model+person", "model+machine_check"], "page_text": "model"}
    assert row["machine_checks"][:3] == ["table 2: page check: verified", "table 2: column order: 1 rows in order",
                                         "table 2: PDF numbers: 1 of 1 number cells match the text layer"]
    assert [x["label_method"] for x in row["table_details"]] == ["model+person", "model+machine_check"]
    code, rep = check(out, monkeypatch)
    assert code == 0, rep
    assert "| Saved by a person | 1 | 0 | 1 |" in rep and "| Machine-confirmed, no person | 1 | 0 | 1 |" in rep


def test_journal_rows_carry_the_cc_by_credit_and_gazette_rows_the_ordinance(data, tmp_path, monkeypatch):
    g = grid("rtl", "أ", "1")
    src = {"source_name": "Arabic open-access journals, CC BY (via DOAJ)", "journal": "مجلة العلوم",
           "authors": "Ali Hassan, Sara Omar", "title": "دراسة إحصائية", "date": "2021", "licence": "CC BY",
           "page_url": "https://example.org/article/7"}
    add_page(data, "b", "PJ", [("reviewed", person(g), g)], "[[TABLE 1]]", source="journals", src=src)
    add_page(data, "b", "PJ2", [("reviewed", person(g), g)], "[[TABLE 1]]", source="journals",
             src={**src, "licence": None})
    add_page(data, "b", "PG", [("reviewed", person(g), g)], "[[TABLE 1]]", source="joradp")
    set_rows(data)
    out, m, rows = export(data, tmp_path)
    j = rows["R3_PJ"]
    assert j["licence"] == ('CC BY: Ali Hassan, Sara Omar, "دراسة إحصائية", مجلة العلوم (2021), '
                            "https://example.org/article/7. Re-rendered and labelled for OCR training (changed from "
                            "the original)")
    assert j["credit"] == {"authors": "Ali Hassan, Sara Omar", "title": "دراسة إحصائية", "journal": "مجلة العلوم",
                           "year": "2021", "licence": "CC BY", "url": "https://example.org/article/7"}
    assert j["source_doc_type"] == "journal_article" and j["group"].startswith("journals:")
    assert rows["R3_PG"]["licence"].startswith("Algerian Ordinance 03-05") and "credit" not in rows["R3_PG"]
    assert m["left"] == {"a table: no licence recorded for the article": 1}
    out, m, rows = export(data, tmp_path, "crops", "--rows", "table")
    assert rows["R3_PJ_t0"]["credit"]["authors"] == "Ali Hassan, Sara Omar"


def test_table_rows_unchanged_by_page_text_and_by_the_setting_off(data, tmp_path):
    g0, g1 = grid("rtl", "أ", "1"), grid("ltr", "ب", "2")
    add_page(data, "b", "PA", [("reviewed", person(g0), g0), ("reviewed", person(g1), g1)],
             "[[TABLE 2]]\n\n[[TABLE 1]]")
    out1, m1, rows1 = export(data, tmp_path, "a")
    db = DB(common.batch_dir("b") / "tables.db")
    assert pt.save_text(db, "PA", "نص\n\n[[TABLE 1]]\n\n[[TABLE 2]]", "A") == []
    db.c.close()
    (data / "tables" / "b" / "config.yaml").write_text(json.dumps({"r3_export": {"rows": "table"}}))
    out2, m2, rows2 = export(data, tmp_path, "b")
    assert sorted(rows1) == ["R3_PA_t0", "R3_PA_t1"] and m1 == m2
    for f in ("r3_tables.jsonl", "hashes.jsonl", "export_report.md"):
        assert (out1 / f).read_bytes() == (out2 / f).read_bytes(), f
    assert all(r["doc_type"] == "table_crop" for r in rows1.values())


def test_twins_compare_tables_across_page_rows(data, tmp_path, monkeypatch):
    g, h = grid("rtl", "أ", "1,250"), grid("rtl", "ب", "7")
    add_page(data, "b", "PT", [("reviewed", person(g), g), ("reviewed", person(g), g)], "[[TABLE 1]]\n\n[[TABLE 2]]",
             side="train", prefix="tw_")
    add_page(data, "b", "PE", [("reviewed", {**person(g), "checked_by": "B"}, g),
                               ("reviewed", {**person(h), "checked_by": "B"}, h)],
             "[[TABLE 1]]\n\n[[TABLE 2]]", side="eval", prefix="te_")
    set_rows(data)
    out, m, rows = export(data, tmp_path)
    assert sorted(rows) == ["R3_PE", "R3_PT"] and rows["R3_PE"]["checked_by"] == "L02"
    code, rep = check(out, monkeypatch)
    assert code == 1
    assert "the same text as R3_PT#1, which is on the other side of the split" in rep and "same image" not in rep
    assert "R3_PT#1 and R3_PT#2" not in rep
    assert "| Eval with a second checker | 2 |" in rep


def test_review_page_shows_and_saves_the_page_text(data, tmp_path):
    g = grid("rtl", "أ", "1")
    add_page(data, "b", "PR", [("reviewed", person(g), g)], "عنوان\n\n[[TABLE 1]]")
    c = TestClient(r3_review.make_app("b"))
    c.auth = ("A", "pa")
    r = c.get("/api/pagetext/PR").json()
    assert (r["draft"], r["text"]) == ("عنوان\n\n[[TABLE 1]]",) * 2
    assert (r["saved"], r["tables"]) == (None, {"TABLE 1": "PR_t0"})
    bad = c.post("/api/pagetext/PR", json={"markdown": "عنوان فقط"})
    assert bad.status_code == 422 and "[[TABLE 1]] missing" in bad.json()["detail"]["problems"]
    c.auth = ("Z", "pz")
    assert c.post("/api/pagetext/PR", json={"markdown": "x\n\n[[TABLE 1]]"}).status_code == 403
    c.auth = ("A", "pa")
    ok = c.post("/api/pagetext/PR", json={"markdown": "عنوان مصحح\n\n[[TABLE 1]]"}).json()
    assert ok["saved"]["by"] == "A" and c.get("/api/pagetext/PR").json()["text"] == "عنوان مصحح\n\n[[TABLE 1]]"
    c.post("/api/pagetext/PR", json={"markdown": "عنوان ثالث\n\n[[TABLE 1]]"})
    db = DB(common.batch_dir("b") / "tables.db")
    hist = json.loads(db.c.execute("SELECT history FROM pagetext_final WHERE page='PR'").fetchone()[0])
    assert [h["markdown"] for h in hist] == ["عنوان مصحح\n\n[[TABLE 1]]"]
    assert db.c.execute("SELECT COUNT(*) FROM pagetext").fetchone()[0] == 1
    db.c.close()
    set_rows(data)
    _, _, rows = export(data, tmp_path)
    assert rows["R3_PR"]["text"].startswith("عنوان ثالث\n\n<table") and rows["R3_PR"]["page_text_by"] == "L01"
    plain = DB(common.batch_dir("b2") / "tables.db")
    plain.add_page({"id": "Q", "source": "gastat", "pdf": "q.pdf", "page": 1}, "ok", image="", size=[1, 1])
    plain.c.close()
    c2 = TestClient(r3_review.make_app("b2"))
    c2.auth = ("A", "pa")
    assert c2.get("/api/pagetext/Q").json() == {"draft": None}
    assert c2.get("/api/pagetext/none").status_code == 404


def test_collect_in_page_mode_keeps_a_draft_row_per_page(data):
    g = grid("rtl", "أ", "1")
    add_page(data, "b", "PD", [("reviewed", person(g), g)], "عنوان\n\n[[TABLE 1]]")
    add_page(data, "b", "PW", [("needs_review", None, g)], "[[TABLE 1]]")
    set_rows(data)
    m = r3_collect.main(["--batches", "b", "--out", str(data / "coll")])
    pages = {x["page"]: x for x in map(json.loads, open(data / "coll" / "draft" / "r3_pages.jsonl"))}
    assert pages["PD"]["delivered"] and pages["PD"]["reasons"] == []
    assert not pages["PW"]["delivered"]
    assert pages["PW"]["reasons"] == ["table PW_t0: not finished (status needs_review)"]
    assert pages["PW"]["row"]["label_parts"]["tables"] == ["model"] and pages["PW"]["row"]["image"] == "pages/PW.png"
    assert (data / "coll" / "draft" / "pages" / "PW.png").exists()
    assert m["rows"] == "page" and m["final"]["exported"] == 1 and m["final"]["check_exit"] == 0
    assert m["per_batch"]["b"]["in_final"] == 1
    md = (data / "coll" / "MANIFEST.md").read_text()
    assert "| b | 2 | 1 | 1 | 0 |" in md and "a table: not finished (status needs_review): 1" in md


def test_caption_dropped_when_the_line_above_is_the_same_title(data, tmp_path, monkeypatch):
    g = {**grid("rtl", "المنطقة", "5"), "caption": "جدول ١: السكان بالمنطقة"}
    h = {**grid("rtl", "المنطقة", "6"), "caption": "جدول ٢: السكان Table 2: Population"}
    k = {**grid("rtl", "المنطقة", "7"), "caption": "جدول ٣: المساكن"}
    md = ("# جدول ١: السـكان بالمنطقةِ\n\n[[TABLE 1]]\n\nTable 2: Population\n\nجدول ٢: السكان\n\n[[TABLE 2]]\n\n"
          "جدول 3: المساكن\n\n[[TABLE 3]]")
    add_page(data, "b", "PC", [("reviewed", person(g), g), ("reviewed", person(h), h), ("reviewed", person(k), k)],
             md)
    set_rows(data)
    out, m, rows = export(data, tmp_path)
    row = rows["R3_PC"]
    tables = [b for b in row["text"].split("\n\n") if b.startswith("<table")]
    assert "<caption>" not in tables[0] and "<caption>" not in tables[1]
    assert "<caption>جدول ٣: المساكن</caption>" in tables[2]
    assert "جدول ١: السكان بالمنطقة" in row["text"] and "Table 2: Population" in row["text"]
    assert [x["caption_dropped"] for x in row["table_details"]] == [True, True, False]
    assert m["captions_dropped"] == 2 and "Captions dropped as the same text as the line printed above the " \
        "table: 2" in (out / "export_report.md").read_text()
    code, rep = check(out, monkeypatch)
    assert code == 0, rep


def words_line(texts, top, x_right=780):
    """PDF words of one printed line, laid out right to left from x_right, each as given."""
    out, x = [], x_right
    for t in texts:
        out.append({"text": t, "x0": x - 60, "x1": x, "top": top, "bottom": top + 20})
        x -= 70
    return out


ST = {"page_text_check": True, "page_text_min_found": 0.5, "page_text_unsettled": "hold"}
MARKS = {"size": [W, H], "TABLE 1": {"table": "t", "box": [50, 400, 750, 600]}}


def test_page_text_check_corrects_from_the_layer_and_holds_what_it_cannot_settle():
    from ocrsaai.tables import r3_textcheck as tc
    md = "نشرة احصاءات الخدمات 2023م\n\n[[TABLE 1]]\n\nبيانات اولية للمنشأة"
    words = words_line(["ةرشن", "تاءاصحإ", "تامدخلا", "م٢٠٢٣"], 100) + \
        words_line(["تانايب", "ةيلوأ", "ةآشنملل"], 700) + words_line(["نكاسملا", "12"], 450)
    r = tc.check(md, MARKS, words, "", ST)
    assert r["reasons"] == [] and r["record"]["direction"] == "back to front"
    assert r["markdown"] == "نشرة إحصاءات الخدمات ٢٠٢٣م\n\n[[TABLE 1]]\n\nبيانات أولية للمنشآة"
    whats = [w for c in r["record"]["corrected"] for w in c["what"]]
    assert whats == ["hamza: احصاءات -> إحصاءات", "digits: Arabic-Indic in the PDF: 2023 -> ٢٠٢٣",
                     "hamza: اولية -> أولية", "hamza: للمنشأة -> للمنشآة"]
    assert r["record"]["found"] == r["record"]["items"] == 6
    same = tc.check("الجمعة ٢٧ مارس", MARKS, words_line(["ةعمجلا", "27", "سرام"], 100), "", ST)
    assert same["markdown"] == "الجمعة ٢٧ مارس" and len(same["reasons"]) == 1
    assert same["reasons"][0].startswith("page text check: Arabic-Indic digits in the page text, Latin in the PDF")
    kept = tc.check("الجمعة ٢٧ مارس", MARKS, words_line(["ةعمجلا", "27", "سرام"], 100), "",
                    {**ST, "page_text_unsettled": "keep"})
    assert kept["reasons"] == [] and kept["record"]["not_settled"] == 1
    moved = tc.check("نشاطها إلا بعد", MARKS, words_line(["اهطاشن", "لإا", "دعب"], 100), "", ST)
    assert moved["markdown"] == "نشاطها إلا بعد" and "hamza in another place" in moved["reasons"][0]
    junk = tc.check("السيد إن ناصر محمد", MARKS, words_line(["ديسلا", "رس\ufffdان", "دمحم"], 100), "", ST)
    assert junk["markdown"] == "السيد إن ناصر محمد" and junk["record"]["found"] == 1
    assert junk["reasons"] == ["page text check: only 1 of 3 numbers and hamza words found in the PDF text layer"]
    assert tc.check(md, MARKS, [], "scan", ST)["reasons"] == \
        ["page text check: the PDF text layer cannot be used (scan)"]
    inside = tc.check("بيانات اولية", MARKS, words_line(["تانايب", "ةيلوأ"], 500), "", ST)
    assert inside["record"]["found"] == 0 and inside["markdown"] == "بيانات اولية"
    assert tc.check("Source of the report", MARKS, [], "scan", ST)["reasons"] == []


def test_page_text_check_in_the_export_report_collect_and_label(data, tmp_path, monkeypatch):
    from ocrsaai.tables import pdfnumbers
    g = grid("rtl", "المنطقة", "5")
    add_page(data, "b", "PK", [("machine_confirmed", None, g)], "بيانات اولية\n\n[[TABLE 1]]")
    add_page(data, "b", "PS", [("machine_confirmed", None, g)], "بيانات ٢٠١٩\n\n[[TABLE 1]]")
    add_page(data, "b", "PP", [("reviewed", person(g), g)], "عنوان اولي\n\n[[TABLE 1]]")
    layer = {"PK": words_line(["تانايب", "ةيلوأ"], 50), "PS": words_line(["تانايب", "2019"], 50),
             "PP": words_line(["ناونع", "يلوأ"], 50)}
    monkeypatch.setattr(pdfnumbers, "read_words", lambda pdf, page, box, size: (layer[current[0]], ""))
    current = ["PK"]
    from ocrsaai.tables import r3_textcheck
    real = r3_textcheck.run

    def run(rec, prow, md, marks, st):
        current[0] = prow["id"]
        return real(rec, prow, md, marks, st)
    monkeypatch.setattr(r3_textcheck, "run", run)
    db = DB(common.batch_dir("b") / "tables.db")
    assert pt.save_text(db, "PP", "عنوان اولي\n\n[[TABLE 1]]", "A") == []
    db.c.close()
    set_rows(data, machine_confirmed=True, page_text_check=True, page_text_unsettled="hold")
    out, m, rows = export(data, tmp_path)
    assert sorted(rows) == ["R3_PK", "R3_PP"]
    k = rows["R3_PK"]
    assert k["text"].startswith("بيانات أولية\n\n<table")
    assert (k["label_method"], k["label_detail"]) == ("model+machine_check", {
        "page_text": "model", "page_text_pdf_check": "PDF text layer check: 2 of 2 numbers and hamza words found, 1 "
        "corrected from the layer", "tables_machine_confirmed": 1, "tables_person_checked": 0})
    assert k["page_text_check"]["corrected"][0]["after"] == "بيانات أولية"
    assert k["machine_checks"][-1].endswith("1 corrected from the layer")
    p = rows["R3_PP"]
    assert (p["label_method"], p["label_detail"]["page_text"], p["label_detail"]["tables_person_checked"]) == \
        ("model+person", "person", 1)
    assert p["text"].startswith("عنوان اولي") and "page_text_check" not in p
    db = DB(common.batch_dir("b") / "tables.db")
    assert pt.draft(db, "PK")["markdown"] == "بيانات اولية\n\n[[TABLE 1]]"
    db.c.close()
    rep = (out / "export_report.md").read_text()
    assert "pages checked 2, corrected 1 (1 words and numbers), held back by it 1" in rep
    assert "- PK line 1: بيانات اولية → بيانات أولية (hamza: اولية -> أولية)" in rep
    assert "- PS: page text check: Arabic-Indic digits in the page text, Latin in the PDF text layer" in rep
    code, _ = check(out, monkeypatch)
    assert code == 0
    m = r3_collect.main(["--batches", "b", "--out", str(data / "coll")])
    md = (data / "coll" / "MANIFEST.md").read_text()
    assert "pages checked 2, corrected 1 (1 words and numbers), held back by it 1: Arabic-Indic digits" in md
    pages = {x["page"]: x for x in map(json.loads, open(data / "coll" / "draft" / "r3_pages.jsonl"))}
    assert pages["PS"]["reasons"][0].startswith("page text check: Arabic-Indic digits")


def test_look_alike_tables_are_repeats_only_when_their_numbers_repeat():
    base = [cell(0, 0, "البند", True), cell(0, 1, "القيمة", True)]
    a = {"dir": "rtl", "cells": base + [cell(r, c, str(100 * r + c)) for r in range(1, 5) for c in range(2)]}
    b = {"dir": "rtl", "cells": base + [cell(r, c, str(900 + 7 * r + c)) for r in range(1, 5) for c in range(2)]}
    c = {"dir": "rtl", "cells": base + [cell(r, c, str(100 * r + c) if r < 4 else "1") for r in range(1, 5)
                                        for c in range(2)]}
    ta, tb, tcc = html(a), html(b), html(c)
    assert r3_check.repeat_share(ta, tb) == 0 and r3_check.repeat_share(ta, tcc) == 0.75
    rows = [{"id": "R3_A#1", "text": ta, "split": "train"}, {"id": "R3_B#1", "text": tb, "split": "eval"},
            {"id": "R3_C#1", "text": tcc, "split": "eval"}]
    owner = {"R3_A#1": "R3_A", "R3_B#1": "R3_B", "R3_C#1": "R3_C"}
    dh = {"R3_A#1": 0, "R3_B#1": 1, "R3_C#1": 3}
    alike = []
    bad, warn = r3_check.twins(rows, dh, 0, owner, None, alike)
    assert [(x, y) for x, y, _ in bad] == [("R3_A#1", "R3_C#1")]
    assert "75% of the number cells repeat" in bad[0][2]
    assert [(x, y) for x, y, _ in alike] == [("R3_A#1", "R3_B#1"), ("R3_B#1", "R3_C#1")]
    crops = [{"id": "R3_A", "text": ta, "split": "train"}, {"id": "R3_B", "text": tb, "split": "eval"}]
    bad, _ = r3_check.twins(crops, {"R3_A": 0, "R3_B": 1}, 0)
    assert bad == [("R3_A", "R3_B", "images that look alike (dHash)")]
    words = {"dir": "rtl", "cells": base + [cell(1, 0, "الرياض"), cell(1, 1, "جدة")]}
    other = {"dir": "rtl", "cells": base + [cell(1, 0, "مكة"), cell(1, 1, "الدمام")]}
    assert r3_check.repeat_share(html(words), html(words)) == 1
    assert r3_check.repeat_share(html(words), html(other)) == 0.5
