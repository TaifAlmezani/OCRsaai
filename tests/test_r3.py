"""R3 delivery: the HTML format round trip, old saved grids, the eval split by group, and the checker catching each
kind of bad row."""
import json
import sys

import cv2
import numpy as np
import pytest

from ocrsaai.tables import r3_check, r3_export, r3_format


def cell(r, c, text="", rs=1, cs=1, th=False, lines=None):
    out = {"r": r, "c": c, "rs": rs, "cs": cs, "th": th, "text": text}
    if lines:
        out["lines"] = lines
        out["text"] = " ".join(lines)
    return out


def same(a, b):
    def key(g):
        return sorted((c["r"], c["c"], c["rs"], c["cs"], bool(c["th"]), c["text"], tuple(c.get("lines") or ()))
                      for c in g["cells"])
    assert key(a) == key(b)
    assert r3_format.direction(a) == r3_format.direction(b)
    assert (a.get("caption") or None) == (b.get("caption") or None)


def round_trip(g):
    h = r3_format.to_html(g)
    back = r3_format.from_html(h)
    assert back["problems"] == [], back["problems"]
    same(g, back)
    assert r3_format.to_html(back) == h
    return h, back


def test_rtl_with_spans_and_multi_row_header():
    g = {"dir": "rtl", "cells": [cell(0, 0, "البند", rs=2, th=True), cell(0, 1, "القيمة", cs=2, th=True),
                                 cell(1, 1, "٢٠٢٣", th=True), cell(1, 2, "٢٠٢٤", th=True),
                                 cell(2, 0, "الإجمالي"), cell(2, 1, "(١٬٢٥٠)"), cell(2, 2, "")]}
    h, back = round_trip(g)
    assert h == ('<table dir="rtl"><thead><tr><th rowspan="2">البند</th><th colspan="2">القيمة</th></tr>'
                 '<tr><th>٢٠٢٣</th><th>٢٠٢٤</th></tr></thead><tbody><tr><td>الإجمالي</td><td>(١٬٢٥٠)</td>'
                 '<td></td></tr></tbody></table>')
    m = r3_format.table_meta(g)
    assert m == {"dir": "rtl", "row_header": False, "totals_row": True, "has_spans": True, "header_rows": 2}


def test_ltr_row_headers_lines_caption_escape():
    g = {"dir": "ltr", "caption": "جدول ١: الصادرات <بالمليون>",
         "cells": [cell(0, 0, "السنة", th=True), cell(0, 1, "Exports & Imports", th=True),
                   cell(1, 0, "2021", th=True), cell(1, 1, lines=["1,250", "(R&D < 5%)"]),
                   cell(2, 0, "2022", th=True), cell(2, 1, "")]}
    h, back = round_trip(g)
    assert h.startswith('<table dir="ltr"><caption>جدول ١: الصادرات &lt;بالمليون&gt;</caption><thead><tr><th>السنة')
    assert "<td>1,250<br>(R&amp;D &lt; 5%)</td>" in h
    assert "<tbody><tr><th>2021</th>" in h
    assert back["cells"][3]["lines"] == ["1,250", "(R&D < 5%)"]
    m = r3_format.table_meta(g)
    assert m["row_header"] is True and m["header_rows"] == 1 and m["dir"] == "ltr"


def test_rows_covered_by_spans_and_header_span_into_body():
    g = {"dir": "rtl", "cells": [cell(0, 0, "أ", rs=2, th=True), cell(0, 1, "ب", rs=2, th=True),
                                 cell(2, 0, "١"), cell(2, 1, "٢")]}
    h, _ = round_trip(g)
    assert h == '<table dir="rtl"><thead><tr><th rowspan="2">أ</th><th rowspan="2">ب</th></tr><tr></tr></thead>' \
                '<tbody><tr><td>١</td><td>٢</td></tr></tbody></table>'
    g = {"dir": "rtl", "cells": [cell(0, 0, "المنطقة", rs=3, th=True), cell(0, 1, "العدد", th=True),
                                 cell(1, 1, "٥"), cell(2, 1, "٦")]}
    h, _ = round_trip(g)
    assert "<thead>" not in h and h.startswith('<table dir="rtl"><tbody><tr><th rowspan="3">المنطقة</th><th>العدد')
    assert r3_format.table_meta(g)["row_header"] is True


def test_old_grid_without_new_fields():
    old = {"dir": None, "n_rows": 2, "n_cols": 2, "problems": [], "note": "", "by": "T", "ts": 1.0,
           "cells": [{"r": 0, "c": 0, "rs": 1, "cs": 1, "th": True, "text": "a", "box": [0, 0, 1, 1],
                      "readings": {}, "how": "vote"},
                     {"r": 0, "c": 1, "rs": 1, "cs": 1, "th": True, "text": "b"},
                     {"r": 1, "c": 0, "rs": 1, "cs": 1, "th": False, "text": "  x\n y "},
                     {"r": 1, "c": 1, "rs": 1, "cs": 1, "th": False, "text": ""}]}
    h = r3_format.to_html(old)
    assert h == '<table dir="ltr"><thead><tr><th>a</th><th>b</th></tr></thead><tbody><tr><td>x y</td><td></td>' \
                '</tr></tbody></table>'
    assert r3_format.table_meta(old) == {"dir": "ltr", "row_header": False, "totals_row": False,
                                         "has_spans": False, "header_rows": 1}
    assert r3_format.table_meta({**old, "row_header": True, "totals_row": True})["row_header"] is True


@pytest.mark.parametrize("h,problem", [
    ("<table><tbody><tr><td>a</td></tr></tbody></table>", "table has no dir"),
    ('<table dir="RTL"><tbody><tr><td>a</td></tr></tbody></table>', "is not rtl or ltr"),
    ('<table dir="rtl"><tbody><tr><td style="color:red">a</td></tr></tbody></table>', "attribute style"),
    ('<table dir="rtl"><tbody><tr><td><b>a</b></td></tr></tbody></table>', "tag <b>"),
    ('<table dir="rtl"><tbody><tr><td>a</td><td>b</td></tr><tr><td>c</td></tr></tbody></table>', "row 2 has 1 of 2"),
    ('<table dir="rtl"><tbody><tr><td><table dir="rtl"><tr><td>x</td></tr></table></td></tr></tbody></table>',
     "nested table"),
    ('<table dir="rtl"><tbody><tr><td>a</td></tr></tbody></table><table dir="rtl"></table>', "more than one table"),
    ('<table dir="rtl"><thead><tr><td>a</td></tr></thead></table>', "<td> in thead"),
    ('<table dir="rtl"><tbody><tr><td rowspan="x">a</td></tr></tbody></table>', "rowspan"),
    ('<table dir="rtl"><tbody><tr><td>a</td><td rowspan="2">b</td></tr><tr><td colspan="2">c</td></tr></tbody></table>',
     "overlap"),
    ('قبل <table dir="rtl"><tbody><tr><td>a</td></tr></tbody></table>', "text outside"),
])
def test_from_html_problems(h, problem):
    assert any(problem in p for p in r3_format.from_html(h)["problems"])


def test_split_of_stable_and_near_quarter(tmp_path):
    reg = tmp_path / "splits.json"
    sides = [r3_export.split_of(f"gastat:{i:06x}", reg) for i in range(1000)]
    assert 0.20 < sides.count("eval") / 1000 < 0.30
    assert [r3_export.split_of(f"gastat:{i:06x}", reg) for i in range(1000)] == sides
    assert [r3_export.split_of(f"gastat:{i:06x}", tmp_path / "other.json") for i in range(999, -1, -1)] == sides[::-1]
    data = json.loads(reg.read_text())
    assert data["seed"] == 20261206 and len(data["groups"]) == 1000
    g = "ummalqura:4594"
    data["groups"][g] = {"split": "train" if r3_export.draw(g) == "eval" else "eval"}
    reg.write_text(json.dumps(data))
    assert r3_export.split_of(g, reg) == data["groups"][g]["split"]


def good_row(tmp_path, rid="R3_a_t0", split="train", group="gastat:aaa"):
    (tmp_path / "images").mkdir(exist_ok=True)
    img = np.random.default_rng(sum(map(ord, rid))).integers(0, 255, (20, 30, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "images" / f"{rid}.png"), img)
    return {"id": rid, "image": f"images/{rid}.png",
            "text": f'<table dir="ltr"><thead><tr><th>a</th></tr></thead><tbody><tr><td>{rid}</td></tr></tbody></table>',
            "language": "ar", "source": "gastat; PDF aaa.pdf; page 1", "licence": "GASTAT", "labeller": "L01",
            "checked_by": None if split == "train" else "C01", "label_method": "model+person", "group": group,
            "split": split, "capture": "digital", "doc_type": "table_crop",
            "tables": [{"dir": "ltr", "row_header": False, "totals_row": False}]}


@pytest.mark.parametrize("change,reason", [
    ({"id": "X_1"}, 'does not start with "R3_"'),
    ({"licence": ""}, "field licence is empty"),
    ({"group": None}, "field group is empty"),
    ({"split": "eval"}, "checked_by is null on an eval row"),
    ({"split": "dev"}, "is not train or eval"),
    ({"checked_by": "L01"}, "labeller and checked_by are the same"),
    ({"label_method": "gemini"}, "label_method"),
    ({"capture": "photo"}, "capture"),
    ({"image": "images/none.png"}, "image file is missing"),
    ({"image": "../x.png"}, "leaves the folder"),
    ({"text": '<table dir="rtl"><tbody><tr><td>1</td></tr></tbody></table>'}, "differs from the HTML dir"),
    ({"text": "<table><tbody><tr><td>1</td></tr></tbody></table>"}, "dir is not rtl or ltr"),
    ({"text": '<table dir="ltr" class="x"><tbody><tr><td>1</td></tr></tbody></table>'}, "attribute class"),
    ({"text": '<table dir="ltr"><tbody><tr><td>1</td><td>2</td></tr><tr><td>3</td></tr></tbody></table>'},
     "row 2 has 1 of 2"),
    ({"text": '<table dir="ltr"><tbody><tr><td><img src="images/bbox_1_2_3.jpg" /></td></tr></tbody></table>'},
     "figure pattern"),
    ({"text": "a\n\nb"}, "not exactly one table"),
    ({"tables": [{"dir": "ltr", "row_header": False, "totals_row": False}] * 2}, "exactly one entry"),
    ({"tables": [{"dir": "ltr", "row_header": "no", "totals_row": False}]}, "row_header is not"),
    ({"languages": "ar,en"}, "languages is not a list"),
])
def test_check_row_catches(tmp_path, change, reason):
    r = {**good_row(tmp_path), **change}
    assert r3_check.check_row(good_row(tmp_path), tmp_path)[0] == []
    bad, _ = r3_check.check_row(r, tmp_path)
    assert any(reason in b for b in bad), bad


def test_check_row_missing_field_and_bad_image(tmp_path):
    r = good_row(tmp_path)
    del r["capture"]
    assert "field capture is missing" in r3_check.check_row(r, tmp_path)[0]
    (tmp_path / "images" / "broken.png").write_bytes(b"not a png")
    assert "image file does not open" in r3_check.check_row({**good_row(tmp_path), "image": "images/broken.png"},
                                                            tmp_path)[0]


def run_check(tmp_path, rows, monkeypatch):
    with open(tmp_path / "r3_tables.jsonl", "w") as f:
        for r in rows:
            f.write((r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)) + "\n")
    monkeypatch.setattr(sys, "argv", ["r3_check", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        r3_check.main()
    return e.value.code, (tmp_path / "check_report.md").read_text()


def test_check_folder(tmp_path, monkeypatch):
    rows = [good_row(tmp_path, "R3_a_t0"), good_row(tmp_path, "R3_b_t0", "eval", "gastat:e10")]
    code, rep = run_check(tmp_path, rows, monkeypatch)
    assert code == 0 and "Rows that fail: 0" in rep
    code, rep = run_check(tmp_path, rows + [good_row(tmp_path, "R3_c_t0", "eval", "gastat:aaa")], monkeypatch)
    assert code == 1 and "group gastat:aaa is on both sides" in rep
    code, rep = run_check(tmp_path, rows + [rows[0]], monkeypatch)
    assert code == 1 and "id used 2 times" in rep
    dup = {**good_row(tmp_path, "R3_d_t0"), "image": rows[0]["image"]}
    code, rep = run_check(tmp_path, rows + [dup], monkeypatch)
    assert code == 1 and "same image as" in rep
    code, rep = run_check(tmp_path, rows + ["{not json"], monkeypatch)
    assert code == 1 and "line 3: not JSON" in rep


NUMS = "".join(f"<tr><td>{n}</td></tr>" for n in ("1,250", "3.5", "980", "12", "7", "44", "(5)", "2021"))


def test_check_same_table_across_the_split(tmp_path, monkeypatch):
    a = {**good_row(tmp_path, "R3_a_t0"), "text": f'<table dir="ltr"><tbody>{NUMS}</tbody></table>'}
    b = {**good_row(tmp_path, "R3_b_t0", "eval", "gastat:e10"),
         "text": f'<table dir="ltr"><tbody><tr><td>x</td></tr>{NUMS}</tbody></table>'}
    code, rep = run_check(tmp_path, [a, b], monkeypatch)
    assert code == 1 and "R3_a_t0: the same numbers (content key) as R3_b_t0, which is on the other side" in rep
    c = {**good_row(tmp_path, "R3_c_t0"), "text": a["text"]}
    code, rep = run_check(tmp_path, [a, c], monkeypatch)
    assert code == 0 and "R3_a_t0 and R3_c_t0 have the same text, both train" in rep
    d = {**good_row(tmp_path, "R3_d_t0", "eval", "gastat:e12"), "text": a["text"]}
    code, rep = run_check(tmp_path, [a, d], monkeypatch)
    assert code == 1 and "the same text as R3_d_t0" in rep
    e = good_row(tmp_path, "R3_e_t0", "eval", "gastat:e14")
    img = cv2.imread(str(tmp_path / "images" / "R3_a_t0.png"))
    img[0, 0] = 255 - img[0, 0]
    cv2.imwrite(str(tmp_path / "images" / "R3_e_t0.png"), img)
    code, rep = run_check(tmp_path, [good_row(tmp_path, "R3_a_t0"), e], monkeypatch)
    assert code == 1 and "images that look alike (dHash) as R3_e_t0" in rep
    assert r3_check.label_key('<table dir="ltr"><tbody><tr><td>1</td></tr></tbody></table>') is None


def price_rows(first_year, years, seed=0):
    import random
    out = ""
    for y in range(first_year, first_year + years):
        rng = random.Random(f"{seed}:{y}")
        out += f"<tr><td>{y}</td>" + "".join(f"<td>{rng.uniform(2, 9.99):.2f}</td>" for _ in range(13)) + "</tr>"
    return out


def test_check_near_repeat_across_the_split(tmp_path, monkeypatch):
    a = {**good_row(tmp_path, "R3_a_t0"), "text": f'<table dir="ltr"><tbody>{price_rows(2009, 14)}</tbody></table>'}
    b = {**good_row(tmp_path, "R3_b_t0", "eval", "gastat:e10"),
         "text": f'<table dir="ltr"><tbody>{price_rows(2012, 14)}</tbody></table>'}
    code, rep = run_check(tmp_path, [a, b], monkeypatch)
    assert code == 1 and "R3_b_t0: most of the numbers (" in rep and "as R3_a_t0, which is on the other side" in rep
    rtl = {**b, "text": b["text"].replace('dir="ltr"', 'dir="rtl"'), "tables": [{**b["tables"][0], "dir": "rtl"}]}
    code, rep = run_check(tmp_path, [a, rtl], monkeypatch)
    assert code == 1 and "most of the numbers" in rep
    c = {**good_row(tmp_path, "R3_c_t0"), "text": b["text"]}
    code, rep = run_check(tmp_path, [a, c], monkeypatch)
    assert code == 0 and "R3_a_t0 and R3_c_t0 have most of the numbers" in rep and "both train" in rep
    d = {**good_row(tmp_path, "R3_d_t0", "eval", "gastat:e12"),
         "text": f'<table dir="ltr"><tbody>{price_rows(2009, 14, seed=5)}</tbody></table>'}
    code, rep = run_check(tmp_path, [a, d], monkeypatch)
    assert code == 0 and "most of the numbers" not in rep
    monkeypatch.setattr(sys, "argv", ["r3_check", str(tmp_path), "--near-share", "0"])
    with open(tmp_path / "r3_tables.jsonl", "w") as f:
        f.write(json.dumps(a) + "\n" + json.dumps(b) + "\n")
    with pytest.raises(SystemExit) as e:
        r3_check.main()
    assert e.value.code == 0


def test_group_of_series_issue_and_fallback(tmp_path, monkeypatch):
    import hashlib
    from ocrsaai.tables import common
    root = tmp_path / "doc9_gastat"
    root.mkdir()
    rows = [{"file": "raw/aaa.pdf", "series": "الرقم القياسي لأسعار المستهلك", "title": "يوليو 2023"},
            {"file": "raw/bbb.pdf", "series": "الرقم القياسي لأسعار المستهلك", "title": "أغسطس 2023"},
            {"file": "raw/ccc.pdf", "series": "", "title": "بلا سلسلة"},
            {"file": None, "series": "لا ملف", "why": "no pdf"}]
    (root / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setattr(common, "HOST_DATA", tmp_path)
    monkeypatch.setattr(r3_export, "MANIFEST", root / "manifest.jsonl")
    series = rows[0]["series"]
    want = "gastat:s_" + hashlib.sha1(series.encode()).hexdigest()[:10]
    a = r3_export.group_of({"source": "gastat", "pdf": str(root / "raw" / "aaa.pdf")})
    b = r3_export.group_of({"source": "gastat", "pdf": str(root / "raw" / "bbb.pdf")})
    assert a == b == (want, series)
    assert r3_export.group_of({"source": "gastat", "pdf": str(root / "raw" / "ccc.pdf")}) == ("gastat:ccc", "ccc")
    assert r3_export.group_of({"source": "gastat", "pdf": str(root / "raw" / "zzz.pdf")}) == ("gastat:zzz", "zzz")
    assert r3_export.group_of({"source": "ummalqura", "pdf": "/x/mining/ummalqura/pdf/4684.pdf"}) == \
        ("ummalqura:4684", "issue 4684")


def test_checker_enforces_seeded_split(tmp_path, monkeypatch):
    group = next(f"gastat:{i}" for i in range(1000) if r3_export.draw(f"gastat:{i}") == "eval")
    row = {**good_row(tmp_path, group=group), "split": "train"}
    bad, _ = r3_check.check_row(row, tmp_path)
    assert any("is not the side the seed rule gives group" in b for b in bad), bad
    code, rep = run_check(tmp_path, [row], monkeypatch)
    assert code == 1 and "split train is not the side the seed rule gives" in rep
    code, _ = run_check(tmp_path, [{**row, "split": "eval", "checked_by": "C01"}], monkeypatch)
    assert code == 0


@pytest.mark.parametrize("text,out", [
    ("%13.5", "13.5%"), ("-%8.4", "-8.4%"), ("٪١٣٫٥", "١٣٫٥٪"), ("-٪٨٫٤", "-٨٫٤٪"), ("% 1,250.5", "1,250.5%"),
    ("13.5%", "13.5%"), ("نسبة %", "نسبة %"), ("(%)", "(%)"), ("النمو %12 سنويا", "النمو 12% سنويا"),
    ("الأســم", "الأسم"), ("حليب بـودرة %3", "حليب بودرة 3%"),
])
def test_label_rules_tatweel_and_percent(text, out):
    assert r3_format.deliver_text(text) == out


def test_delivered_grid_and_checker_fail_rows_that_break_the_label_rules(tmp_path):
    g = {"dir": "rtl", "caption": "نسـبة النمو", "cells": [cell(0, 0, "البـند", th=True), cell(0, 1, "%", th=True),
                                                           cell(1, 0, "أ", lines=["أ", "ب"]), cell(1, 1, "-%8.4")]}
    d = r3_format.delivered(g)
    assert r3_format.rule_breaks(d) == [] and len(r3_format.rule_breaks(g)) == 3
    assert to_text(d) == ["البند", "%", "أ ب", "-8.4%"] and d["caption"] == "نسبة النمو"
    assert g["cells"][3]["text"] == "-%8.4"
    for body, reason in (("%13.5", "percent sign before the number in row 1, column 1: %13.5"),
                         ("حليب بـودرة", "tatweel in row 1, column 1")):
        r = {**good_row(tmp_path), "text": f'<table dir="ltr"><tbody><tr><td>{body}</td></tr></tbody></table>'}
        assert reason in r3_check.check_row(r, tmp_path)[0]


def to_text(g):
    return [c["text"] for c in sorted(g["cells"], key=lambda c: (c["r"], c["c"]))]


def totals_grid(label):
    return {"dir": "rtl", "cells": [cell(0, 0, "البند", th=True), cell(0, 1, "القيمة", th=True),
                                    cell(1, 0, "أ"), cell(1, 1, "5"), cell(2, 0, label), cell(2, 1, "5")]}


@pytest.mark.parametrize("label,total", [
    ("الأجمالي", True), ("الإجمالي", True), ("اجمالي", True), ("الإجمـالي", True), ("إجمالي القروض", True),
    ("المجموع", True), ("الجملة", True), ("الجملة العامة", True), ("Total", True), ("Grand total / الإجمالي", True),
    ("تجارة الجملة", False), ("تجارة الجملة والتجزئة", False), ("مجموعة السلع", False), ("السلع", False),
    ("ارتفع إجمالي القروض في نهاية العام بنسبة كبيرة مقارنة بالعام السابق", False),
])
def test_totals_row_rule_of_r3(label, total):
    from ocrsaai.tables import decide
    assert r3_format.table_meta(totals_grid(label))["totals_row"] is total
    assert r3_format.table_meta({**totals_grid(label), "totals_row": not total})["totals_row"] is (not total)
    assert bool(decide.TOTAL.search("تجارة الجملة")) and not decide.TOTAL.search("الأجمالي")


@pytest.mark.parametrize("words,langs", [
    (["Population totale", "Taux de chômage", "Nombre des établissements"], ["ar", "fr"]),
    (["Répartition par région", "Total", "Année"], ["ar", "fr"]),
    (["Population of the region", "Total", "Rate by sex"], ["ar", "en"]),
    (["Total", "Number"], None),
])
def test_languages_tells_french_from_english(words, langs):
    g = {"dir": "rtl", "cells": [cell(0, i, w) for i, w in enumerate(words)] + [cell(1, 0, "السكان")]}
    assert r3_export.languages(g) == langs


def tiny_batch(root, monkeypatch, final):
    from ocrsaai.tables import common
    from ocrsaai.tables.db import DB
    data = root / "data"
    batch_dir = data / "tables" / "tiny"
    batch_dir.mkdir(parents=True)
    page = data / "page.png"
    cv2.imwrite(str(page), np.full((100, 100, 3), 255, np.uint8))
    db = DB(batch_dir / "tables.db")
    db.add_page({"id": "P", "source": "gastat", "pdf": str(data / "one.pdf"), "page": 1}, "ok", image=str(page),
                size=[100, 100])
    db.add_table("P_t0", "P", 0, [0, 0, 100, 100], "", 1.0)
    db.set_table("P_t0", status="reviewed", final=final)
    db.c.close()
    (data / "people.yaml").write_text("A: L01\n")
    monkeypatch.setattr(common, "DATA", data)
    monkeypatch.setattr(common, "HOST_DATA", data)
    monkeypatch.setattr(r3_export, "DATA", data)
    monkeypatch.setattr(r3_export, "SPLITS", data / "splits.json")
    monkeypatch.setattr(r3_export, "MANIFEST", data / "none.jsonl")
    return data


def test_export_applies_label_rules_writes_styled_and_reads_a_batch_once(tmp_path, monkeypatch):
    assert r3_export.draw("gastat:one") == "train"
    final = {"dir": "rtl", "by": "A", "styled": ["zebra_rows", "highlighted_cell"], "cells": [
        cell(0, 0, "البـند", th=True), cell(0, 1, "التغير", th=True),
        cell(1, 0, "Taux de croissance"), cell(1, 1, "%13.5"),
        cell(2, 0, "Part des exportations"), cell(2, 1, "-٪٨٫٤"),
        cell(3, 0, "الأجمالي"), cell(3, 1, "5")]}
    data = tiny_batch(tmp_path, monkeypatch, final)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["r3_export", "--batches", "tiny", "tiny", "--out", str(out),
                                      "--people", str(data / "people.yaml")])
    r3_export.main()
    rows = [json.loads(x) for x in (out / "r3_tables.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == ["R3_P_t0"]
    row = rows[0]
    assert "ـ" not in row["text"] and "<td>13.5%</td>" in row["text"] and "<td>-٨٫٤٪</td>" in row["text"]
    assert row["styled"] == ["zebra_rows", "highlighted_cell"] and row["languages"] == ["ar", "fr"]
    assert row["tables"][0]["totals_row"] is True
    monkeypatch.setattr(sys, "argv", ["r3_check", str(out)])
    with pytest.raises(SystemExit) as e:
        r3_check.main()
    rep = (out / "check_report.md").read_text()
    assert e.value.code == 0, rep
    assert "| Styled | 1 | 100.0% | 150 | 500 |" in rep
    assert "styled is not a list of strings" in r3_check.check_row({**row, "styled": "zebra_rows"}, out)[0]


def test_tatweel_that_stands_alone_is_kept():
    assert r3_format.deliver_text("الجملـــة") == "الجملة"
    assert r3_format.deliver_text("ـــ") == "ـــ"
    g = {"cells": [{"r": 0, "c": 0, "text": "ـ"}, {"r": 0, "c": 1, "text": "الأســم"}]}
    assert r3_format.rule_breaks(g) == ["tatweel in row 1, column 2"]
