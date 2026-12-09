"""Page-text draft step (r3_pagetext.py) on a small batch built in a temp folder, with a fake Gemini caller (no
network): which pages are drafted, the painted image and its marks, the checks on an answer, the retry, the cost cap,
the dry run, the switch that keeps other batches untouched, and the join of a draft with the table labels."""
import asyncio
import json
import sqlite3
import sys

import cv2
import numpy as np
import pytest
import yaml

from ocrsaai.tables import common, gemini, r3_format, r3_pagetext as pt
from ocrsaai.tables.db import DB

PAGE_W, PAGE_H = 1000, 1400
GOOD = "# عنوان الصفحة\n\nجدول ١: السكان\n\n[[TABLE 1]]\n\n[[FIGURE 1]]\n\nملاحظة: المصدر الهيئة\n\n[[TABLE 2]]\n\n٣"


def cell(r, c, text="", th=False):
    return {"r": r, "c": c, "rs": 1, "cs": 1, "th": th, "text": text}


def grid_of(a, b):
    return r3_format.from_html(f'<table dir="rtl"><thead><tr><th>{a}</th></tr></thead><tbody><tr><td>{b}</td></tr></tbody></table>')


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setattr(common, "HOST_DATA", tmp_path)
    monkeypatch.setattr(common, "SOURCES", {"gastat": tmp_path / "mining" / "gastat"})
    (tmp_path / "mining" / "gastat").mkdir(parents=True)
    return tmp_path


def make_batch(data, name="b", pages=("p1",), enabled=True, statuses=None, gem_ok=None, text_chars=3000):
    bd = data / "tables" / name
    bd.mkdir(parents=True, exist_ok=True)
    if enabled is not None:
        (bd / "config.yaml").write_text(yaml.safe_dump({"pagetext": {"enabled": enabled, "concurrency": 2}}))
    db = DB(bd / "tables.db")
    layout = []
    for pid in pages:
        img = np.full((PAGE_H, PAGE_W, 3), 255, np.uint8)
        img[100:110, 100:900] = 0
        ip = data / "pages" / f"{pid}.png"
        ip.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(ip), img)
        rec = {"id": pid, "source": "gastat", "pdf": str(data / f"{pid}.pdf"), "page": 1, "layout_wh": [500, 700],
               "tables_layout": [[50, 550, 450, 650], [50, 300, 450, 500]], "image": str(ip)}
        db.add_page(rec, "new", image=str(ip), size=[PAGE_W, PAGE_H])
        for k, box in enumerate(pt.layout_boxes(rec["tables_layout"])):
            tid = f"{pid}_t{k}"
            db.add_table(tid, pid, k, [v * 2 for v in box], "", 1.0)
            st = (statuses or {}).get(tid, "needs_review")
            db.set_table(tid, status=st)
            if (gem_ok or {}).get(tid, True):
                g = grid_of(f"عمود{k}", f"قيمة{k}")
                db.put(tid, "gemini", True, {"grid": g, "html": r3_format.to_html(g)})
            else:
                db.put(tid, "gemini", False, None, error="char_loop")
        layout.append({"pdf": f"{pid}.pdf", "page": 1, "w": 500, "h": 700, "text_chars": text_chars,
                       "boxes": [["chart", 0.9, 50, 100, 450, 250], ["image", 0.9, 60, 310, 100, 330],
                                 ["image", 0.3, 50, 660, 450, 690], ["table", 0.9, 50, 300, 450, 500]]})
    with open(data / "mining" / "gastat" / "layout.jsonl", "a") as f:
        for L in layout:
            f.write(json.dumps(L) + "\n")
    return bd, db


def cfg_of(name):
    return common.load_cfg(name, save=False)


class FakeCaller:
    def __init__(self, answers, usd=0.01):
        self.answers, self.prompts, self.caps, self.usd = list(answers), [], [], usd
        self.cfg = {"model": "m", "effort": "low"}

    async def ask(self, text, image_url, max_tokens=16000):
        self.prompts.append(text)
        self.caps.append(max_tokens)
        a = self.answers.pop(0)
        return {"finish": "stop", "usd": self.usd, "usage": {"prompt_tokens": 2000, "completion_tokens": 300},
                **({"text": a} if isinstance(a, str) else a)}


def run(name, caller=None, **kw):
    kw = {"only": [], "limit": 0, "max_cost": 1.0, **kw}
    return asyncio.run(pt.run(name, cfg_of(name), kw["only"], kw["limit"], kw["max_cost"], kw.get("dry"), caller))


def test_plan_marks_tables_figures_and_boxes(data):
    _, db = make_batch(data)
    p, = pt.plans_of(db, pt.settings(cfg_of("b")), [])
    assert p["why_out"] is None
    m = p["marks"]
    assert m["size"] == [PAGE_W, PAGE_H]
    assert m["TABLE 1"]["table"] == "p1_t0" and m["TABLE 2"]["table"] == "p1_t1"
    assert m["TABLE 1"]["box"] == [96, 596, 904, 1004]
    assert set(k for k in m if k.startswith("FIGURE")) == {"FIGURE 1"}
    assert m["FIGURE 1"]["from"] == "layout:chart"
    assert m["FIGURE 1"]["box1000"] == [96, 140, 904, 360]
    assert pt.answer_cap(p, pt.settings(cfg_of("b"))) == 2500


def test_pages_left_out_and_not_table_painted_as_figure(data):
    _, db = make_batch(data, pages=("p1", "p2", "p3", "p4"),
                       statuses={"p2_t0": "skipped", "p4_t1": "not_table"}, gem_ok={"p3_t1": False})
    plans = {p["page"]: p for p in pt.plans_of(db, pt.settings(cfg_of("b")), [])}
    assert plans["p2"]["why_out"] == "a table is skipped"
    assert plans["p3"]["why_out"] == "a table has no reading"
    m = plans["p4"]["marks"]
    assert plans["p4"]["why_out"] is None and "TABLE 2" not in m and m["TABLE 1"]["table"] == "p4_t0"
    assert {m[k]["from"] for k in m if k.startswith("FIGURE")} == {"layout:chart", "not_table:p4_t1"}
    assert m["FIGURE 2"]["from"] == "not_table:p4_t1"


def test_final_grid_makes_a_page_ready(data):
    _, db = make_batch(data, gem_ok={"p1_t1": False})
    db.set_table("p1_t1", final=grid_of("أ", "ب"))
    p, = pt.plans_of(db, pt.settings(cfg_of("b")), [])
    assert p["why_out"] is None


MARKS = {"size": [1000, 1000], "TABLE 1": {"table": "x_t0", "box": [0, 0, 1, 1]},
         "TABLE 2": {"table": "x_t1", "box": [0, 0, 1, 1]}, "FIGURE 1": {"box": [0, 0, 1, 1], "box1000": [1, 2, 3, 4]}}


def test_validate_good_answer_in_a_fence():
    md, bad, warn = pt.validate("```markdown\n" + GOOD + "\n```", "stop", MARKS, 40)
    assert bad == [] and warn == [] and md == GOOD


@pytest.mark.parametrize("answer,why", [
    (GOOD.replace("[[TABLE 2]]", ""), "[[TABLE 2]] missing"),
    (GOOD + "\n\n[[TABLE 1]]", "[[TABLE 1]] written 2 times"),
    (GOOD + "\n\n[[FIGURE 2]]", "[[FIGURE 2]] is not on the page"),
    (GOOD.replace("[[FIGURE 1]]", "انظر [[FIGURE 1]]"), "mark not alone on its line"),
    (GOOD + "\n\n<table><tr><td>1</td></tr></table>", "table HTML written"),
    (GOOD + "\n\n| أ | ب |\n|---|---|\n| 1 | 2 |", "Markdown table written"),
    (GOOD + '\n\n<img src="images/bbox_10_20_1001_40.jpg" />', "figure tag"),
    (GOOD + "\n\n<b>عريض</b>", "HTML tag <b>"),
    (GOOD + "\n\n" + "ـ" * 60, "character loop"),
    (GOOD + "\n\n" + "\n".join(["سطر مكرر"] * 4), "4 equal lines in a row"),
    ("", "empty answer"),
])
def test_validate_failures(answer, why):
    _, bad, _ = pt.validate(answer, "stop", MARKS, 40)
    assert any(why in b for b in bad), bad


def test_validate_cut_at_cap_and_order_warning():
    assert "cut at the token cap" in pt.validate(GOOD, "length", MARKS, 40)[1]
    swapped = GOOD.replace("[[TABLE 1]]", "@").replace("[[TABLE 2]]", "[[TABLE 1]]").replace("@", "[[TABLE 2]]")
    _, bad, warn = pt.validate(swapped, "stop", MARKS, 40)
    assert bad == [] and warn == ["table_order"]
    ok_fig = GOOD + '\n\n<img src="images/bbox_0_900_120_1000.jpg" />'
    assert pt.validate(ok_fig, "stop", MARKS, 40)[1] == []


def rows(db):
    return [dict(r) for r in db.c.execute("SELECT * FROM pagetext ORDER BY page, attempt")]


def test_good_answer_stored_and_not_called_again(data):
    _, db = make_batch(data)
    c = FakeCaller([GOOD])
    res = run("b", c)
    assert res["results"] == {"p1": "ok"}
    r, = rows(db)
    assert r["ok"] == 1 and r["attempt"] == 1 and r["prompt"] == "p1" and r["usd"] == pytest.approx(0.01)
    assert r["prompt_tokens"] == 2000 and r["completion_tokens"] == 300 and r["max_tokens"] == 2500
    assert c.prompts == [pt.PROMPT_P1] and c.caps == [2500]
    d = pt.draft(db, "p1")
    assert d["markdown"] == GOOD and d["marks"]["TABLE 1"]["table"] == "p1_t0"
    c2 = FakeCaller([])
    assert run("b", c2)["results"] == {} and c2.prompts == []


def test_retry_names_the_failure_and_stops_after_two(data):
    _, db = make_batch(data, pages=("p1", "p2"))
    c = FakeCaller([GOOD.replace("[[TABLE 2]]", ""), GOOD])
    assert run("b", c, only=["p1"])["results"] == {"p1": "ok"}
    assert "[[TABLE 2]] missing" in c.prompts[1] and c.prompts[1].startswith(pt.PROMPT_P1)
    assert [(r["attempt"], r["ok"]) for r in rows(db)] == [(1, 0), (2, 1)]
    c = FakeCaller(["", "ـ" * 80])
    assert run("b", c, only=["p2"])["results"] == {"p2": "failed"}
    assert [(r["attempt"], r["ok"]) for r in rows(db) if r["page"] == "p2"] == [(1, 0), (2, 0)]
    c = FakeCaller([])
    assert run("b", c)["results"] == {} and c.prompts == []


def test_call_without_answer_stores_nothing(data):
    _, db = make_batch(data)
    c = FakeCaller([{"error": "call_failed: boom", "usd": 0.0}])
    assert run("b", c)["results"] == {"p1": "call_failed"}
    assert rows(db) == []


def test_cost_cap_stops_before_a_call_that_could_pass_it(data):
    _, db = make_batch(data, pages=("p1", "p2", "p3"))
    worst = pt.worst_usd(2500, pt.DEFAULTS)
    assert worst == pytest.approx(0.036)
    c = FakeCaller([GOOD] * 3, usd=0.01)
    res = run("b", c, max_cost=0.05)
    assert sorted(res["results"].values()) == ["cost_cap", "ok", "ok"]
    assert len(c.prompts) == 2 and len(rows(db)) == 2
    assert res["spent_run"] == pytest.approx(0.02)
    c = FakeCaller([GOOD], usd=0.01)
    assert list(run("b", c, max_cost=0.03)["results"].values()) == ["cost_cap"] and c.prompts == []


def test_limit_takes_the_first_pages(data):
    make_batch(data, pages=("p1", "p2", "p3"))
    c = FakeCaller([GOOD] * 2)
    assert set(run("b", c, limit=2)["results"]) == {"p1", "p2"}


def test_dry_run_writes_images_and_request_and_nothing_else(data):
    bd, db = make_batch(data)
    before = (bd / "tables.db").read_bytes()
    out = data / "dry"
    res = run("b", None, dry=out, max_cost=None)
    assert [p["page"] for p in res["dry_run"]["pages"]] == ["p1"]
    img = cv2.imread(str(out / "p1.png"))
    assert img.shape[:2] == (PAGE_H, PAGE_W)
    assert tuple(img[610, 110]) == (225, 225, 225) and tuple(img[300, 110]) == (225, 225, 225)
    assert tuple(img[105, 500]) == (0, 0, 0)
    req = json.loads((out / "p1.json").read_text())
    assert req["body"]["messages"][0]["content"][0]["text"] == pt.PROMPT_P1
    assert req["body"]["max_tokens"] == 2500 and req["body"]["model"] == "google/gemini-3.1-pro-preview"
    assert "Bearer <OPENROUTER_API_KEY" in req["headers"]["Authorization"]
    assert "data:image/png;base64 of p1.png" in req["body"]["messages"][0]["content"][1]["image_url"]["url"]
    assert json.loads((out / "summary.json").read_text())["worst_usd_total"] == pytest.approx(0.036)
    assert (bd / "tables.db").read_bytes() == before and not pt.has_table(db)


def test_batch_without_the_setting_is_untouched(data, monkeypatch):
    bd, db = make_batch(data, enabled=None)
    db.c.close()
    files = {p.name: p.read_bytes() for p in bd.iterdir()}
    monkeypatch.setattr(sys, "argv", ["x", "b", "--max-cost", "1"])
    with pytest.raises(SystemExit, match="pagetext is off"):
        pt.main()
    monkeypatch.setattr(sys, "argv", ["x", "b", "--dry-run"])
    with pytest.raises(SystemExit, match="pagetext is off"):
        pt.main()
    assert {p.name: p.read_bytes() for p in bd.iterdir()} == files
    c = sqlite3.connect(bd / "tables.db")
    assert not c.execute("SELECT 1 FROM sqlite_master WHERE name='pagetext'").fetchone()
    assert pt.settings(yaml.safe_load(open(common.REPO / "tables.yaml")))["enabled"] is False


def test_paid_run_needs_a_cost_cap(data, monkeypatch):
    make_batch(data)
    monkeypatch.setattr(sys, "argv", ["x", "b"])
    with pytest.raises(SystemExit, match="--max-cost"):
        pt.main()


def test_join_puts_tables_and_figures_in_place():
    g1 = grid_of("السنة", "13.5%")
    g2 = grid_of("الإجمالي", "1")
    md = "# عنوان\nالسطر الثاني\n\n\n\n[[TABLE 1]]\n[[FIGURE 1]]\nنسبة %13.5 والأســم\n[[TABLE 2]]\n" \
         '<img src="images/bbox_0_900_120_1000.jpg" />'
    out = pt.join(md, MARKS, {"TABLE 1": g1, "TABLE 2": g2})
    assert out.split("\n\n") == [
        "# عنوان\nالسطر الثاني",
        r3_format.to_html(r3_format.delivered(g1)),
        '<img src="images/bbox_1_2_3_4.jpg" />',
        "نسبة 13.5% والأسم",
        r3_format.to_html(r3_format.delivered(g2)),
        '<img src="images/bbox_0_900_120_1000.jpg" />']
    with pytest.raises(ValueError, match="TABLE 2"):
        pt.join(md, MARKS, {"TABLE 1": g1})


def test_page_markdown_uses_final_grids_or_drafts(data):
    _, db = make_batch(data)
    run("b", FakeCaller([GOOD]))
    with pytest.raises(ValueError, match="no table label"):
        pt.page_markdown(db, "p1")
    out = pt.page_markdown(db, "p1", drafts=True)
    assert "عمود0" in out and "عمود1" in out and out.index("عمود0") < out.index("عمود1")
    db.set_table("p1_t0", final=grid_of("نهائي", "1"))
    db.set_table("p1_t1", final=grid_of("نهائي٢", "2"))
    out = pt.page_markdown(db, "p1")
    assert "نهائي" in out and "عمود0" not in out
    assert out.startswith("# عنوان الصفحة\n\nجدول ١: السكان\n\n<table dir=\"rtl\">")
    assert '<img src="images/bbox_96_140_904_360.jpg" />' in out
    with pytest.raises(ValueError, match="no good page-text draft"):
        pt.page_markdown(db, "nope")


def test_caller_posts_the_request_body():
    sent = {}

    class Client:
        async def post(self, url, json):
            sent.update(json)

            class R:
                status_code = 200

                def raise_for_status(self):
                    pass

                def json(self):
                    return {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": {"cost": 0.1}}
            return R()

    class B:
        spent = 0.0

        def ok(self):
            return True

    cfg = {"model": "m", "effort": "low"}
    a = asyncio.run(gemini.Caller(Client(), asyncio.Semaphore(1), B(), cfg).ask("t", "data:x", max_tokens=7))
    assert a["text"] == "x" and sent == gemini.request_body(cfg, "t", "data:x", 7)
