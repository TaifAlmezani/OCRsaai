"""R3 review page: first and second checks, autosave, direction confirmation, validation, cell lines and the
queue counts, on a small batch built in a temp folder (no real batch is opened)."""
import json

import pytest
from fastapi.testclient import TestClient

from ocrsaai.tables import common, r3_export, r3_review
from ocrsaai.tables.db import DB

USERS = {"A": "pa", "B": "pb", "C": "pc"}


def cell(r, c, text, th=False, **kw):
    return {"r": r, "c": c, "rs": 1, "cs": 1, "th": th, "text": text, **kw}


def grid(dir_="rtl"):
    return {"dir": dir_, "cells": [cell(0, 0, "الاسم", True), cell(0, 1, "العدد", True),
                                   cell(1, 0, "محمد"), cell(1, 1, "١٧")]}


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setattr(r3_export, "SPLITS", tmp_path / "tables" / "r3" / "splits.json")
    monkeypatch.setattr(r3_export, "MANIFEST", tmp_path / "none.jsonl")
    monkeypatch.setattr(r3_export, "PEOPLE", tmp_path / "people.yaml")
    (tmp_path / "people.yaml").write_text("A: L01\nB: L02\n")
    monkeypatch.setenv("REVIEW_USERS", ",".join(f"{k}:{v}" for k, v in USERS.items()))
    reg = tmp_path / "tables" / "r3" / "splits.json"
    reg.parent.mkdir(parents=True)
    reg.write_text(json.dumps({"seed": 20261206, "groups": {"ummalqura:E": {"split": "eval"},
                                                           "ummalqura:T": {"split": "train"}}}))
    db = DB(common.batch_dir("bt") / "tables.db")
    tables = {"e_t0": ("E", "needs_review", None), "e_t1": ("E", "auto_ok", {**grid(), "by": "auto: all agree"}),
              "t_t0": ("T", "reviewed", {**grid(), "by": "model (rule)"})}
    for pid in ("E", "T"):
        db.add_page({"id": pid, "source": "ummalqura", "pdf": f"/x/{pid}.pdf", "page": 1, "kind": "k",
                     "direction_hint": "bi" if pid == "E" else None}, "new", image="none.png", size=[100, 100])
    for k, (tid, (pid, status, final)) in enumerate(tables.items()):
        db.add_table(tid, pid, k, [0, 0, 10, 10], "crop.png", 1.0)
        db.put(tid, "decided", True, {"grid": grid(), "flags": ["direction: Gemini says rtl, page check says ltr"],
                                      "clean": False, "dir": "rtl"})
        db.set_table(tid, status=status, **({"final": final} if final else {}))
    return db


def client(user):
    c = TestClient(r3_review.make_app("bt"))
    c.auth = (user, USERS[user])
    return c


def post(c, tid, action, g, confirmed=True):
    return c.post(f"/api/table/{tid}", json={"action": action, "grid": g, "dir_confirmed": confirmed})


def final(db, tid):
    return json.loads(db.table(tid)["final"])


def test_first_check_sets_by_and_autosave_does_not(batch):
    a = client("A")
    assert post(a, "e_t0", "save", grid(), confirmed=False).status_code == 200
    f = final(batch, "e_t0")
    assert "by" not in f and f["edited_by"] == "A" and batch.table("e_t0")["status"] == "needs_review"
    r = post(a, "e_t0", "accept", {**grid(), "row_header": False, "caption": " جدول ١ "})
    assert r.status_code == 200, r.text
    f = final(batch, "e_t0")
    assert batch.table("e_t0")["status"] == "reviewed"
    assert f["by"] == "A" and f["dir"] == "rtl" and f["dir_confirmed_by"] == "A" and f["caption"] == "جدول ١"
    assert f["row_header"] is False and f["totals_row"] is False and f["styled"] == []
    post(a, "e_t0", "save", {**grid(), "by": "B"})
    assert final(batch, "e_t0")["by"] == "A"


def test_rule_and_model_tables_need_a_first_check(batch):
    q = client("A").get("/api/queue").json()
    assert q["first"] == 3 and q["second"] == 0
    p = client("A").get("/api/page/E").json()
    assert [t["job"] for t in p["tables"]] == ["first", "first"] and p["split"] == "eval"
    t = p["tables"][0]
    assert t["dir"] == "rtl" and t["dir_reasons"] == ["direction: Gemini says rtl, page check says ltr"]
    assert p["direction_hint"] == "bi" and p["group"] == "ummalqura:E" and p["group_name"] == "issue E"


def test_direction_not_confirmed_and_unequal_rows_refused(batch):
    a = client("A")
    r = post(a, "e_t0", "accept", grid(), confirmed=False)
    assert r.status_code == 422 and "direction not confirmed" in r.json()["detail"]["problems"][0]
    bad = grid()
    bad["cells"] = bad["cells"][:3]
    r = post(a, "e_t0", "accept", bad)
    assert r.status_code == 422 and any("row 2 has 1 of 2" in p for p in r.json()["detail"]["problems"])
    assert batch.table("e_t0")["status"] == "needs_review"


def test_lines_saved(batch):
    g = grid()
    g["cells"][3] = cell(1, 1, "", lines=["١٧", " ", "(ريال)"])
    g["cells"][2] = cell(1, 0, "", lines=["محمد  أحمد"])
    assert post(client("A"), "e_t0", "accept", g).status_code == 200
    cells = {(c["r"], c["c"]): c for c in final(batch, "e_t0")["cells"]}
    assert cells[(1, 1)]["lines"] == ["١٧", "(ريال)"] and cells[(1, 1)]["text"] == "١٧ (ريال)"
    assert "lines" not in cells[(1, 0)] and cells[(1, 0)]["text"] == "محمد أحمد"
    h = client("A").post("/api/preview", json={"grid": g}).json()
    assert "<td>١٧<br>(ريال)</td>" in h["html"] and h["problems"] == []


def test_second_check(batch):
    a, b = client("A"), client("B")
    assert post(a, "e_t0", "accept", grid()).status_code == 200
    qa, qb = a.get("/api/queue").json(), b.get("/api/queue").json()
    assert (qa["first"], qa["second"]) == (2, 0) and (qb["first"], qb["second"]) == (2, 1)
    assert qb["pages"][0]["id"] == "E" and qb["pages"][0]["second"] == 1
    assert [t["job"] for t in a.get("/api/page/E").json()["tables"]] == ["wait", "first"]
    assert b.get("/api/page/E").json()["tables"][0]["job"] == "second"
    r = post(a, "e_t0", "confirm", grid())
    assert r.status_code == 409
    g = r3_review.mirrored(grid())
    g["cells"] = [{**c, "text": "١٨"} if c["text"] == "١٧" else c for c in g["cells"]]
    assert post(b, "e_t0", "save", g, confirmed=False).status_code == 200
    f = final(batch, "e_t0")
    assert f["by"] == "A" and f["edited_by"] == "B" and f["check_base"]["cells"][3]["text"] == "١٧"
    r = post(b, "e_t0", "confirm", {**g, "totals_row": True})
    assert r.status_code == 200, r.text
    f = final(batch, "e_t0")
    assert f["by"] == "A" and f["checked_by"] == "B" and "check_base" not in f and f["dir"] == "ltr"
    edits = {e["field"]: e for e in f["check_edits"]}
    assert edits["dir"]["old"] == "rtl" and edits["dir"]["new"] == "ltr"
    assert edits["text"] == {"r": 1, "c": 1, "field": "text", "old": "١٧", "new": "١٨"}
    assert edits["totals_row"]["new"] is True and len(f["check_edits"]) == 3
    qb = b.get("/api/queue").json()
    assert qb["second"] == 0 and a.get("/api/page/E").json()["tables"][0]["job"] == "done"


def test_second_check_structure_edit_and_train_page(batch):
    a, b = client("A"), client("B")
    post(a, "e_t1", "accept", grid())
    g = grid()
    g["cells"] = [cell(0, 0, "الاسم العدد", True, cs=2), cell(1, 0, "محمد"), cell(1, 1, "١٧")]
    assert post(b, "e_t1", "confirm", g).status_code == 200
    edits = final(batch, "e_t1")["check_edits"]
    assert [e["field"] for e in edits] == ["structure"] and 'colspan="2"' in edits[0]["new"]
    post(a, "t_t0", "accept", grid())
    assert b.get("/api/page/T").json()["tables"][0]["job"] == "done"
    assert post(b, "t_t0", "confirm", grid()).status_code == 200


def test_person_comes_from_the_people_file(batch, tmp_path):
    c = client("C")
    r = post(c, "e_t0", "accept", grid())
    assert r.status_code == 403 and "C is not in the people file" in r.json()["detail"]["problems"][0]
    assert batch.table("e_t0")["status"] == "needs_review"
    assert post(c, "e_t0", "save", grid(), confirmed=False).status_code == 200
    t = client("A").get("/api/page/T").json()["tables"][0]
    assert t["job"] == "first" and t["labeller"] is None and t["accepted_by"] == "model (rule)"
    (tmp_path / "people.yaml").write_text("A: L01\nB: L02\nmodel (rule): L03\n")
    t = client("A").get("/api/page/T").json()["tables"][0]
    assert t["job"] == "done" and t["labeller"] == "model (rule)"


def test_login_needed(batch):
    assert TestClient(r3_review.make_app("bt")).get("/api/queue").status_code == 401
