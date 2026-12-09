"""r3_collect on small fake batches in a temp data root (no network, no real batch): drafts, final, reviews and
their diff, a missing or locked database, reruns, and the SAMA licence of the export."""
import hashlib
import json
import sqlite3

import cv2
import numpy as np
import pytest

from ocrsaai.tables import common, r3_collect, r3_export
from ocrsaai.tables.db import DB


def cell(r, c, text, th=False, **kw):
    return {"r": r, "c": c, "rs": 1, "cs": 1, "th": th, "text": text, **kw}


def machine():
    return {"dir": "rtl", "cells": [cell(0, 0, "البند", True, how="gemini only"),
                                    cell(0, 1, "القيمة", True, how="vote", readings={"gemini": "القيمة"}),
                                    cell(1, 0, "الصادرات", how="gemini only"),
                                    cell(1, 1, "120", how="gemini+pdf row", pdf_row={"verdict": "match"}),
                                    cell(2, 0, "الواردات", how="vote", readings={"gemini": "واردات"}),
                                    cell(2, 1, "75", how="gemini+pdf", pdf_row={"verdict": "differs"})]}


def stem_on(side, prefix):
    return next(f"{prefix}{i}" for i in range(200) if r3_export.draw(f"{prefix.split('_')[0]}:{prefix}{i}") == side)


@pytest.fixture
def root(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(common, "DATA", data)
    monkeypatch.setattr(common, "HOST_DATA", data)
    monkeypatch.setattr(r3_export, "DATA", data)
    monkeypatch.setattr(r3_export, "SPLITS", data / "tables" / "r3" / "splits.json")
    monkeypatch.setattr(r3_export, "MANIFEST", data / "none.jsonl")
    monkeypatch.setattr(r3_export, "PEOPLE", data / "people.yaml")
    (data / "tables" / "r3").mkdir(parents=True)
    (data / "people.yaml").write_text("A: L01\nB: L02\n")
    page = data / "page.png"
    cv2.imwrite(str(page), np.random.default_rng(1).integers(0, 255, (100, 200, 3), dtype=np.uint8))
    g_stem, s_stem = stem_on("train", "gastat_"), stem_on("train", "sama_")

    def batch(name, source, stem, tables, x=0):
        (data / "tables" / name).mkdir(parents=True)
        db = DB(data / "tables" / name / "tables.db")
        db.add_page({"id": f"{name}_P", "source": source, "pdf": str(data / f"{stem}.pdf"), "page": 3}, "ok",
                    image=str(page), size=[200, 100])
        for k, (tid, status, final, decided) in enumerate(tables):
            db.add_table(tid, f"{name}_P", k, [x + 15 * k, 0, x + 15 * k + 60, 50], "", 1.0)
            if decided:
                db.put(tid, "decided", True, {"grid": decided, "dir": "rtl", "clean": False})
            db.put(tid, "gemini", True, {}, usd=0.02)
            db.set_table(tid, status=status, flags=[{"kind": "structure", "note": "structure: sources disagree"},
                                                    {"kind": "gemini_only", "note": "2 cells"}],
                         **({"final": final} if final else {}))
        db.c.close()

    edited = machine()
    edited["cells"][2] = cell(1, 0, "صادرات")
    edited["cells"][1] = {**edited["cells"][1], "th": False}
    flipped = {"dir": "ltr", "cells": [{**c, "c": 1 - c["c"]} for c in machine()["cells"]]}
    grown = machine()
    grown["cells"] += [cell(3, 0, "المجموع"), cell(3, 1, "195")]
    batch("ba", "gastat", g_stem, [
        ("ba_t0", "needs_review", None, machine()),
        ("ba_t1", "reviewed", {**edited, "by": "A", "ts": 1796900000.0}, machine()),
        ("ba_t2", "skipped", None, None),
        ("ba_t3", "reviewed", {**machine(), "by": "model (rule)"}, machine()),
        ("ba_t4", "reviewed", {**flipped, "by": "A", "ts": 1796900100.0}, machine()),
        ("ba_t5", "needs_review", {**grown, "edited_by": "A", "edited_ts": 1796900200.0}, machine())])
    batch("bs", "sama", s_stem, [("bs_t0", "reviewed", {**grown, "by": "A", "ts": 1796900300.0}, machine())], x=120)
    return data


def run(data, *extra):
    return r3_collect.main(["--batches", "ba", "bs", "--out", str(data / "out"), *extra])


def rows(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def test_draft_final_and_reviews(root):
    m = run(root)
    out = root / "out"
    draft = {r["id"]: r for r in rows(out / "draft" / "r3_draft.jsonl")}
    assert sorted(draft) == ["R3_ba_t0", "R3_ba_t1", "R3_ba_t3", "R3_ba_t4", "R3_ba_t5", "R3_bs_t0"]
    assert [r["table"] for r in rows(out / "draft" / "no_label.jsonl")] == ["ba_t2"]
    assert {k for k, r in draft.items() if r["checked"]} == {"R3_ba_t1", "R3_ba_t4", "R3_bs_t0"}
    t0 = draft["R3_ba_t0"]
    assert t0["label_method"] == "model" and t0["labeller"] is None and t0["checked_by"] is None
    assert t0["cells"] == 6 and t0["cells_to_look_at"] == 4
    assert t0["structure_flags"] == ["structure: sources disagree"] and t0["flags"] == {"structure": 1,
                                                                                         "gemini_only": 1}
    assert draft["R3_ba_t1"]["labeller"] == "L01" and draft["R3_ba_t1"]["label_method"] == "model+person"
    assert "صادرات" in draft["R3_ba_t1"]["text"] and "المجموع" in draft["R3_ba_t5"]["text"]
    assert (out / "draft" / "images" / "R3_ba_t0.png").is_file() and (out / "draft" / "pages" / "ba_P.png").is_file()
    final = rows(out / "final" / "r3_tables.jsonl")
    assert sorted(r["id"] for r in final) == ["R3_ba_t1", "R3_ba_t4", "R3_bs_t0"]
    sama = next(r for r in final if r["id"] == "R3_bs_t0")
    assert sama["licence"] == r3_export.LICENCE["sama"] and "SAMA" in sama["licence"]
    assert sama["source_doc_type"] == "statistical_bulletin"
    assert m["final"]["check_exit"] == 0, (out / "final" / "check_report.md").read_text()
    assert (out / "final" / "export_report.md").is_file()
    assert f"# R3 check: {out / 'final'}\n" in (out / "final" / "check_report.md").read_text()
    rev = {r["table"]: r for r in rows(out / "reviews" / "reviews.jsonl")}
    assert sorted(rev) == ["ba_t1", "ba_t4", "bs_t0"]
    d1 = rev["ba_t1"]["diff"]
    assert (d1["cells_changed"], d1["header_cells_changed"], d1["direction_changed"], d1["structure_changed"]) == \
        (1, 1, False, False)
    assert rev["ba_t1"]["by"] == "A" and rev["ba_t1"]["labeller"] == "L01" and rev["ba_t1"]["saved_at"]
    d4 = rev["ba_t4"]["diff"]
    assert d4["direction_changed"] and d4["cells_changed"] == 0 and not d4["structure_changed"]
    assert rev["bs_t0"]["diff"]["structure_changed"] and rev["bs_t0"]["batch"] == "bs"
    assert (out / "reviews" / "db" / "ba.tables.db").is_file()
    assert m["per_batch"]["ba"]["counts"]["edited, not saved by a person"] == 2
    assert m["per_batch"]["ba"]["spend"] == {"gemini": 0.12} and m["per_batch"]["bs"]["in_final"] == 1
    assert m["draft"]["checked"] == {"not checked": 3, "checked": 3}
    assert "sama" in m["licence"] and (out / "MANIFEST.md").read_text().startswith("# R3 collected tables")


def tree(path):
    return {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(path.rglob("*")) if p.is_file() and p.name != "manifest.json"
            and p.name != "MANIFEST.md"}


def test_rerun_is_idempotent_and_keeps_replaced_versions(root):
    src = root / "tables" / "ba" / "tables.db"
    before = hashlib.sha256(src.read_bytes()).hexdigest()
    run(root)
    first = tree(root / "out")
    run(root)
    assert tree(root / "out") == first
    assert hashlib.sha256(src.read_bytes()).hexdigest() == before
    assert rows(root / "out" / "reviews" / "replaced.jsonl") == []
    db = DB(src)
    db.set_table("ba_t1", final={**machine(), "by": "A", "ts": 1796999999.0})
    db.c.close()
    run(root)
    old = rows(root / "out" / "reviews" / "replaced.jsonl")
    assert [(r["table"], r["diff"]["cells_changed"]) for r in old] == [("ba_t1", 1)]
    run(root)
    assert len(rows(root / "out" / "reviews" / "replaced.jsonl")) == 1
    assert not (root / "out.tmp").exists() and not (root / "out.old").exists()


def test_missing_batch_stops_and_leaves_the_folder(root):
    run(root)
    first = tree(root / "out")
    with pytest.raises(SystemExit) as e:
        r3_collect.main(["--batches", "ba", "nope", "--out", str(root / "out")])
    assert "batch nope has no database" in str(e.value)
    assert tree(root / "out") == first and not (root / "out.tmp").exists()


def test_locked_batch_gives_a_clear_message(root):
    path = root / "tables" / "lk" / "tables.db"
    path.parent.mkdir()
    con = sqlite3.connect(str(path))
    con.execute("CREATE TABLE tables (id TEXT)")
    con.commit()
    con.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(SystemExit) as e:
            r3_collect.main(["--batches", "lk", "--out", str(root / "out"), "--timeout", "0.2"])
        assert "cannot read the database of batch lk" in str(e.value) and "locked" in str(e.value)
    finally:
        con.rollback()
        con.close()


def test_batches_come_from_the_setting(root, monkeypatch):
    monkeypatch.setattr(r3_collect, "settings", lambda: {"batches": ["bs"], "out": "coll"})
    m = r3_collect.main([])
    assert m["batches"] == ["bs"] and (root / "coll" / "manifest.json").is_file()


def test_refuses_a_folder_it_did_not_make(root):
    (root / "out").mkdir()
    (root / "out" / "mine.txt").write_text("x")
    with pytest.raises(SystemExit, match="holds no earlier collect"):
        run(root)
