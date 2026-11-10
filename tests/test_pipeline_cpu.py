"""End-to-end test on CPU without real models:
ingest -> fake detection -> passes A/B/C with a fake VLM -> write -> load back with datasets.

The fake page has 3 boxes: 0 and 1 are text lines, 2 is an icon found by det2. The box index is
painted into each box's top-left corner so the fake VLM knows which box it is reading. In the
vote test, C first disagrees on one line (ي vs ى), so the page must be dropped; after a reset
C agrees and both pages are accepted. The icon box is read as no text and left out.

test_phash_match_needs_pixel_match is a real case: pages 52 and 79 of the first PDF had a phash
distance of 4 but are different pages, so the pixel check has to decide.
"""
import asyncio
import json

import datasets as hfd
import numpy as np
from PIL import Image

from ocrsaai import vlm_pass
from ocrsaai.ingest import ingest
from ocrsaai.state import ACCEPTED, DETECTED, DROPPED, INGESTED, WRITTEN, State
from ocrsaai.writer import write


def _make_pdf(path, n=3):
    pages = []
    for i in range(n):
        a = np.full((400, 300, 3), 255, np.uint8)
        a[50 + i * 40: 70 + i * 40, 30:270] = 0
        pages.append(Image.fromarray(a))
    pages[0].save(path, "PDF", save_all=True, append_images=pages[1:] + [pages[0]])


def test_ingest_dedup_and_idempotent(tmp_path, cfg):
    pdf = tmp_path / "in" / "doc.pdf"
    pdf.parent.mkdir()
    _make_pdf(pdf)
    st = State(cfg["paths"]["state_db"])
    s = ingest([pdf], pdf.parent, cfg, st)
    assert s["new"] == 3 and s["duplicate"] == 1
    s = ingest([pdf], pdf.parent, cfg, st)
    assert s["new"] == 0 and s["skipped_existing"] == 4
    assert st.counts()[INGESTED] == 3


def test_phash_match_needs_pixel_match(tmp_path, cfg):
    import io
    from ocrsaai.ingest import pixel_diff
    a = np.full((400, 300, 3), 255, np.uint8); a[50:70, 30:270] = 0
    b = np.full((400, 300, 3), 255, np.uint8); b[90:110, 30:270] = 0
    ia, ib = Image.fromarray(a), Image.fromarray(b)
    buf = io.BytesIO(); ia.save(buf, "JPEG", quality=60)
    assert pixel_diff(ia, Image.open(buf)) <= 0.01
    assert pixel_diff(ia, ib) > 0.01
    pdf = tmp_path / "in" / "doc.pdf"
    pdf.parent.mkdir()
    _make_pdf(pdf)
    cfg["ingest"]["dedup_hamming"] = 64
    s = ingest([pdf], pdf.parent, cfg, State(cfg["paths"]["state_db"]))
    assert s["new"] == 3 and s["duplicate"] == 1


ANSWERS = {
    "nuqta": {0: "السطر الأول", 1: "السطر الثاني", 2: ""},
    "ain":   {0: "السطر الأول", 1: "السطر الثاني", 2: "•"},
    "qwen35": {0: "السطر الأول", 1: "السطر الثاني", 2: ""},
}


class FakeRec:
    current_box: dict = {}

    def __init__(self, vcfg, vlm_cfg):
        self.name = vcfg["served_name"]

    async def wait_ready(self, s):
        return None

    async def recognize_one(self, img, max_tokens):
        idx = int(img[0, 0, 0])
        return FakeRec.override.get((self.name, idx), ANSWERS[self.name][idx])

    async def close(self):
        return None


def _detect_fake(st, iid, path):
    img = np.array(Image.open(path))
    boxes = [([[30, 100], [270, 100], [270, 120], [30, 120]], "det1"),
             ([[30, 20], [270, 20], [270, 40], [30, 40]], "det1"),
             ([[100, 300], [130, 300], [130, 330], [100, 330]], "det2")]
    for i, (q, _) in enumerate(boxes):
        img[q[0][1] - 4: q[0][1] + 6, q[0][0] - 4: q[0][0] + 6] = i
    Image.fromarray(img).save(path, quality=100)
    with st.tx() as db:
        db.executemany("INSERT INTO lines(image_id, idx, quad, kind) VALUES(?,?,?,?)",
                       [(iid, i, json.dumps(q), k) for i, (q, k) in enumerate(boxes)])
        db.execute("INSERT INTO blocks VALUES(?,?,?,?,?)", (iid, 0, json.dumps([20, 10, 260, 120]), "text", 0.9))
        st.set_state(iid, DETECTED, n_lines=3)


def test_vote_flow_and_write(tmp_path, cfg, monkeypatch):
    pdf = tmp_path / "in" / "doc.pdf"
    pdf.parent.mkdir()
    _make_pdf(pdf, 3)
    st = State(cfg["paths"]["state_db"])
    ingest([pdf], pdf.parent, cfg, st)
    rows = st.pages_in(INGESTED, 10)
    good, bad, blank = rows[0], rows[1], rows[2]
    for r in (good, bad):
        _detect_fake(st, r["image_id"], r["path"])
    st.set_state(blank["image_id"], ACCEPTED, n_lines=0, direction=None)

    monkeypatch.setattr(vlm_pass, "VLLMRec", FakeRec)
    cfg["crop"]["vlm_min_height"] = 0
    FakeRec.override = {}
    for stage in ("A", "B"):
        asyncio.run(vlm_pass.run_stage(cfg, st, stage))
    FakeRec.override = {("qwen35", 1): "السطر الثانى"}
    asyncio.run(vlm_pass.run_stage(cfg, st, "C", max_pages=1))
    assert st.db.execute("SELECT state FROM pages WHERE image_id=?", (good["image_id"],)).fetchone()[0] == DROPPED
    FakeRec.override = {}
    st.set_state(good["image_id"], "B_DONE")
    asyncio.run(vlm_pass.run_stage(cfg, st, "C"))
    states = {r["image_id"]: r["state"] for r in st.db.execute("SELECT image_id, state FROM pages")}
    assert states[good["image_id"]] == ACCEPTED and states[bad["image_id"]] == ACCEPTED

    lines = st.db.execute("SELECT idx, is_text, final_text, order_idx FROM lines WHERE image_id=? ORDER BY idx",
                          (good["image_id"],)).fetchall()
    assert [(r[0], r[1]) for r in lines] == [(0, 1), (1, 1), (2, 0)]
    assert lines[1][3] == 0 and lines[0][3] == 1

    out = write(cfg, st)
    assert out["pages"] == 3 and st.counts()[WRITTEN] == 3
    ds = hfd.load_dataset("parquet", data_files=str(tmp_path / "out_dir" / "data" / "*.parquet"), split="train")
    recs = {r["image_id"]: r for r in ds}
    r = recs[good["image_id"]]
    assert r["image"].size == (r["width"], r["height"])
    assert [lb["text"] for lb in r["line_bboxes"]] == ["السطر الثاني", "السطر الأول"]
    assert r["line_bboxes"][0]["bbox"] == [30, 20, 240, 20]
    assert r["relation_graph"] == [[[0], [1]]]
    assert r["langs"] == ["ar"] and r["direction"] == "rtl"
    assert r["meta"]["voters"]["A"] == cfg["voters"]["A"]["model"]
    assert recs[blank["image_id"]]["line_bboxes"] == []
    assert (tmp_path / "out_dir" / "README.md").exists()
