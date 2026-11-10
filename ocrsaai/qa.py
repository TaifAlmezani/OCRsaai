"""QA: a Gradio page for checking random accepted lines by hand, and the precision numbers
that push uses as its gate."""
from __future__ import annotations

import json
import math
import random
import time

import cv2

from ocrsaai.geometry import crop_quad
from ocrsaai.state import State

DONE_STATES = "('ACCEPTED','WRITTEN','UPLOADED')"


def wilson_lower(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d


def qa_stats(st: State) -> dict:
    total = st.db.execute(
        f"SELECT COUNT(*) FROM lines l JOIN pages p USING(image_id) WHERE p.state IN {DONE_STATES}"
    ).fetchone()[0]
    n, k = st.db.execute("SELECT COUNT(*), COALESCE(SUM(verdict),0) FROM qa").fetchone()
    return {"total_lines": total, "reviewed": n, "correct": k,
            "precision": (k / n) if n else 0.0, "wilson_lower_95": wilson_lower(k, n)}


def sample_line(st: State):
    rows = st.db.execute(
        f"""SELECT l.image_id, l.idx, l.quad, l.final_text, p.path, p.source FROM lines l
            JOIN pages p USING(image_id) LEFT JOIN qa q ON q.image_id=l.image_id AND q.idx=l.idx
            WHERE p.state IN {DONE_STATES} AND q.verdict IS NULL ORDER BY RANDOM() LIMIT 1""").fetchall()
    return rows[0] if rows else None


def app(cfg: dict, st: State):
    import gradio as gr

    def load():
        r = sample_line(st)
        s = qa_stats(st)
        hdr = (f"**Reviewed {s['reviewed']} / target {min(cfg['qa']['sample_lines'], s['total_lines'])}** · "
               f"precision {s['precision']:.4f} · Wilson 95% lower bound {s['wilson_lower_95']:.4f} · "
               f"gate {cfg['qa']['min_precision']}")
        if r is None:
            return None, "", hdr + "\n\nNo unreviewed lines left.", None
        img = cv2.imread(r["path"])
        crop = crop_quad(img, json.loads(r["quad"]), 12, 0)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        return crop, r["final_text"], hdr + f"\n\n`{r['source']}` line {r['idx']}", (r["image_id"], r["idx"])

    def mark(key, verdict):
        if key is not None:
            st.db.execute("INSERT OR REPLACE INTO qa VALUES(?,?,?,?)", (key[0], key[1], verdict, time.time()))
        return load()

    with gr.Blocks(title="OCR QA") as ui:
        gr.Markdown("### Is the label EXACTLY what the image shows? (letters, tashkeel, punctuation, spaces)")
        info = gr.Markdown()
        image = gr.Image(type="numpy", label="line crop", interactive=False)
        text = gr.Textbox(label="label", rtl=True, interactive=False, text_align="right")
        key = gr.State()
        with gr.Row():
            ok = gr.Button("✓ Correct", variant="primary")
            bad = gr.Button("✗ Wrong", variant="stop")
            skip = gr.Button("Skip")
        outs = [image, text, info, key]
        ok.click(lambda k: mark(k, 1), [key], outs)
        bad.click(lambda k: mark(k, 0), [key], outs)
        skip.click(lambda k: load(), [key], outs)
        ui.load(load, None, outs)
    return ui


def serve(cfg: dict, st: State) -> None:
    random.seed()
    app(cfg, st).launch(server_name="127.0.0.1", server_port=int(cfg["qa"]["port"]))
