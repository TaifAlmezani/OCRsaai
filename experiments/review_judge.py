"""Review page (Gradio) for the lines the VLM judge flagged (judge_openrouter.py): the judge read the
line differently from both Nuqta-4B and AIN-7B. Pages come in order of fewest flagged lines still to
label first, and a page is saved as soon as all its flagged lines have a label.

  experiments/core.sh review_judge.py <judge> [--second <judge 2>] [--config <config.yaml> ...]
  then open http://127.0.0.1:7860

--config takes one or more test folders' config.yaml (container paths, e.g.
/data/doc3_aub/config.yaml /data/doc4_aub/config.yaml); without it the folder of $OCR_CONFIG is
used. Pages of all folders go in one queue; each folder keeps its own labels and page states.

Each line shows the line image, the page with the box marked, Nuqta's and AIN's readings, the
judge's answer and, with --second, the second judge's answer (where that folder has one). When both
judges wrote the same text, the label box is filled with it and marked "both judges agree";
otherwise it is filled with the first judge's answer. Edit the label if it is wrong, then save.

Labels go to <folder>/reports/review_<judge>.json as
{"<image_id>|<idx>": {"text": ..., "choice": "A"|"B"|"judge"|"judge2"|"edited", "by": ..., "ts": ...}}.

Login: if REVIEW_USERS is set in .env ("name:password,name2:password2"), the page asks for a login and
every label records who saved it ("by"). Use this whenever the page is reachable from outside
(e.g. through a tunnel). Several reviewers can work at once: a line someone has open is skipped
for the others for 10 minutes.

Saving a page: every line gets its label (lines where Nuqta = AIN: that text; lines where the judge
picked Nuqta or AIN: that reading; flagged lines: the reviewed label), then paragraphs and reading
order are built and the page state becomes ACCEPTED, so `write` puts it in Parquet. Pages with no
flagged line are saved when the page starts. Pages where a line has no reading are left out.
Relabeling a line on a saved page saves it again.
Several test folders can share one queue; pages with the fewest lines left to label come first.
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2

from ocrsaai.config import load
from ocrsaai.finalize import finalize_page
from ocrsaai.geometry import crop_quad
from ocrsaai.state import ACCEPTED, State
from ocrsaai.textnorm import normalize

DONE = ("ACCEPTED", "WRITTEN", "UPLOADED")


class Folder:
    def __init__(self, cfg_path: str, judge: str, second: str | None):
        self.name = Path(cfg_path).parent.name
        self.cfg = load(cfg_path)
        self.vc = self.cfg["vote"]
        rep = Path(self.cfg["paths"]["reports"])
        self.judged = json.loads((rep / f"judge_{judge}.json").read_text(encoding="utf-8"))
        f2 = rep / f"judge_{second}.json"
        self.second = json.loads(f2.read_text(encoding="utf-8")) if second and f2.exists() else {}
        self.review_file = rep / f"review_{judge}.json"
        self.reviews = json.loads(self.review_file.read_text(encoding="utf-8")) if self.review_file.exists() else {}
        st = State(self.cfg["paths"]["state_db"])
        self.pages = {r["image_id"]: dict(r) for r in st.db.execute("SELECT image_id, source, path, state FROM pages")}
        self.quads = {f"{r['image_id']}|{r['idx']}": json.loads(r["quad"])
                      for r in st.db.execute("SELECT image_id, idx, quad FROM lines")}
        st.db.close()
        self.by_page: dict[str, list[str]] = {}
        for k in self.judged:
            self.by_page.setdefault(k.split("|")[0], []).append(k)
        self.flags = {p: sorted((k for k in ks if self.judged[k]["status"] == "flag"), key=lambda k: int(k.split("|")[1]))
                      for p, ks in self.by_page.items()}
        self.page_ids = [p for p, ks in self.by_page.items() if all(self.judged[k]["status"] != "missing" for k in ks)]

    def save_page(self, p: str) -> None:
        texts = {}
        for k in self.by_page[p]:
            r, idx = self.judged[k], int(k.split("|")[1])
            texts[idx] = self.reviews[k]["text"] if r["status"] == "flag" else \
                {"agree": r["a"], "judge_A": r["a"], "judge_B": r["b"]}[r["status"]]
        st = State(self.cfg["paths"]["state_db"])
        try:
            lines = [dict(x) for x in st.lines(p)]
            with st.tx():
                n_text, direction = finalize_page(st, p, lines, self.vc, texts)
                st.set_state(p, ACCEPTED, n_lines=n_text, direction=direction)
        finally:
            st.db.close()
        self.pages[p]["state"] = ACCEPTED


def main() -> None:
    import gradio as gr

    ap = argparse.ArgumentParser()
    ap.add_argument("judge")
    ap.add_argument("--second")
    ap.add_argument("--config", nargs="+", default=[os.environ.get("OCR_CONFIG", "config.yaml")])
    a = ap.parse_args()

    folders = {f.name: f for f in (Folder(c, a.judge, a.second) for c in a.config)}
    first = next(iter(folders.values()))
    page_order = sorted(((f, p) for f in folders.values() for p in f.page_ids),
                        key=lambda fp: (sum(k not in fp[0].reviews for k in fp[0].flags[fp[1]]),
                                        fp[0].pages[fp[1]]["source"]))
    keys = [(f.name, k) for f, p in page_order for k in f.flags[p]]
    n_pages = len(page_order)

    def same(x, y, vc) -> bool:
        return x is not None and y is not None and normalize(" ".join(x.split()), vc) == normalize(" ".join(y.split()), vc)

    for f, p in page_order:
        if not f.flags[p] and f.pages[p]["state"] not in DONE:
            f.save_page(p)

    def header() -> str:
        saved = sum(f.pages[p]["state"] in DONE for f, p in page_order)
        labeled = sum(k in folders[n].reviews for n, k in keys)
        return f"**Pages saved {saved} / {n_pages}** · flagged lines labeled {labeled} / {len(keys)}"

    def suggestion(f: Folder, k: str) -> tuple[str, str]:
        j1 = f.judged[k]["answer"] or ""
        j2 = (f.second.get(k) or {}).get("answer")
        if j2 is not None and same(j1, j2, f.vc):
            return j1, "both judges agree"
        return j1, ("judges differ" if j2 is not None else "")

    claims: dict[tuple[str, str], tuple[str, float]] = {}
    CLAIM_S = 600

    def user_of(request) -> str:
        return getattr(request, "username", None) or "local"

    def free(key: tuple[str, str], who: str) -> bool:
        c = claims.get(key)
        return key[1] not in folders[key[0]].reviews and (c is None or c[0] == who or time.time() - c[1] > CLAIM_S)

    def show(i: int, who: str = "local"):
        if not keys:
            return 0, header() + "\n\nNo flagged lines.", None, None, "", "", "", "", ""
        i = max(0, min(i, len(keys) - 1))
        name, k = keys[i]
        f = folders[name]
        claims[keys[i]] = (who, time.time())
        r, p = f.judged[k], k.split("|")[0]
        pg = f.pages[p]
        img = cv2.imread(pg["path"])
        crop = cv2.cvtColor(crop_quad(img, f.quads[k], 12, 0), cv2.COLOR_BGR2RGB)
        page = img.copy()
        xs, ys = [q[0] for q in f.quads[k]], [q[1] for q in f.quads[k]]
        cv2.rectangle(page, (int(min(xs)) - 6, int(min(ys)) - 6), (int(max(xs)) + 6, int(max(ys)) + 6), (0, 0, 255), 4)
        page = cv2.cvtColor(page, cv2.COLOR_BGR2RGB)
        done = f.reviews.get(k)
        text, note = suggestion(f, k)
        n_in_page = f.flags[p].index(k) + 1
        info = (f"{header()}\n\n`{pg['source']}` ({'saved' if pg['state'] in DONE else 'not saved yet'}) · "
                f"flagged line {n_in_page} of {len(f.flags[p])} on this page · box {k.split('|')[1]}"
                + (f" · **{note}**" if note else "")
                + (f" · already labeled ({done['choice']}, by {done.get('by', '?')})" if done else "")
                + f"\n\nLine before: {r.get('prev')}  \nLine after: {r.get('next')}")
        j2 = (f.second.get(k) or {}).get("answer") or ""
        return i, info, crop, page, r["a"] or "", r["b"] or "", r["answer"] or "", j2, done["text"] if done else text

    def pick(i: int, edited: str, choice: str, who: str):
        name, k = keys[i]
        f = folders[name]
        r = f.judged[k]
        options = {"A": r["a"], "B": r["b"], "judge": r["answer"], "judge2": (f.second.get(k) or {}).get("answer")}
        if choice == "edited":
            text = edited
            choice = next((c for c in ("judge", "judge2", "A", "B") if options[c] is not None and text == options[c]), "edited")
        else:
            text = options[choice] or ""
        f.reviews[k] = {"text": text, "choice": choice, "by": who, "ts": time.time()}
        f.review_file.write_text(json.dumps(f.reviews, ensure_ascii=False, indent=0), encoding="utf-8")
        p = k.split("|")[0]
        if all(x in f.reviews for x in f.flags[p]):
            f.save_page(p)
        nxt = next((j for j in range(i + 1, len(keys)) if free(keys[j], who)),
                   next((j for j in range(len(keys)) if free(keys[j], who)), min(i + 1, len(keys) - 1)))
        return show(nxt, who)

    with gr.Blocks(title="Judge review") as ui:
        gr.Markdown("### Is the label EXACTLY what the line shows? (letters, dots, tashkeel, punctuation, spaces)")
        idx = gr.State(0)
        info = gr.Markdown()
        crop = gr.Image(type="numpy", label="line", interactive=False)
        edit = gr.Textbox(label="Label to save (edit if wrong)", rtl=True, text_align="right")
        with gr.Row():
            save = gr.Button("✓ Save label", variant="primary")
            use_a = gr.Button("Use Nuqta")
            use_b = gr.Button("Use AIN")
        with gr.Row():
            prev = gr.Button("← Previous")
            nxt = gr.Button("Next →")
        j = gr.Textbox(label="Judge 1", rtl=True, interactive=False, text_align="right")
        j2 = gr.Textbox(label="Judge 2", rtl=True, interactive=False, text_align="right",
                        visible=any(f.second for f in folders.values()))
        na = gr.Textbox(label="Nuqta-4B", rtl=True, interactive=False, text_align="right")
        nb = gr.Textbox(label="AIN-7B", rtl=True, interactive=False, text_align="right")
        page = gr.Image(type="numpy", label="page (box in red)", interactive=False)
        outs = [idx, info, crop, page, na, nb, j, j2, edit]

        def on_save(i, e, request: gr.Request):
            return pick(i, e, "edited", user_of(request))

        def on_a(i, e, request: gr.Request):
            return pick(i, e, "A", user_of(request))

        def on_b(i, e, request: gr.Request):
            return pick(i, e, "B", user_of(request))

        def on_prev(i, request: gr.Request):
            return show(i - 1, user_of(request))

        def on_next(i, request: gr.Request):
            return show(i + 1, user_of(request))

        def on_load(request: gr.Request):
            who = user_of(request)
            return show(next((n for n, k in enumerate(keys) if free(k, who)), 0), who)

        save.click(on_save, [idx, edit], outs)
        use_a.click(on_a, [idx, edit], outs)
        use_b.click(on_b, [idx, edit], outs)
        prev.click(on_prev, [idx], outs)
        nxt.click(on_next, [idx], outs)
        ui.load(on_load, None, outs)
    users = [tuple(u.split(":", 1)) for u in os.environ.get("REVIEW_USERS", "").split(",") if ":" in u]
    ui.queue(default_concurrency_limit=1)
    ui.launch(server_name="127.0.0.1", server_port=int(first.cfg["qa"]["port"]), auth=users or None,
              auth_message="OCR review: log in with the name and password you were given.")


if __name__ == "__main__":
    main()
