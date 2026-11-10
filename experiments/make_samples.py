"""Builds docs/samples/index.html and the images used in the report: one page per labeling
outcome, with every box drawn in the color of its vote result (green: all agree, red: disagree,
gray: all read no text, blue: not read by C because the page already failed at B). For each failed
box a crop is cut from the unmarked page. Runs in the core container:
experiments/core.sh make_samples.py [output folder]
"""
import html
import json
import sqlite3
import sys
from pathlib import Path

import cv2

from ocrsaai.config import load
from ocrsaai.textnorm import normalize
from ocrsaai.vote import has_text

DOC = "Agentic_AI_090725.V.pdf"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "docs" / "samples")
OUT.mkdir(parents=True, exist_ok=True)
cfg = load()
vc = cfg["vote"]
db = sqlite3.connect(cfg["paths"]["state_db"])
db.row_factory = sqlite3.Row

CASES = [
    (2, "Saved: blank page", "No detector found any text, so the page is kept as a \"no text\" example."),
    (17, "Saved: image page with text", "All 3 models read every box identically. Gray boxes were read as empty by all 3 (icons) and are ignored."),
    (9, "Dropped at C: 2 boxes out of 42", "Nuqta and AIN agreed on all 42 lines. Qwen3.5-9B misread 2 lines (لبنى for لتبني, تقنيات for تقنياته), so the whole page is dropped."),
    (6, "Dropped at C: 3 boxes out of 14", "Nuqta and AIN agreed on every line. Qwen3.5-9B differs on 3: tanween order (أولًا vs أولاً, same on screen, but the rule is strict), ذات for ذوات, and تعميم for تعظيم."),
    (7, "Dropped at C: 3 boxes out of 13", "Nuqta and AIN agreed on every box. Qwen3.5-9B wrote lowercase (ad, q for AD, Q) and read an icon as decorative symbols."),
    (4, "Dropped at B: Arabic text page", "Nuqta (A) and AIN (B) differ on several lines, mostly ي vs ى, tashkeel and single letters."),
    (76, "Dropped at B: English references page", "Even on English text, small differences (hyphens, URLs) drop the page."),
    (11, "Dropped at B: icon read as text", "One model reads letters in an icon while another reads nothing, so the box fails."),
]
GREEN, RED, GRAY, BLUE = (60, 170, 60), (40, 40, 230), (160, 160, 160), (200, 120, 0)
N = lambda s: normalize((s or "").strip(), vc)


def status(ln, stage_c):
    a, b, c = N(ln["a_text"]), N(ln["b_text"]), N(ln["c_text"])
    if not has_text(a) and not has_text(b) and (not stage_c or not has_text(c)):
        return "ignored"
    if a != b or (has_text(a) != has_text(b)):
        return "fail_B"
    if stage_c and ln["c_text"] is not None and (a != c or has_text(a) != has_text(c)):
        return "fail_C"
    if stage_c and ln["c_text"] is None:
        return "not_reached"
    return "agree"


def esc(t):
    return html.escape(t if t is not None else "(not read)").replace("\n", "⏎")


sections = []
for page, title, note in CASES:
    p = db.execute("SELECT * FROM pages WHERE source=?", (f"{DOC}#page={page}",)).fetchone()
    img = cv2.imread(p["path"])
    clean = img.copy()
    lines = db.execute("SELECT * FROM lines WHERE image_id=? ORDER BY idx", (p["image_id"],)).fetchall()
    stage_c = any(ln["c_text"] is not None for ln in lines)
    rows, counts = [], {"agree": 0, "ignored": 0, "fail_B": 0, "fail_C": 0, "not_reached": 0}
    for ln in lines:
        st = status(ln, stage_c)
        counts[st] += 1
        q = json.loads(ln["quad"])
        pts = [(int(x), int(y)) for x, y in q]
        col = {"agree": GREEN, "ignored": GRAY, "fail_B": RED, "fail_C": RED, "not_reached": BLUE}[st]
        for i in range(4):
            cv2.line(img, pts[i], pts[(i + 1) % 4], col, 4 if st.startswith("fail") else 3)
        x0, y0 = min(x for x, _ in pts), min(y for _, y in pts)
        cv2.putText(img, str(ln["idx"]), (max(0, x0 - 4), max(14, y0 - 4)), 0, 0.8, col, 2)
        if st.startswith("fail"):
            crop = clean[max(0, y0 - 8):max(y for _, y in pts) + 8, max(0, x0 - 8):max(x for x, _ in pts) + 8]
            cname = f"p{page:02d}_box{ln['idx']}.jpg"
            cv2.imwrite(str(OUT / cname), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append(f"<tr><td>{ln['idx']}</td><td><img class=crop src='{cname}'></td>"
                        f"<td dir=auto>{esc(ln['a_text'])}</td><td dir=auto>{esc(ln['b_text'])}</td>"
                        f"<td dir=auto>{esc(ln['c_text']) if stage_c else '—'}</td></tr>")
    h, w = img.shape[:2]
    small = cv2.resize(img, (1600, int(h * 1600 / w)), interpolation=cv2.INTER_AREA)
    name = f"p{page:02d}.jpg"
    cv2.imwrite(str(OUT / name), small, [cv2.IMWRITE_JPEG_QUALITY, 88])
    verdict = "SAVED" if p["state"] in ("WRITTEN", "ACCEPTED", "UPLOADED") else f"DROPPED ({p['drop_reason']})"
    summary = (f"{len(lines)} boxes: {counts['agree']} agree, {counts['ignored']} ignored (icons), "
               f"{counts['fail_B'] + counts['fail_C']} fail" + (f", {counts['not_reached']} not read by C" if counts['not_reached'] else ""))
    table = ("<table><tr><th>Box</th><th>Image</th><th>A: Nuqta-4B</th><th>B: AIN-7B</th><th>C: Qwen3.5-9B</th></tr>"
             + "".join(rows) + "</table>") if rows else ""
    sections.append(f"<section><h2>Page {page}: {html.escape(title)} <span class='{'ok' if verdict == 'SAVED' else 'bad'}'>{verdict}</span></h2>"
                    f"<p>{html.escape(note)}</p><p class=meta>{summary}</p>"
                    f"<a href='{name}' target=_blank><img class=page src='{name}'></a>{table}</section>")

doc = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Labeling Samples</title><style>
body{{font-family:system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:16px;background:#fafafa;color:#222}}
section{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:16px;margin:20px 0}}
img.page{{width:100%;max-width:700px;border:1px solid #ccc}} img.crop{{max-width:420px;max-height:70px}}
table{{border-collapse:collapse;width:100%;margin-top:12px;font-size:15px}} td,th{{border:1px solid #ddd;padding:6px;vertical-align:top}}
th{{background:#f0f0f0}} .ok{{color:#2a7a2a}} .bad{{color:#c0392b}} .meta{{color:#555}}
.legend span{{display:inline-block;padding:2px 8px;margin-right:8px;border-radius:4px;color:#fff}}
</style></head><body>
<h1>Labeling samples: one page per outcome</h1>
<p>Voters: A = Nuqta-4B, B = AIN-7B, C = Qwen3.5-9B. A page is saved only if every box gets the same reading from all three models.</p>
<p class=legend><span style="background:#3caa3c">all agree</span><span style="background:#e62828">disagree (drops page)</span>
<span style="background:#a0a0a0">all read empty (ignored)</span><span style="background:#0078c8">not read by C (page already failed at B)</span></p>
<p>Click a page image to open it full size. The table under each page shows only the boxes that failed.</p>
{''.join(sections)}</body></html>"""
(OUT / "index.html").write_text(doc, encoding="utf-8")
print("wrote", OUT / "index.html")
