"""Images for docs/experiments-2026-11-10.md. Line crops are rendered from the original PDF at
300 DPI, so the dots of ي stay visible (the 200 DPI page images lose them when shrunk). The page
images show every box in the color of its majority-rule outcome with A = AIN-7B, B = Nuqta-4B and
C = gemini-4-argon: green, A and B agree; blue, C agrees with A or B; red, the box fails; gray, all
three read no text.

Runs on the host, because it needs the original PDF:
  PYTHONPATH=. uv run --with pypdfium2 --with pillow --with pyyaml python \
      experiments/make_samples_openrouter.py <pdf>
"""
import json
import os
import sqlite3
import sys
from pathlib import Path

import pypdfium2 as pdfium
import yaml
from PIL import Image, ImageDraw

from ocrsaai.textnorm import normalize
from ocrsaai.vote import has_text

LINES = [(63, 15), (59, 22), (25, 17), (36, 43), (67, 13), (65, 8), (49, 9), (54, 11), (27, 60)]
PAGES = [13]
COLORS = {"A=B": (40, 160, 70), "C": (40, 110, 220), "fail": (220, 40, 40), "none": (150, 150, 150)}

root = Path(os.environ["DATA_ROOT"])
out = Path(__file__).resolve().parents[1] / "docs" / "samples"
vote = yaml.safe_load(open("config.yaml", encoding="utf-8"))["vote"]
db = sqlite3.connect(root / "state.db")
doc = pdfium.PdfDocument(sys.argv[1])
read = {m: json.loads((root / "reports" / f"diag_{m}.json").read_text(encoding="utf-8")) for m in ("ain", "argon")}


def page_row(pno: int):
    return db.execute("SELECT image_id, path, width, height FROM pages WHERE source LIKE ?", (f"%={pno}",)).fetchone()


def norm(t):
    t = normalize(t, vote)
    return t if has_text(t) else ""


for pno, idx in LINES:
    iid, _, w, h = page_row(pno)
    q = json.loads(db.execute("SELECT quad FROM lines WHERE image_id=? AND idx=?", (iid, idx)).fetchone()[0])
    page = doc[pno - 1]
    pw, ph = page.get_size()
    xs, ys = [p[0] * pw / w for p in q], [p[1] * ph / h for p in q]
    crop = (max(0, min(xs) - 3), max(0, ph - max(ys) - 3), max(0, pw - max(xs) - 3), max(0, min(ys) - 3))
    page.render(scale=300 / 72, crop=crop).to_pil().convert("RGB").save(out / f"or_p{pno:02d}_box{idx}.jpg", quality=92)

for pno in PAGES:
    iid, path, _, _ = page_row(pno)
    img = Image.open(root / Path(path).relative_to("/data")).convert("RGB")
    draw = ImageDraw.Draw(img)
    for idx, quad, nuqta in db.execute("SELECT idx, quad, a_text FROM lines WHERE image_id=?", (iid,)):
        k = f"{iid}|{idx}"
        a, b, c = norm(read["ain"].get(k)), norm(nuqta), norm(read["argon"].get(k))
        if not (a or b or c):
            kind = "none"
        elif a == b:
            kind = "A=B"
        elif c in (a, b):
            kind = "C"
        else:
            kind = "fail"
        draw.polygon([tuple(p) for p in json.loads(quad)], outline=COLORS[kind], width=4)
    img.thumbnail((1100, 1600))
    img.save(out / f"or_p{pno:02d}.jpg", quality=88)
print("wrote", len(LINES), "line crops and", len(PAGES), "pages to", out)
