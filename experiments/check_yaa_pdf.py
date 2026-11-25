"""Checks ي/ى against the PDF's own text layer for the lines where AIN-7B and Nuqta-4B differ only in
ي/ى (after the vote's normalization) and a third model sides with one of them. For every word that
differs, the word is looked up in the text the PDF holds inside the box (pypdfium2, box converted
from 200 DPI pixels to PDF points).
The text layer writes لا and the alef after ال in a different order, so both sides are compared
after removing alef and lam. A word counts as found only if exactly one spelling is in the text.

Runs on the host, because it needs the original PDF:
  PYTHONPATH=. uv run --with pypdfium2 --with pyyaml python experiments/check_yaa_pdf.py <pdf> <C> [<C> ...]
"""
import json
import os
import re
import sqlite3
import sys
import unicodedata
from pathlib import Path

import pypdfium2 as pdfium
import yaml

from ocrsaai.textnorm import normalize
from ocrsaai.vote import has_text

root = Path(os.environ["DATA_ROOT"])
pdf_path, models = sys.argv[1], sys.argv[2:]
VOTE = yaml.safe_load(open("config.yaml", encoding="utf-8"))["vote"]
HARAKAT = re.compile(r"[ً-ْ]")


def norm(t: str | None) -> str:
    t = normalize(t, VOTE)
    return t if has_text(t) else ""


def key(word: str) -> str:
    return re.sub("[الأإآ]", "", HARAKAT.sub("", word))


db = sqlite3.connect(root / "state.db")
rows = db.execute("SELECT l.image_id, l.idx, l.quad, l.a_text, p.source, p.width, p.height "
                  "FROM lines l JOIN pages p USING(image_id)").fetchall()
read = {m: json.loads((root / "reports" / f"diag_{m}.json").read_text(encoding="utf-8")) for m in ["ain"] + models}
doc = pdfium.PdfDocument(pdf_path)

for c in models:
    tally = {"C = AIN": [0, 0, 0], "C = Nuqta": [0, 0, 0]}
    for iid, idx, quad, nuqta, source, w, h in rows:
        k = f"{iid}|{idx}"
        a, b, z = norm(read["ain"].get(k)), norm(nuqta), norm(read[c].get(k))
        if a == b or a.replace("ى", "ي") != b.replace("ى", "ي") or z not in (a, b):
            continue
        page = doc[int(source.rsplit("=", 1)[-1]) - 1]
        pw, ph = page.get_size()
        q = json.loads(quad)
        xs, ys = [p[0] * pw / w for p in q], [p[1] * ph / h for p in q]
        text = page.get_textpage().get_text_bounded(left=min(xs), bottom=ph - max(ys) + 2,
                                                     right=max(xs), top=ph - min(ys) - 2)
        words = {key(t) for t in unicodedata.normalize("NFKC", text).split()}
        ya = yaa = 0
        for wa, wb in zip(a.split(), b.split()):
            if wa != wb:
                in_a, in_b = key(wa) in words, key(wb) in words
                if in_a != in_b:
                    ya += in_b and "ي" in wb
                    ya += in_a and "ي" in wa
                    yaa += in_a and "ى" in wa
                    yaa += in_b and "ى" in wb
        side = "C = AIN" if z == a else "C = Nuqta"
        t = tally[side]
        t[0] += 1
        t[1] += ya > 0 and yaa == 0
        t[2] += yaa > 0 and ya == 0
    print(f"C = {c}")
    for side, (n, ya, yaa) in tally.items():
        print(f"  {side:9s} lines {n:3d}   PDF has ي {ya:3d}   PDF has ى {yaa:3d}   not decided {n - ya - yaa:3d}")
