"""Picks N pages at random from every PDF in a folder and saves them as PNG images, so a test can
run on a sample of a large collection instead of ingesting every page.

  experiments/core.sh sample_pages.py <pdf folder> <output folder> [--n 100] [--seed 0] [--dpi 200]
                                      [--exclude <other sample.json> ...]

Every page of every PDF has the same chance of being picked (so longer books give more pages).
Images are named <pdf name>_p<page number, from 1>.png and rendered at the same DPI as the
pipeline's ingest. A list of the picked pages is written to <output folder>/sample.json.
PNG is used so the image is not JPEG-compressed twice (ingest saves its own JPEG).
--exclude leaves out the pages picked in earlier samples, so two tests never share a page.
"""
import argparse
import json
import random
from pathlib import Path

import pypdfium2 as pdfium


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()

    pdfs = sorted(Path(a.src).rglob("*.pdf"))
    skip = {(x["pdf"], x["page"]) for f in a.exclude
            for x in json.loads(Path(f).read_text(encoding="utf-8"))["picked"]}
    pages = []
    for p in pdfs:
        n = len(pdfium.PdfDocument(str(p)))
        pages += [(p, i) for i in range(n) if (p.name, i + 1) not in skip]
    picked = sorted(random.Random(a.seed).sample(pages, a.n), key=lambda t: (t[0].name, t[1]))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    listing = []
    for p, i in picked:
        name = f"{p.stem}_p{i + 1:04d}.png"
        pdfium.PdfDocument(str(p))[i].render(scale=a.dpi / 72).to_pil().convert("RGB").save(out / name)
        listing.append({"file": name, "pdf": p.name, "page": i + 1})
    (out / "sample.json").write_text(json.dumps({"pdfs": len(pdfs), "pages_total": len(pages),
                                                 "excluded": len(skip), "seed": a.seed, "dpi": a.dpi,
                                                 "picked": listing},
                                                indent=1), encoding="utf-8")
    print(f"{len(pdfs)} PDFs, {len(pages)} pages, picked {len(listing)} -> {out}")


if __name__ == "__main__":
    main()
