"""Builds the PDF report from a Markdown file in docs/ (default: the 2026-11-09 report).

Runs on the host, not in a container:
  uv run --with markdown --with beautifulsoup4 python experiments/build_pdf.py [report.md] [out.pdf]

The first line of the Markdown is the title and the second the subtitle. A paragraph holding only
an image becomes a numbered figure captioned with the section heading above it. In tables whose
second column is "Line", each line image gets its own full-width row above the readings, so the
crops stay readable on paper. The page is printed with a headless Chromium browser (Brave, Chrome
or Chromium) and the temporary HTML file is removed afterwards.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import markdown
from bs4 import BeautifulSoup

DOCS = Path(__file__).resolve().parents[1] / "docs"
MD = Path(sys.argv[1]) if len(sys.argv) > 1 else DOCS / "experiments-2026-11-09.md"
PDF = Path(sys.argv[2]) if len(sys.argv) > 2 else DOCS / "OCR-labeling-results-2026-11-09.pdf"
OUT = MD.parent / "_print_report.html"

src = open(MD, encoding="utf-8").read()
title_line, rest = src.split("\n", 1)
title = title_line.lstrip("# ").strip()
subtitle, body_md = rest.strip().split("\n", 1)
body = markdown.markdown(body_md, extensions=["tables", "sane_lists"])
soup = BeautifulSoup(body, "html.parser")

for td in soup.find_all("td"):
    td["dir"] = "auto"

fig_no = 0
for p in soup.find_all("p"):
    kids = [k for k in p.children if not (isinstance(k, str) and not k.strip())]
    if len(kids) == 1 and getattr(kids[0], "name", None) == "img":
        fig_no += 1
        img = kids[0]
        h3 = p.find_previous("h3")
        cap = h3.get_text().split(" ", 1)[1] if h3 else ""
        fig = soup.new_tag("figure")
        img["class"] = "pageimg"
        del img["width"]
        fig.append(img.extract())
        fc = soup.new_tag("figcaption")
        fc.string = f"Figure {fig_no}. {cap}"
        fig.append(fc)
        p.replace_with(fig)

for t in soup.find_all("table"):
    ths = t.thead.find_all("th")
    if len(ths) < 2 or ths[1].get_text().strip() != "Line":
        continue
    ths[1].decompose()
    ncols = len(ths) - 1
    for tr in list(t.tbody.find_all("tr", recursive=False)):
        tds = tr.find_all("td", recursive=False)
        img = tds[1].extract().find("img")
        w = int(img.get("width", 320))
        del img["width"]
        img["style"] = f"width:{min(100, w / 320 * 100):.0f}%"
        box = tds[0].extract()
        box["rowspan"] = "2"
        box["class"] = "boxno"
        row = soup.new_tag("tr", attrs={"class": "imgrow"})
        row.append(box)
        cell = soup.new_tag("td", attrs={"colspan": str(ncols - 1), "class": "imgcell"})
        cell.append(img)
        row.append(cell)
        tr.insert_before(row)
    t["class"] = "examples"

html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>{title}</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;0,8..60,700;1,8..60,400&family=Noto+Naskh+Arabic:wght@400;600;700&family=Source+Code+Pro:wght@400&display=swap">
<style>
@page {{
  size: A4; margin: 22mm 20mm 22mm 20mm;
  @top-right {{ content: "{title}"; font: 8pt "Source Serif 4", serif; color: #555; }}
  @bottom-center {{ content: counter(page) " / " counter(pages); font: 8.5pt "Source Serif 4", serif; color: #555; }}
}}
@page :first {{ @top-right {{ content: none; }} }}
html {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
body {{ margin: 0; color: #111; background: #fff;
  font: 10.5pt/1.5 "Source Serif 4", "Noto Naskh Arabic", Georgia, "Times New Roman", serif; }}
:lang(ar), [dir="rtl"] {{ font-family: "Noto Naskh Arabic", "Source Serif 4", serif; }}
h1 {{ font-size: 21pt; font-weight: 700; line-height: 1.2; margin: 0 0 3mm; }}
.subtitle {{ font-size: 11pt; color: #444; margin: 0 0 4mm; padding-bottom: 4mm; border-bottom: 0.8pt solid #111; }}
h2 {{ font-size: 13.5pt; font-weight: 700; margin: 8mm 0 2.5mm; break-after: avoid; }}
h3 {{ font-size: 11pt; font-weight: 600; font-style: italic; margin: 6mm 0 2mm; break-after: avoid; }}
p, li {{ margin: 0 0 2.5mm; }}
ul, ol {{ padding-left: 6mm; margin: 0 0 3mm; }}
code {{ font: 9pt "Source Code Pro", monospace; }}
table {{ border-collapse: collapse; width: 100%; margin: 3mm 0 5mm; font-size: 9pt; line-height: 1.35;
  border-top: 1.1pt solid #111; border-bottom: 1.1pt solid #111; }}
thead th {{ border-bottom: 0.6pt solid #111; font-weight: 600; text-align: start; padding: 3px 6px; vertical-align: bottom; }}
td {{ padding: 3px 6px; vertical-align: top; text-align: start; font-variant-numeric: tabular-nums; }}
tr, figure, img {{ break-inside: avoid; }}
thead {{ display: table-header-group; }}
table.examples tr.imgrow td {{ border-top: 0.4pt solid #bbb; padding-top: 5px; }}
table.examples tr.imgrow:first-child td {{ border-top: 0; }}
td.boxno {{ width: 9mm; font-weight: 600; }}
table.examples {{ font-size: 10pt; }}
table.examples td[dir="auto"] {{ font-size: 10.5pt; line-height: 1.6; }}
td.imgcell {{ padding: 4px 6px 6px; }}
td.imgcell img {{ max-width: 100%; height: auto; display: block; border: 0.4pt solid #999; }}
tr.imgrow {{ break-after: avoid; }}
figure {{ margin: 3mm 0 5mm; text-align: center; }}
figure img.pageimg {{ display: block; margin: 0 auto; max-width: 100%; max-height: 150mm; width: auto; height: auto; object-fit: contain; border: 0.4pt solid #999; }}
figcaption {{ font-size: 9pt; font-style: italic; color: #333; margin-top: 1.5mm; }}
strong {{ font-weight: 700; }}
</style></head><body>
<h1>{title}</h1>
<p class="subtitle">{subtitle.strip()}</p>
{soup}
</body></html>"""
OUT.write_text(html, encoding="utf-8")
browser = next((b for b in ("brave-browser", "google-chrome", "chromium", "chromium-browser") if shutil.which(b)), None)
if browser is None:
    raise SystemExit(f"No Chromium browser found. Open {OUT} in a browser and print it to PDF.")
subprocess.run([browser, "--headless=new", "--no-pdf-header-footer", f"--print-to-pdf={PDF}", OUT.as_uri()],
               check=True, capture_output=True)
OUT.unlink()
print(f"wrote {PDF} ({fig_no} figures, {len(soup.select('table.examples'))} example tables)")
