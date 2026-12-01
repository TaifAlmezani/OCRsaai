"""Shared paths, page records and table boxes for the table pipeline.

DATA_ROOT (host path of the data drive) comes from .env. A batch lives in DATA_ROOT/tables/<batch>/:
pages.jsonl (the picked pages), tables.db (state of every table), crops/, review/, out/.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load_env() -> None:
    env = REPO / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()
DATA = Path(os.environ.get("DATA_ROOT", "/media/wakeb/D/OCRsaai"))
HOST_DATA = DATA
if not DATA.exists() and Path("/data/state.db").exists():  # inside a container DATA_ROOT is mounted at /data
    DATA = Path("/data")
MINING = DATA / "mining"
SOURCES = {"gastat": MINING / "gastat", "ummalqura": MINING / "ummalqura"}


def batch_dir(batch: str) -> Path:
    d = DATA / "tables" / batch
    d.mkdir(parents=True, exist_ok=True)
    return d


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_cfg(batch: str, sets: list[str] | None = None, save: bool = True) -> dict:
    """tables.yaml, then DATA_ROOT/tables/<batch>/config.yaml, then --set section.key=value overrides.
    The result is written to the batch folder as config.used.yaml so a run can be traced to its settings."""
    import yaml
    cfg = yaml.safe_load(open(REPO / "tables.yaml"))
    over = batch_dir(batch) / "config.yaml"
    if over.exists():
        cfg = _merge(cfg, yaml.safe_load(open(over)) or {})
    for s in sets or []:
        key, val = s.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    if save:
        (batch_dir(batch) / "config.used.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    return cfg


def add_cfg_args(ap) -> None:
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="override one setting of tables.yaml for this run")


def to_data_rel(pdf: str) -> str:
    p = str(pdf)
    for root in (str(HOST_DATA).rstrip("/") + "/", str(DATA).rstrip("/") + "/", "/data/"):
        if p.startswith(root):
            return p[len(root):]
    return p


def local(p: str) -> Path:
    """A path written on the host (or in a container) as a path that works here."""
    return DATA / to_data_rel(p)


def dedupe_boxes(boxes: list[list[float]], thr: float = 0.5) -> list[list[float]]:
    """Drop a box when more than thr of its area lies inside a larger kept box (the layout model
    often returns a table twice, once whole and once in parts)."""
    boxes = sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    kept: list[list[float]] = []
    for b in boxes:
        a = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
        if any(max(0, min(b[2], k[2]) - max(b[0], k[0])) * max(0, min(b[3], k[3]) - max(b[1], k[1])) / a > thr
               for k in kept):
            continue
        kept.append(b)
    return kept


@dataclass
class Page:
    id: str
    source: str
    pdf: str          # absolute host path
    page: int         # 1-based
    rec: dict         # the row from mining/<source>/pages.jsonl (source tags, text layer, ...)
    lw: int           # layout image size (the layout scan's own render)
    lh: int
    rotation: int
    text_chars: int
    boxes: list       # [label, score, x0, y0, x1, y1] in layout pixels, score >= 0.5

    @property
    def tables(self) -> list[list[float]]:
        return dedupe_boxes([b[2:6] for b in self.boxes if b[0] == "table"])

    @property
    def image_path(self) -> Path:
        return SOURCES[self.source] / "images" / f"{self.id}.png"


@lru_cache(maxsize=None)
def load_pages(source: str) -> dict[str, Page]:
    mdir = SOURCES[source]
    lay = {}
    for line in open(mdir / "layout.jsonl"):
        r = json.loads(line)
        lay[(r["pdf"], r["page"])] = r
    out = {}
    for line in open(mdir / "pages.jsonl", encoding="utf-8"):
        r = json.loads(line)
        L = lay.get((to_data_rel(r["pdf"]), r["page"]))
        if not L:
            continue
        out[r["id"]] = Page(r["id"], source, r["pdf"], r["page"], r, L["w"], L["h"], L.get("rotation", 0),
                            L.get("text_chars", 0), [b for b in L["boxes"] if b[1] >= 0.5])
    return out


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def write_jsonl(p: Path, rows) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(p)
