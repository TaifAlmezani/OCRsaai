"""Scores the saved model readings against each other. Run it in the core container:
experiments/core.sh analyze.py <command>

Readings come from DATA_ROOT/reports/diag_<name>.json (written by read_all_boxes.py). Nuqta-4B is
taken from voter A's text in state.db. Before comparing, HTML tags are removed from the models that
answer in HTML (qari, chandra2, surya2) and Falcon's end token is removed. Every reading then goes
through the same normalization as the vote, and two readings with no text count as agreement.
Pages are counted only if they have at least one box. Nuqta-0.8B is left out of the combinations
because it is a smaller copy of Nuqta-4B.

  agreement             each model against Nuqta-4B and AIN-7B (experiment 2)
  matrix [model ...]    pairwise agreement table
  unanimous             3-model combinations where all three must agree (experiment 3)
  majority              A = AIN-7B, B = Nuqta-4B, every other model as C (experiment 5)
  majority-detail <C>   line outcomes, passing pages and failed boxes per page for one C

Majority rule per box: if A and B agree the box passes; otherwise it passes if C agrees with
either of them; otherwise it fails. A page passes only if all its boxes pass.
"""
import collections
import html
import itertools
import json
import re
import sqlite3
import sys
from pathlib import Path

from ocrsaai.config import load
from ocrsaai.textnorm import normalize
from ocrsaai.vote import has_text

HTML_MODELS = {"qari", "chandra2", "surya2"}
NOT_IN_COMBOS = {"nuqta08"}
MATRIX_DEFAULT = ["nuqta4b", "ain", "nuqta08", "qwen35_9b", "qwen3vl", "qari", "paddlevl"]
TAG = re.compile(r"<[^>]+>")
BR = re.compile(r"<br\s*/?>")


def clean(model: str, text: str | None) -> str:
    text = text or ""
    if model in HTML_MODELS:
        text = html.unescape(TAG.sub("", BR.sub(" ", text)))
    if model == "falcon":
        text = text.replace("<|end_of_query|>", "")
    return text.strip()


def same(x: str, y: str) -> bool:
    return (not has_text(x) and not has_text(y)) or x == y


class Data:
    def __init__(self, cfg: dict):
        db = sqlite3.connect(cfg["paths"]["state_db"])
        rows = db.execute("SELECT image_id, idx, a_text FROM lines ORDER BY image_id, idx").fetchall()
        self.keys = [f"{iid}|{idx}" for iid, idx, _ in rows]
        raw = {"nuqta4b": {f"{iid}|{idx}": a for iid, idx, a in rows}}
        for f in sorted(Path(cfg["paths"]["reports"]).glob("diag_*.json")):
            raw[f.stem[5:]] = json.loads(f.read_text(encoding="utf-8"))
        vc = cfg["vote"]
        self.read = {m: {k: normalize(clean(m, d.get(k)), vc) for k in self.keys} for m, d in raw.items()}
        self.models = list(self.read)
        self.page_no = {iid: src.rsplit("=", 1)[-1] for iid, src in db.execute("SELECT image_id, source FROM pages")}

    def pages(self, ok: dict[str, bool]) -> tuple[int, int]:
        by_page = collections.defaultdict(list)
        for k in self.keys:
            by_page[k.split("|")[0]].append(ok[k])
        return sum(all(v) for v in by_page.values()), len(by_page)

    def agree(self, a: str, b: str) -> float:
        return sum(same(self.read[a][k], self.read[b][k]) for k in self.keys) / len(self.keys)

    def unanimous(self, trio) -> dict[str, bool]:
        x, y, z = (self.read[m] for m in trio)
        return {k: same(x[k], y[k]) and same(x[k], z[k]) for k in self.keys}

    def majority(self, a: str, b: str, c: str) -> dict[str, str]:
        x, y, z = self.read[a], self.read[b], self.read[c]
        out = {}
        for k in self.keys:
            if same(x[k], y[k]):
                out[k] = "A=B"
            elif same(z[k], x[k]):
                out[k] = "C=A"
            elif same(z[k], y[k]):
                out[k] = "C=B"
            else:
                out[k] = "fail"
        return out


def agreement(d: Data, _args) -> None:
    print("| Model | = Nuqta-4B | = AIN-7B |")
    print("|---|---|---|")
    for m in sorted(d.models, key=lambda m: (m != "nuqta4b", -d.agree(m, "nuqta4b"))):
        nu = "-" if m == "nuqta4b" else f"{d.agree(m, 'nuqta4b'):.0%}"
        ai = "-" if m == "ain" else f"{d.agree(m, 'ain'):.0%}"
        print(f"| {m} | {nu} | {ai} |")


def matrix(d: Data, args) -> None:
    order = [m for m in (args or MATRIX_DEFAULT) if m in d.read]
    print("| | " + " | ".join(order) + " |")
    print("|---" * (len(order) + 1) + "|")
    for a in order:
        cells = ["-" if a == b else f"{d.agree(a, b):.0%}" for b in order]
        print(f"| {a} | " + " | ".join(cells) + " |")


def unanimous(d: Data, _args) -> None:
    res = []
    for trio in itertools.combinations([m for m in d.models if m not in NOT_IN_COMBOS], 3):
        ok = d.unanimous(trio)
        passed, total = d.pages(ok)
        res.append((sum(ok.values()) / len(d.keys), passed, total, trio))
    res.sort(key=lambda r: (-r[0], -r[1]))
    print("| Voters | All three agree (lines) | Page yield |")
    print("|---|---|---|")
    for lines, passed, total, trio in res[:10]:
        print(f"| {' + '.join(trio)} | {lines:.0%} | {passed} / {total} |")


def majority(d: Data, _args) -> None:
    n = len(d.keys)
    res = []
    for c in d.models:
        if c in ("ain", "nuqta4b") or c in NOT_IN_COMBOS:
            continue
        out = d.majority("ain", "nuqta4b", c)
        cnt = collections.Counter(out.values())
        passed, total = d.pages({k: v != "fail" for k, v in out.items()})
        res.append(((n - cnt["fail"]) / n, passed, total, c, cnt))
    res.sort(key=lambda r: (-r[0], -r[1]))
    print("| Voters (A, B, C) | A = B | C agrees with A | C agrees with B | Line pass rate | Page yield |")
    print("|---|---|---|---|---|---|")
    for rate, passed, total, c, cnt in res:
        print(f"| ain, nuqta4b, {c} | {cnt['A=B'] / n:.0%} | {cnt['C=A'] / n:.0%} | "
              f"{cnt['C=B'] / n:.0%} | {rate:.0%} | {passed} / {total} |")


def majority_detail(d: Data, args) -> None:
    c = args[0] if args else "qwen35_9b"
    out = d.majority("ain", "nuqta4b", c)
    print(f"A = ain, B = nuqta4b, C = {c}")
    for k, v in sorted(collections.Counter(out.values()).items()):
        print(f"  {k:5s} {v}")
    by_page = collections.defaultdict(list)
    for k, v in out.items():
        by_page[k.split("|")[0]].append(v)
    passing = sorted((int(d.page_no[iid]), len(v)) for iid, v in by_page.items() if "fail" not in v)
    print("Pages that pass:", ", ".join(f"{p} ({n} boxes)" for p, n in passing))
    fails = collections.Counter(v.count("fail") for v in by_page.values() if "fail" in v)
    print("Failed boxes per page (failed boxes: pages):", dict(sorted(fails.items())))


COMMANDS = {"agreement": agreement, "matrix": matrix, "unanimous": unanimous,
            "majority": majority, "majority-detail": majority_detail}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(__doc__)
    COMMANDS[sys.argv[1]](Data(load()), sys.argv[2:])
