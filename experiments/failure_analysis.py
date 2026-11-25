"""Failure analysis of the judge labels (V1): where Nuqta-4B and AIN-7B disagree, what kind of
difference it is, how the judge's own answer differs from both on flagged lines, and how the flag
rate changes with line size, detector and book.

  experiments/core.sh failure_analysis.py <judge> --config <config.yaml> ... --out <file.json>

A difference type is the smallest set of folds that makes two readings equal after the pipeline's
normalization. The folds are: space (all spaces removed), tashkeel, punct (punctuation and symbols
removed), yaa (ى -> ي), hamza (أ إ آ ٱ -> ا, ؤ -> و, ئ -> ي), taa (ة -> ه), digits (Arabic-Indic
-> 0-9). Single folds are tried first, then pairs, then all of them together ("several small").
If no fold set makes them equal, the type is "letters/words", split by how much differs after all
folds: char_diff <= 10%, 10-30%, > 30%. "one empty" means one side has no letter or digit.
Folds are used only to describe differences; they do not change any label.
In the summary table, combined types like tashkeel+punct are grouped by their first fold.
"""
import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
import sqlite3

from ocrsaai.config import load
from ocrsaai.textnorm import TASHKEEL, normalize

HAMZA = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ؤ": "و", "ئ": "ي"})
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
WORD = re.compile(r"[^\W_]")


def _punct(s: str) -> str:
    return "".join(c for c in s if unicodedata.category(c)[0] not in "PS")


FOLDS = {
    "space": lambda s: s.replace(" ", ""),
    "tashkeel": lambda s: TASHKEEL.sub("", s),
    "punct": _punct,
    "yaa": lambda s: s.replace("ى", "ي"),
    "hamza": lambda s: s.translate(HAMZA),
    "taa": lambda s: s.replace("ة", "ه"),
    "digits": lambda s: s.translate(DIGITS),
}
ORDER = ["tashkeel", "punct", "space", "digits", "yaa", "hamza", "taa"]


def fold(s: str, names) -> str:
    for n in ORDER:
        if n in names:
            s = FOLDS[n](s)
    return s


def diff_type(x: str, y: str) -> str:
    if x == y:
        return "same"
    if bool(WORD.search(x)) != bool(WORD.search(y)):
        return "one empty"
    for n in ORDER:
        if fold(x, {n}) == fold(y, {n}):
            return n
    for a, b in combinations(ORDER, 2):
        if fold(x, {a, b}) == fold(y, {a, b}):
            return f"{a}+{b}"
    fx, fy = fold(x, ORDER), fold(y, ORDER)
    if fx == fy:
        return "several small"
    r = 1 - SequenceMatcher(None, fx, fy, autojunk=False).ratio()
    return "letters/words <=10%" if r <= 0.10 else "letters/words 10-30%" if r <= 0.30 else "letters/words >30%"


def bucket(t: str) -> str:
    return t.split("+")[0] + ("+more" if "+" in t else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("judge")
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    status = Counter()
    ab_types, ab_types_by_status = Counter(), defaultdict(Counter)
    judge_vs = Counter()          # flagged lines: how the judge answer differs from the nearer reading
    rate = defaultdict(lambda: defaultdict(Counter))   # feature -> bin -> status counts
    examples = defaultdict(list)
    review = Counter()
    for cfg_path in a.config:
        cfg = load(cfg_path)
        vc = cfg["vote"]
        rep = Path(cfg["paths"]["reports"])
        judged = json.loads((rep / f"judge_{a.judge}.json").read_text(encoding="utf-8"))
        rf = rep / f"review_{a.judge}.json"
        reviews = json.loads(rf.read_text(encoding="utf-8")) if rf.exists() else {}
        db = sqlite3.connect(cfg["paths"]["state_db"])
        src = dict(db.execute("SELECT image_id, source FROM pages"))
        geo = {f"{i}|{n}": (json.loads(q), kind) for i, n, q, kind in db.execute("SELECT image_id, idx, quad, kind FROM lines")}
        db.close()
        for k, r in judged.items():
            st = r["status"]
            status[st] += 1
            if st == "missing":
                continue
            na, nb = normalize(r["a"], vc), normalize(r["b"], vc)
            quad, kind = geo[k]
            ys, xs = [p[1] for p in quad], [p[0] for p in quad]
            h, w = max(ys) - min(ys), max(xs) - min(xs)
            n = len(na)
            book = (src[k.split("|")[0]] or "").split("_p")[0]
            rate["height_px"][f"{min(int(h) // 10 * 10, 80):>3}{'+' if h >= 80 else ''}"][st] += 1
            rate["chars"]["0-5" if n <= 5 else "6-20" if n <= 20 else "21-50" if n <= 50 else "51-80" if n <= 80 else "81+"][st] += 1
            rate["detector"][kind][st] += 1
            rate["book"][book][st] += 1
            if st != "agree":
                t = diff_type(na, nb)
                ab_types[t] += 1
                ab_types_by_status[st][bucket(t)] += 1
                if len(examples[f"ab:{bucket(t)}"]) < 8:
                    examples[f"ab:{bucket(t)}"].append({"key": k, "a": r["a"], "b": r["b"], "judge": r.get("answer"), "status": st})
            if st == "flag":
                nj = normalize(r.get("answer") or "", vc)
                ta, tb = diff_type(nj, na), diff_type(nj, nb)
                rank = ORDER + ["several small", "letters/words <=10%", "letters/words 10-30%", "letters/words >30%", "one empty"]
                key = lambda t: rank.index(t.split("+")[0]) + (0.5 if "+" in t else 0)
                near = min((ta, "Nuqta"), (tb, "AIN"), key=lambda p: key(p[0]))
                judge_vs[f"{bucket(near[0])}"] += 1
                if len(examples[f"judge:{bucket(near[0])}"]) < 8:
                    examples[f"judge:{bucket(near[0])}"].append({"key": k, "a": r["a"], "b": r["b"], "judge": r.get("answer"), "nearer": near[1]})
            if k in reviews:
                lab = reviews[k]["text"]
                review["lines"] += 1
                review["judge right"] += (r.get("answer") or "") == lab
                review["Nuqta right"] += (r["a"] or "") == lab
                review["AIN right"] += (r["b"] or "") == lab
                review[f"choice {reviews[k]['choice']}"] += 1

    def rates(d):
        out = {}
        for b, c in sorted(d.items()):
            tot = sum(c.values())
            out[b] = {"lines": tot, "agree%": round(100 * c["agree"] / tot, 1),
                      "judge_pick%": round(100 * (c["judge_A"] + c["judge_B"]) / tot, 1),
                      "flag%": round(100 * c["flag"] / tot, 1)}
        return out

    books = rates(rate["book"])
    res = {"status": dict(status), "ab_types": dict(ab_types.most_common()),
           "ab_types_by_status": {s: dict(c.most_common()) for s, c in ab_types_by_status.items()},
           "judge_vs_nearer_reading_on_flags": dict(judge_vs.most_common()),
           "by_height_px": rates(rate["height_px"]), "by_chars": rates(rate["chars"]),
           "by_detector": rates(rate["detector"]),
           "books_worst_flag": dict(sorted(books.items(), key=lambda kv: -kv[1]["flag%"])[:10]),
           "books_best_flag": dict(sorted(books.items(), key=lambda kv: kv[1]["flag%"])[:10]),
           "n_books": len(books), "review": dict(review), "examples": examples}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("examples",)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
