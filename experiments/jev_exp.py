"""Tests of MiniCPM-OCR Jev (openbmb/MiniCPM-OCR-Jev) on the judge-labelled lines. Jev reads a
line crop, a candidate text and an image of that text rendered back, and returns a score from 0 to 1
(1 = the text matches the image). It was trained on Chinese and English; these tests check whether
it separates right from wrong Arabic readings.

  Engine (GPU): vllm serve openbmb/MiniCPM-OCR-Jev on 127.0.0.1:18499.
  cd /path/to/OCRsaai
  PYTHONPATH=. uv run --with pillow --with numpy --with opencv-python-headless \
      python experiments/jev_exp.py <test> [--n 500] [--seed 0] [--out $DATA_ROOT/failure/jev]

Tests:
  check      Jev's three bundled examples with their reference renders: scores must be within 0.02
             of the published ones (checks the engine and the request format).
  synthetic  Lines where Nuqta = AIN (Arabic, >= 15 characters). Each one is scored as read and with
             one small error put in: ي -> ى at a word end, a dotted letter swapped for its sibling
             (ب/ت/ث, ج/ح/خ, د/ذ, ر/ز, س/ش, ص/ض, ط/ظ, ع/غ, ف/ق), one tashkeel mark removed, أ/إ -> ا,
             ة -> ه, a space added before punctuation, one word removed, two words swapped.
             Reported per error type: AUROC (read vs changed) and how often the read text scores higher.
  pairs      Lines where the judge picked Nuqta or AIN: both readings are scored; how often Jev
             prefers the judge's pick.
  flags      Flagged lines (judge read it differently from both): Nuqta, AIN and the judge's answer are
             scored; which one Jev ranks first. Includes the lines that differ only in spaces next to
             punctuation.
  reviewed   Lines a reviewer labelled on the review site: every candidate (Nuqta, AIN, judge) is
             "right" if it equals the saved label. AUROC of Jev's score.

Rendering: Jev's own renderer (Chromium) could not be installed here, so candidates are drawn with
Pillow + raqm (DejaVu Sans 18 px, line height 36 px, right-to-left for Arabic lines), close to the
upstream text style (18 px sans-serif, line-height 2, DPR 1). Upstream says a different renderer shifts
absolute scores slightly but keeps their order; the tests here use order (AUROC, which candidate wins).
Crops use the pipeline's crop (pad 4, no resize). Results: <out>/<test>.json.
Image paths stored as /data/... in the test folders are mapped to DATA_ROOT on the host. Crops are made
in line-key order; scoring runs in parallel.
"""
import argparse
import base64
import io
import json
import math
import os
import random
import re
import sqlite3
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ocrsaai.geometry import crop_quad
from ocrsaai.textnorm import TASHKEEL, normalize, script_of

DATA = Path(os.environ["DATA_ROOT"])
URL = "http://127.0.0.1:18499"
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
INSTRUCTION = ("第一张图是原图，第二张图是上述 OCR 文本渲染得到的图片。\n"
               "请判断该 OCR 文本及其对应渲染图是否与原图内容一致。\n"
               "这是一个二分类任务：一致标为 1，不一致标为 0。")
MAX_ASPECT = 199.0
JUDGE = "gemma4_31b"
FOLDERS = ["doc4_aub", "doc3_aub"]


def png_url(img: Image.Image) -> str:
    w, h = img.size
    if max(w, h) / max(1, min(w, h)) > MAX_ASPECT:  # same white padding as upstream images.py
        nw, nh = (w, max(h, math.ceil(w / MAX_ASPECT))) if w >= h else (max(w, math.ceil(h / MAX_ASPECT)), h)
        canvas = Image.new("RGB", (nw, nh), "white")
        canvas.paste(img, ((nw - w) // 2, (nh - h) // 2))
        img = canvas
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def render(text: str) -> Image.Image:
    text = " ".join(text.split())
    if not text:
        return Image.new("RGB", (36, 36), "white")
    rtl = script_of(text) in ("ar", "mixed") and len(re.findall(r"[؀-ۿ]", text)) >= len(re.findall(r"[A-Za-z]", text))
    kw = {"direction": "rtl" if rtl else "ltr"}
    x0, _, x1, _ = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 18), text, font=FONT, anchor="lm", **kw)
    img = Image.new("RGB", (int(x1 - x0) + 4, 36), "white")
    ImageDraw.Draw(img).text((2 - x0, 18), text, font=FONT, fill="black", anchor="lm", **kw)
    return img


def score(original: Image.Image | str, text: str, render_img: Image.Image | None = None) -> float:
    orig = original if isinstance(original, str) else png_url(original)
    body = {"model": "minicpm-ocr-jev", "use_activation": False, "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": orig}},
                {"type": "text", "text": f"\nOCR文本：\n{text}\n"},
                {"type": "image_url", "image_url": {"url": png_url(render_img or render(text))}},
                {"type": "text", "text": "\n" + INSTRUCTION}]}]}
    req = urllib.request.Request(f"{URL}/classify", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    logits = json.load(urllib.request.urlopen(req, timeout=300))["data"][0]["probs"]
    m = max(logits)
    e = [math.exp(x - m) for x in logits]
    return e[1] / sum(e)


def auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(100 * wins / (len(pos) * len(neg)), 1)


class Lines:
    def __init__(self):
        self.judged, self.reviews, self.quad, self.path = {}, {}, {}, {}
        for f in FOLDERS:
            rep = DATA / f / "reports"
            self.judged.update(json.loads((rep / f"judge_{JUDGE}.json").read_text(encoding="utf-8")))
            rf = rep / f"review_{JUDGE}.json"
            if rf.exists():
                self.reviews.update(json.loads(rf.read_text(encoding="utf-8")))
            db = sqlite3.connect(DATA / f / "state.db")
            self.path.update({i: p.replace("/data/", str(DATA) + "/", 1) for i, p in db.execute("SELECT image_id, path FROM pages")})
            self.quad.update({f"{i}|{n}": q for i, n, q in db.execute("SELECT image_id, idx, quad FROM lines")})
            db.close()
        self._page = (None, None)

    def crop(self, key: str) -> Image.Image:
        iid = key.split("|")[0]
        if self._page[0] != iid:
            self._page = (iid, cv2.imread(self.path[iid]))
        c = crop_quad(self._page[1], json.loads(self.quad[key]), 4, 0)
        return Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))


def run_jobs(lines: Lines, jobs: list[tuple[str, list[str]]], workers: int = 32) -> list[list[float]]:
    order = sorted(range(len(jobs)), key=lambda i: jobs[i][0])
    crops = {}
    for i in order:
        crops[i] = png_url(lines.crop(jobs[i][0]))
    out = [None] * len(jobs)
    with ThreadPoolExecutor(workers) as ex:
        for i in range(len(jobs)):
            out[i] = [ex.submit(score, crops[i], t) for t in jobs[i][1]]
        out = [[f.result() for f in fs] for fs in out]
    return out


SIBLINGS = ["بتث", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ", "فق"]
SIB = {c: g for g in SIBLINGS for c in g}


def corrupt(text: str, kind: str, rng: random.Random) -> str | None:
    words = text.split(" ")
    if kind == "yaa":
        spots = [m.start() for m in re.finditer(r"ي(?=[ً-ْ]*(\s|$|[^\w]))", text)]
        return text[:s] + "ى" + text[s + 1:] if (spots and (s := rng.choice(spots)) is not None) else None
    if kind == "dots":
        spots = [i for i, c in enumerate(text) if c in SIB]
        if not spots:
            return None
        i = rng.choice(spots)
        return text[:i] + rng.choice([c for c in SIB[text[i]] if c != text[i]]) + text[i + 1:]
    if kind == "tashkeel":
        spots = [m.start() for m in TASHKEEL.finditer(text)]
        return text[:s] + text[s + 1:] if (spots and (s := rng.choice(spots)) is not None) else None
    if kind == "hamza":
        spots = [i for i, c in enumerate(text) if c in "أإ"]
        return text[:s] + "ا" + text[s + 1:] if (spots and (s := rng.choice(spots)) is not None) else None
    if kind == "taa":
        spots = [i for i, c in enumerate(text) if c == "ة"]
        return text[:s] + "ه" + text[s + 1:] if (spots and (s := rng.choice(spots)) is not None) else None
    if kind == "punct_space":
        spots = [m.start() for m in re.finditer(r"(?<=\S)[،.:؛؟!)»]", text)]
        return text[:s] + " " + text[s:] if (spots and (s := rng.choice(spots)) is not None) else None
    if kind == "drop_word":
        if len(words) < 4:
            return None
        i = rng.randrange(len(words))
        return " ".join(words[:i] + words[i + 1:])
    if kind == "swap_words":
        if len(words) < 4:
            return None
        i = rng.randrange(len(words) - 1)
        if words[i] == words[i + 1]:
            return None
        w = words[:]
        w[i], w[i + 1] = w[i + 1], w[i]
        return " ".join(w)
    raise ValueError(kind)


KINDS = ["yaa", "dots", "tashkeel", "hamza", "taa", "punct_space", "drop_word", "swap_words"]


def t_check(_lines, a) -> dict:
    root = DATA / "jev" / "src" / "examples"
    res = {}
    for case in sorted(root.iterdir()):
        c = json.loads((case / "case.json").read_text(encoding="utf-8"))
        role = c["reference_render_of"]
        text = next(x["text"] for x in c["candidates"] if x["role"] == role)
        got = score(Image.open(case / c["block_image"]).convert("RGB"), text, Image.open(case / c["reference_render"]).convert("RGB"))
        res[case.name] = {"got": round(got, 5), "reference": c["observed_prob_yes"][role]}
        if c["category"] == "text":  # same English case through our own renderer
            for x in c["candidates"]:
                res[case.name][f"own render, {x['role']}"] = round(score(Image.open(case / c["block_image"]).convert("RGB"), x["text"]), 5)
    return res


def t_synthetic(lines: Lines, a) -> dict:
    rng = random.Random(a.seed)
    pool = [k for k, r in lines.judged.items() if r["status"] == "agree" and script_of(r["a"]) == "ar"
            and len(normalize(r["a"], {})) >= 15]
    keys = rng.sample(pool, a.n)
    jobs, meta = [], []
    for k in keys:
        t = " ".join(lines.judged[k]["a"].split())
        cands, kinds = [t], ["read"]
        for kind in KINDS:
            c = corrupt(t, kind, rng)
            if c and c != t:
                cands.append(c)
                kinds.append(kind)
        jobs.append((k, cands))
        meta.append(kinds)
    scores = run_jobs(lines, jobs)
    res = {"lines": len(keys), "read_score_median": float(np.median([s[0] for s in scores]))}
    for kind in KINDS:
        pos, neg, wins, n = [], [], 0, 0
        for kinds, s in zip(meta, scores):
            if kind in kinds:
                j = kinds.index(kind)
                pos.append(s[0])
                neg.append(s[j])
                wins += s[0] > s[j]
                n += 1
        res[kind] = {"lines": n, "auroc": auroc(pos, neg), "read_scores_higher%": round(100 * wins / n, 1) if n else None,
                     "median_drop": round(float(np.median([p - q for p, q in zip(pos, neg)])), 3) if n else None}
    res["rows"] = [{"key": k, "texts": j[1], "kinds": m, "scores": s} for (k, j, m, s) in zip(keys, jobs, meta, scores)]
    return res


def t_pairs(lines: Lines, a) -> dict:
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from failure_analysis import bucket, diff_type
    rng = random.Random(a.seed)
    pool = [k for k, r in lines.judged.items() if r["status"] in ("judge_A", "judge_B")]
    keys = rng.sample(pool, a.n)
    scores = run_jobs(lines, [(k, [lines.judged[k]["a"] or "", lines.judged[k]["b"] or ""]) for k in keys])
    by_type, rows = {}, []
    for k, (sa, sb) in zip(keys, scores):
        r = lines.judged[k]
        pick = 0 if r["status"] == "judge_A" else 1
        jev = 0 if sa > sb else 1 if sb > sa else -1
        t = bucket(diff_type(normalize(r["a"], {}), normalize(r["b"], {})))
        d = by_type.setdefault(t, {"lines": 0, "jev_agrees": 0, "tie": 0})
        d["lines"] += 1
        d["jev_agrees"] += jev == pick
        d["tie"] += jev == -1
        rows.append({"key": k, "status": r["status"], "a": r["a"], "b": r["b"], "score_a": sa, "score_b": sb, "type": t})
    tot = sum(d["jev_agrees"] for d in by_type.values())
    return {"lines": len(keys), "jev_agrees_with_judge%": round(100 * tot / len(keys), 1),
            "by_type": dict(sorted(by_type.items(), key=lambda kv: -kv[1]["lines"])), "rows": rows}


def _ps(s: str) -> str:
    return re.sub(r"\s*([^\w\s])\s*", r"\1", s)


def t_flags(lines: Lines, a) -> dict:
    rng = random.Random(a.seed)
    pool = [k for k, r in lines.judged.items() if r["status"] == "flag"]
    keys = rng.sample(pool, a.n)
    scores = run_jobs(lines, [(k, [lines.judged[k]["a"] or "", lines.judged[k]["b"] or "", lines.judged[k].get("answer") or ""]) for k in keys])
    top = {"Nuqta": 0, "AIN": 0, "judge": 0}
    ps = {"lines": 0, "judge_spaced_wins": 0}
    rows = []
    for k, s in zip(keys, scores):
        r = lines.judged[k]
        top[["Nuqta", "AIN", "judge"][int(np.argmax(s))]] += 1
        J, A, B = (normalize(x or "", {}) for x in (r.get("answer"), r["a"], r["b"]))
        if _ps(J) in (_ps(A), _ps(B)) and J not in (A, B):
            other = 0 if _ps(J) == _ps(A) else 1
            ps["lines"] += 1
            ps["judge_spaced_wins"] += s[2] > s[other]
        rows.append({"key": k, "a": r["a"], "b": r["b"], "judge": r.get("answer"), "scores": s})
    return {"lines": len(keys), "top": top, "max_score_median": float(np.median([max(s) for s in scores])),
            "punct_spacing_only": ps, "rows": rows}


def t_reviewed(lines: Lines, a) -> dict:
    keys = sorted(lines.reviews)
    jobs, truth = [], []
    for k in keys:
        r, lab = lines.judged[k], lines.reviews[k]["text"]
        cands = list(dict.fromkeys([lab, r["a"] or "", r["b"] or "", r.get("answer") or ""]))
        jobs.append((k, cands))
        truth.append([c == lab for c in cands])
    scores = run_jobs(lines, jobs)
    pos = [s for ss, tt in zip(scores, truth) for s, t in zip(ss, tt) if t]
    neg = [s for ss, tt in zip(scores, truth) for s, t in zip(ss, tt) if not t]
    first = sum(tt[int(np.argmax(ss))] for ss, tt in zip(scores, truth))
    return {"lines": len(keys), "auroc": auroc(pos, neg), "label_ranked_first": first,
            "rows": [{"key": k, "cands": j[1], "right": t, "scores": s} for k, j, t, s in zip(keys, jobs, truth, scores)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["check", "synthetic", "pairs", "flags", "reviewed"])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DATA / "failure" / "jev"))
    a = ap.parse_args()
    lines = None if a.test == "check" else Lines()
    res = globals()[f"t_{a.test}"](lines, a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.test}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
