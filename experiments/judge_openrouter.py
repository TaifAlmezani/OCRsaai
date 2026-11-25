"""VLM judge for lines where Nuqta-4B (voter A) and AIN-7B (voter B) disagree. The judge is a model
on OpenRouter. It sees the line crop, both readings, the words that differ, and the text of the line
before and after it in reading order, and writes the line as printed. Page states are not changed.

  experiments/core.sh judge_openrouter.py <name> <openrouter model id> [--reasoning off|low]
                                          [--only-flagged-by <other name>] [--concurrency N] [--dry-run]

--reasoning     off (default; Gemma 4 returns empty answers otherwise) or low
--only-flagged-by  a second judge: only the lines that judge_<other name>.json flagged are judged,
                and no page outcomes are written

Readings come from the state DB: a_text (pass A) and b_text (pass B). Pages that never reached
pass B take AIN's reading from reports/diag_ain.json if that file exists.

Per line:
  agree    A and B agree under the normal vote rules (vote.compare); no judge call
  judge_A  the judge's answer equals A after normalization
  judge_B  the judge's answer equals B
  flag     the judge's answer equals neither: the line is flagged for manual review
  missing  A or B has no reading (request error), or the judge call failed

Per page:
  saved    every line is "agree"
  review   at least one line was judged (judge_A, judge_B or flag); held for manual review
  missing  a line has no reading; the page is not decided

Context lines: when A and B agree on a neighbour line, its text is given; when they disagree, both
readings are given and marked "(not verified)".
The two readings are shown in a fixed but mixed order (by a hash of the line key) so the judge
cannot learn that "Reading 1" is always the same model. Same crop as the voters (pad 4 px,
height at least 64 px), temperature 0.

Output in DATA_ROOT/<reports>/: judge_<name>.json (one record per line), cost_judge_<name>.json,
and judge_<name>_pages.json (page outcomes). Running again only calls the judge for lines that
have no answer yet. --dry-run prints the first prompts and the number of calls without sending.
Workers take lines in page order, so a page image is loaded once and then dropped from the cache.
The lines before/after a line are its neighbours in reading order (none at the ends of the page).
"""
import asyncio
import base64
import collections
import difflib
import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path

import cv2
import httpx

from ocrsaai.config import load
from ocrsaai.geometry import crop_quad, quad_bbox
from ocrsaai.order import reading_order
from ocrsaai.textnorm import arabic_ratio, normalize
from ocrsaai.vote import compare, has_text

URL = "https://openrouter.ai/api/v1/chat/completions"
CONCURRENCY = 16  # parallel requests; --concurrency changes it

PROMPT = """The image shows one printed line of text. Two OCR systems read it differently.

Reading 1: {r1}
Reading 2: {r2}
Words that differ: {diff}

Context from the same page:
Line before: {prev}
Line after: {next}

Look closely at the image and decide what this line says. Use the context only to help with letters or words that are hard to see; transcribe only what is printed in this line.
If one reading is exactly right, copy it character by character. If neither is exactly right, write the correct text.
Keep diacritics (tashkeel), punctuation and spacing exactly as printed. Do not add diacritics that are not printed.
Output only the text of the line, nothing else."""


def flat(t: str | None) -> str | None:
    return None if t is None else " ".join(t.split())


def word_diff(a: str, b: str) -> str:
    wa, wb = a.split(), b.split()
    parts = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=wa, b=wb, autojunk=False).get_opcodes():
        if op != "equal":
            parts.append(f"«{' '.join(wa[i1:i2]) or '(nothing)'}» vs «{' '.join(wb[j1:j2]) or '(nothing)'}»")
    return "; ".join(parts) if parts else "(only spacing or characters inside words)"


def load_lines(cfg: dict) -> tuple[dict, dict]:
    db = sqlite3.connect(cfg["paths"]["state_db"])
    db.row_factory = sqlite3.Row
    diag = Path(cfg["paths"]["reports"]) / "diag_ain.json"
    ain = json.loads(diag.read_text(encoding="utf-8")) if diag.exists() else {}
    pages, lines = {}, collections.defaultdict(list)
    for p in db.execute("SELECT image_id, source, path, state, drop_reason FROM pages ORDER BY seq"):
        pages[p["image_id"]] = dict(p)
    for r in db.execute("SELECT image_id, idx, quad, kind, a_text, b_text FROM lines ORDER BY image_id, idx"):
        ln = dict(r)
        if ln["b_text"] is None:
            ln["b_text"] = ain.get(f"{ln['image_id']}|{ln['idx']}")
        lines[ln["image_id"]].append(ln)
    blocks = collections.defaultdict(list)
    for b in db.execute("SELECT image_id, bbox, label FROM blocks"):
        blocks[b["image_id"]].append({"bbox": json.loads(b["bbox"]), "label": b["label"]})
    return pages, {iid: (lines[iid], blocks[iid]) for iid in lines}


def neighbours(lns: list[dict], blocks: list[dict], vc: dict) -> dict:
    rtl = arabic_ratio([normalize(ln["a_text"] or "", vc) for ln in lns]) >= 0.5
    _, order = reading_order([quad_bbox(json.loads(ln["quad"])) for ln in lns], blocks, rtl)
    ids = [lns[k]["idx"] for k in order]
    return {i: (ids[n - 1] if n else None, ids[n + 1] if n + 1 < len(ids) else None) for n, i in enumerate(ids)}


def classify(a: str | None, b: str | None, vc: dict) -> str:
    if a is None or b is None:
        return "missing"
    return "agree" if compare(a, b, vc, "B") is None else "judge"


def decide(answer: str | None, a: str, b: str, vc: dict) -> str:
    if answer is None:
        return "missing"
    j, na, nb = (normalize(flat(x), vc) for x in (answer, a, b))
    same = lambda x, y: x == y or (not has_text(x) and not has_text(y))
    if same(j, na):
        return "judge_A"
    if same(j, nb):
        return "judge_B"
    return "flag"


async def main(name: str, model: str, dry: bool, reasoning: str, only_from: str | None, concurrency: int) -> None:
    cfg = load()
    vc = cfg["vote"]
    pad, min_h = cfg["crop"]["pad"], cfg["crop"]["vlm_min_height"]
    rep = Path(cfg["paths"]["reports"])
    out_file, cost_file, pages_file = rep / f"judge_{name}.json", rep / f"cost_judge_{name}.json", rep / f"judge_{name}_pages.json"
    out = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
    cost = json.loads(cost_file.read_text()) if cost_file.exists() else {
        "model": model, "reasoning": reasoning, "usd": 0.0, "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": {}}
    pages, per_page = load_lines(cfg)
    only = None
    if only_from:
        other = json.loads((rep / f"judge_{only_from}.json").read_text(encoding="utf-8"))
        only = {k for k, v in other.items() if v["status"] == "flag"}

    todo = []
    for iid, (lns, blocks) in per_page.items():
        by_idx = {ln["idx"]: ln for ln in lns}
        status = {ln["idx"]: classify(ln["a_text"], ln["b_text"], vc) for ln in lns}
        nb = neighbours(lns, blocks, vc)
        for ln in lns:
            key = f"{iid}|{ln['idx']}"
            if only is not None and key not in only:
                continue
            if status[ln["idx"]] != "judge":
                out[key] = {"status": status[ln["idx"]], "a": ln["a_text"], "b": ln["b_text"]}
                continue
            if out.get(key, {}).get("answer") is not None:
                continue
            ctx = []
            for j in nb.get(ln["idx"], (None, None)):
                if j is None:
                    ctx.append("(none)")
                elif status[j] == "agree":
                    ctx.append(flat(by_idx[j]["a_text"]) if has_text(by_idx[j]["a_text"]) else "(no text)")
                else:
                    ctx.append(f"(not verified) Nuqta: {flat(by_idx[j]['a_text']) or '(empty)'} / "
                               f"AIN: {flat(by_idx[j]['b_text']) or '(empty)'}")
            a, b = flat(ln["a_text"]), flat(ln["b_text"])
            swap = int(hashlib.sha1(key.encode()).hexdigest(), 16) % 2 == 1
            r1, r2 = (b, a) if swap else (a, b)
            diff = word_diff(normalize(r1, vc), normalize(r2, vc))
            prompt = PROMPT.format(r1=r1 or "(empty)", r2=r2 or "(empty)", diff=diff,
                                   prev=ctx[0], next=ctx[1])
            out[key] = {"status": "judge", "a": ln["a_text"], "b": ln["b_text"], "order": "BA" if swap else "AB",
                        "prev": ctx[0], "next": ctx[1], "answer": None}
            todo.append((key, pages[iid]["path"], ln["quad"], prompt))

    print(f"{name}: {len(todo)} lines to judge on {len({k.split('|')[0] for k, *_ in todo})} pages", flush=True)
    if dry:
        for key, _, _, prompt in todo[:3]:
            print("----", key, "\n" + prompt)
        return

    think = {"enabled": False} if reasoning == "off" else {"effort": "low", "exclude": True}
    sem = asyncio.Semaphore(concurrency)
    images: collections.OrderedDict = collections.OrderedDict()  # last 64 page images (~0.7 GB)

    def error(msg: str) -> None:
        cost["errors"][msg] = cost["errors"].get(msg, 0) + 1

    async def one(client: httpx.AsyncClient, key: str, path: str, quad: str, prompt: str) -> None:
        if path not in images:
            images[path] = cv2.imread(path)
            while len(images) > 64:
                images.popitem(last=False)
        images.move_to_end(path)
        ok, png = cv2.imencode(".png", crop_quad(images[path], json.loads(quad), pad, min_h))
        url = "data:image/png;base64," + base64.b64encode(png.tobytes()).decode()
        body = {"model": model, "temperature": 0.0, "max_tokens": 2048, "reasoning": think,
                "usage": {"include": True},
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": prompt}]}]}
        async with sem:
            for attempt in range(5):
                try:
                    r = await client.post(URL, json=body)
                    if r.status_code in (429, 500, 502, 503, 504):
                        await asyncio.sleep(2 ** attempt * 2)
                        continue
                    j = r.json()
                    if r.status_code != 200 or "error" in j:
                        return error(str(j.get("error", j))[:200])
                    usage = j.get("usage") or {}
                    cost["usd"] += float(usage.get("cost") or 0)
                    cost["calls"] += 1
                    cost["prompt_tokens"] += usage.get("prompt_tokens") or 0
                    cost["completion_tokens"] += usage.get("completion_tokens") or 0
                    out[key]["answer"] = (j["choices"][0]["message"].get("content") or "").strip()
                    return
                except (httpx.HTTPError, ValueError, KeyError) as e:
                    if attempt == 4:
                        return error(type(e).__name__)
                    await asyncio.sleep(2 ** attempt)

    def save() -> None:
        out_file.write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
        cost_file.write_text(json.dumps(cost, indent=1))

    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    async with httpx.AsyncClient(timeout=180, headers=headers) as client:
        queue: asyncio.Queue = asyncio.Queue()
        for t in todo:
            queue.put_nowait(t)
        finished = 0

        async def worker() -> None:
            nonlocal finished
            while not queue.empty():
                await one(client, *queue.get_nowait())
                finished += 1
                if finished % 100 == 0:
                    save()
                    print(f"{name}: {finished} / {len(todo)} lines, ${cost['usd']:.2f}", flush=True)

        await asyncio.gather(*(worker() for _ in range(concurrency)))

    for rec in out.values():
        if rec["status"] in ("judge", "judge_A", "judge_B", "flag", "missing") and "answer" in rec:
            rec["status"] = decide(rec["answer"], rec["a"], rec["b"], vc)
    save()
    lines = collections.Counter(r["status"] for r in out.values())
    print(f"lines: {dict(lines)}")
    print(f"cost ${cost['usd']:.4f}, calls {cost['calls']}, errors {cost['errors']}")
    if only is not None:
        return

    page_out, counts = {}, collections.Counter()
    for iid, (lns, _) in per_page.items():
        st = collections.Counter(out[f"{iid}|{ln['idx']}"]["status"] for ln in lns)
        outcome = "missing" if st["missing"] else ("saved" if set(st) == {"agree"} else "review")
        page_out[iid] = {"source": pages[iid]["source"], "outcome": outcome, "lines": len(lns), **st}
        counts[outcome] += 1
    no_lines = [iid for iid in pages if iid not in per_page]
    for iid in no_lines:
        page_out[iid] = {"source": pages[iid]["source"], "outcome": "blank", "lines": 0}
    pages_file.write_text(json.dumps(page_out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"pages: {dict(counts)}, blank (no boxes): {len(no_lines)}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("name")
    ap.add_argument("model")
    ap.add_argument("--reasoning", choices=["off", "low"], default="off")
    ap.add_argument("--only-flagged-by")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    a = ap.parse_args()
    asyncio.run(main(a.name, a.model, a.dry_run, a.reasoning, a.only_flagged_by, a.concurrency))
