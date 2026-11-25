"""Reads every detected box with a model hosted on OpenRouter and saves the answers to
DATA_ROOT/reports/diag_<name>.json, the same format as read_all_boxes.py. The API cost and token
counts reported by OpenRouter go to cost_<name>.json next to it. Needs OPENROUTER_API_KEY in .env.
This sends every line crop to OpenRouter and the provider behind the model.

  experiments/core.sh read_openrouter.py <name> <openrouter model id> low|off [--sample N]

low   reasoning effort "low" (the model may still think before answering)
off   reasoning turned off; Gemma 4 returns empty answers unless it is off
--sample N reads N boxes spread evenly over the document instead of all of them, and writes to
DATA_ROOT/reports/screen/ so the sample never mixes with full runs.

Crops are the same as for the local models (pad 4 px, height at least 64 px). Every request uses the
general prompt, temperature 0 and a 2,048-token limit, because thinking tokens count against the
limit. Rate-limit and server errors are retried. A box whose request still fails is saved as null,
and running the script again only reads the null boxes.
"""
import asyncio
import base64
import json
import os
import sqlite3
import sys
from pathlib import Path

import cv2
import httpx

from ocrsaai.config import load
from ocrsaai.geometry import crop_quad

URL = "https://openrouter.ai/api/v1/chat/completions"
PROMPT = ("Transcribe the text in this image exactly as written, including diacritics and punctuation. "
          "Output only the text. If there is no text, output nothing.")
CONCURRENCY = 16


def crops(cfg: dict, sample: int) -> list[tuple[str, str]]:
    db = sqlite3.connect(cfg["paths"]["state_db"])
    rows = db.execute("SELECT l.image_id, l.idx, l.quad, p.path FROM lines l JOIN pages p USING(image_id) "
                      "ORDER BY p.seq, l.idx").fetchall()
    if sample:
        rows = rows[::max(1, len(rows) // sample)][:sample]
    pad, min_h = cfg["crop"]["pad"], cfg["crop"]["vlm_min_height"]
    pages, out = {}, []
    for iid, idx, quad, path in rows:
        if path not in pages:
            pages[path] = cv2.imread(path)
        ok, png = cv2.imencode(".png", crop_quad(pages[path], json.loads(quad), pad, min_h))
        out.append((f"{iid}|{idx}", "data:image/png;base64," + base64.b64encode(png.tobytes()).decode()))
    return out


async def main(name: str, model: str, reasoning: str, sample: int) -> None:
    cfg = load()
    folder = Path(cfg["paths"]["reports"]) / ("screen" if sample else "")
    folder.mkdir(parents=True, exist_ok=True)
    answers_file, cost_file = folder / f"diag_{name}.json", folder / f"cost_{name}.json"
    answers = json.loads(answers_file.read_text(encoding="utf-8")) if answers_file.exists() else {}
    cost = json.loads(cost_file.read_text()) if cost_file.exists() else {
        "model": model, "reasoning": reasoning, "usd": 0.0, "calls": 0,
        "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "errors": {}}
    todo = [(k, url) for k, url in crops(cfg, sample) if answers.get(k) is None]
    think = {"enabled": False} if reasoning == "off" else {"effort": "low", "exclude": True}
    sem = asyncio.Semaphore(CONCURRENCY)

    def error(msg: str) -> None:
        cost["errors"][msg] = cost["errors"].get(msg, 0) + 1

    async def one(client: httpx.AsyncClient, key: str, url: str) -> None:
        body = {"model": model, "temperature": 0.0, "max_tokens": 2048, "reasoning": think,
                "usage": {"include": True},
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": PROMPT}]}]}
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
                    cost["reasoning_tokens"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                    answers[key] = j["choices"][0]["message"].get("content") or ""
                    return
                except (httpx.HTTPError, ValueError, KeyError) as e:
                    if attempt == 4:
                        return error(type(e).__name__)
                    await asyncio.sleep(2 ** attempt)

    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    async with httpx.AsyncClient(timeout=180, headers=headers) as client:
        tasks = [asyncio.create_task(one(client, k, u)) for k, u in todo]
        for i, task in enumerate(asyncio.as_completed(tasks), 1):
            await task
            if i % 200 == 0:
                answers_file.write_text(json.dumps(answers, ensure_ascii=False), encoding="utf-8")
                print(f"{name}: {i} / {len(todo)} boxes, ${cost['usd']:.2f}", flush=True)
    answers_file.write_text(json.dumps(answers, ensure_ascii=False), encoding="utf-8")
    cost_file.write_text(json.dumps(cost, indent=1))
    print(f"{name}: {sum(v is not None for v in answers.values())} boxes read, ${cost['usd']:.4f}, "
          f"errors {cost['errors']}")


if __name__ == "__main__":
    args = sys.argv[1:]
    n = 0
    if "--sample" in args:
        i = args.index("--sample")
        n = int(args[i + 1])
        del args[i:i + 2]
    if len(args) != 3 or args[2] not in ("low", "off"):
        raise SystemExit(__doc__)
    asyncio.run(main(*args, n))
