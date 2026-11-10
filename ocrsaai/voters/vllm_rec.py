"""Client for a vision-language model behind an OpenAI-compatible API (vLLM locally).
Used by voters A, B and C and by bakeoff candidates.

If the voter config has api_key_env, the key is read from that environment variable and sent as
a bearer token (hosted APIs). Gemini lists models as "models/<name>", so both forms are accepted
while waiting for the server. Rate-limit errors (429) wait longer before the retry.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import time

import cv2
import httpx
import numpy as np

log = logging.getLogger("vllm")


def png_data_url(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise ValueError("png encode failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


class VLLMRec:
    def __init__(self, vcfg: dict, vlm_cfg: dict):
        self.cfg = vcfg
        self.base = vcfg["base_url"].rstrip("/")
        self.model = vcfg["served_name"]
        self.prompt = vcfg["prompt"]
        self.extra_body = vcfg.get("extra_body") or {}
        self.timeout = vlm_cfg["request_timeout_s"]
        self.retries = vlm_cfg["retries"]
        self.sem = asyncio.Semaphore(int(vcfg.get("concurrency", 64)))
        key_env = vcfg.get("api_key_env")
        headers = {"Authorization": f"Bearer {os.environ[key_env]}"} if key_env else {}
        self.client = httpx.AsyncClient(timeout=self.timeout, headers=headers,
                                        limits=httpx.Limits(max_connections=256))

    async def close(self):
        await self.client.aclose()

    async def wait_ready(self, max_wait_s: int) -> None:
        t0 = time.time()
        while True:
            try:
                r = await self.client.get(f"{self.base}/models")
                ids = {m["id"] for m in r.json()["data"]} if r.status_code == 200 else set()
                if self.model in ids or f"models/{self.model}" in ids:
                    log.info("server %s ready (%s)", self.base, self.model)
                    return
            except httpx.HTTPError:
                pass
            if time.time() - t0 > max_wait_s:
                raise TimeoutError(f"vLLM server {self.base} not ready after {max_wait_s}s")
            await asyncio.sleep(10)

    async def recognize_one(self, img_bgr: np.ndarray, max_tokens: int) -> str | None:
        body = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": int(max_tokens),
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": png_data_url(img_bgr)}},
                {"type": "text", "text": self.prompt},
            ]}],
            **self.extra_body,
        }
        async with self.sem:
            for attempt in range(self.retries + 1):
                try:
                    r = await self.client.post(f"{self.base}/chat/completions", json=body)
                    r.raise_for_status()
                    return r.json()["choices"][0]["message"]["content"] or ""
                except (httpx.HTTPError, KeyError, ValueError) as e:
                    if attempt == self.retries:
                        log.warning("request failed after %d tries: %s", attempt + 1, e)
                        return None
                    rate_limited = isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 429
                    await asyncio.sleep((20 if rate_limited else 1) * 2 ** attempt + 0.1 * attempt)
        return None
