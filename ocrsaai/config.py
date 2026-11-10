"""Loads config.yaml (path from $OCR_CONFIG). vote_cfg_hash hashes the settings that change
what a label means (voters, vote rules, detectors); it is stored with every record."""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import yaml


@lru_cache(maxsize=1)
def load(path: str | None = None) -> dict:
    p = Path(path or os.environ.get("OCR_CONFIG", "config.yaml"))
    with p.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def vote_cfg_hash(cfg: dict) -> str:
    keyed = {"vote": cfg["vote"], "voters": cfg["voters"], "detect": cfg["detect"]}
    return hashlib.sha1(json.dumps(keyed, sort_keys=True).encode()).hexdigest()[:12]
