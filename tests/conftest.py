"""Shared fixture: config.yaml with every output path moved into a temp folder."""
import copy

import pytest
import yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg(tmp_path):
    c = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    c = copy.deepcopy(c)
    for k in ("cache_pages", "out_dir", "reports", "gold"):
        c["paths"][k] = str(tmp_path / k)
    c["paths"]["state_db"] = str(tmp_path / "state.db")
    return c
