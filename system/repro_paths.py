"""Shared filesystem layout for the reproduction snapshot."""

from __future__ import annotations

import os
from pathlib import Path

SYSTEM_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SYSTEM_ROOT.parent
EXPERIMENT_DATA_ROOT = REPO_ROOT / "experiment_data"
REPORTED_RESULTS_DIR = EXPERIMENT_DATA_ROOT / "results"
GENERATED_RESULTS_DIR = Path(
    os.environ.get("MEDCACHE_OUTPUT_DIR", EXPERIMENT_DATA_ROOT / "generated")
).expanduser().resolve()
CACHE_DIR = EXPERIMENT_DATA_ROOT / "cache"


def ensure_runtime_dirs() -> None:
    GENERATED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
