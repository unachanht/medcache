"""Cache the longhorizon cohort so the slow labevents scan runs ONCE, not on every script start.
`get_cohort(pool, min_visits)` pickles (ids, lab_df, first_admit) and reloads it on subsequent calls."""
from __future__ import annotations

import hashlib
import os
import pickle
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from repro_paths import CACHE_DIR as REPRO_CACHE_DIR  # noqa: E402

CACHE_DIR = REPRO_CACHE_DIR / "cohort"


def _source_fingerprint() -> str:
    """Identify the configured MIMIC source so caches cannot cross datasets."""
    root = Path(os.environ.get("MIMIC_DATA", "/path/to/mimiciv/3.1/hosp")).expanduser().resolve()
    identity = [str(root)]
    for name in ("admissions.csv.gz", "d_labitems.csv.gz", "labevents.csv.gz"):
        path = root / name
        if path.is_file():
            stat = path.stat()
            identity.append(f"{name}:{stat.st_size}:{stat.st_mtime_ns}")
        else:
            identity.append(f"{name}:missing")
    return hashlib.sha256("\n".join(identity).encode("utf-8")).hexdigest()[:16]


def get_cohort(pool, min_visits, by="lowid"):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"cohort_v2_{_source_fingerprint()}_{by}_{pool}_{min_visits}.pkl"
    if p.exists():
        t0 = time.time()
        with p.open("rb") as fh:
            obj = pickle.load(fh)
        print(f"[cohort_cache] loaded {p.name} ({len(obj[0])} ids) in {time.time()-t0:.1f}s", flush=True)
        return obj
    sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments"))
    from mimic_longhorizon import longhorizon_cohort
    t0 = time.time()
    obj = longhorizon_cohort(pool, min_visits, by=by)
    with p.open("wb") as fh:
        pickle.dump(obj, fh)
    print(f"[cohort_cache] built {p.name} ({len(obj[0])} ids) in {time.time()-t0:.0f}s -> cached", flush=True)
    return obj
