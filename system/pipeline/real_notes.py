"""Load REAL MIMIC-IV-Note (discharge + radiology) for a set of subject_ids and cache them, so the LongMedBench
reproduction uses real clinical notes instead of synthetic ones. Notes are joined to our cohort by subject_id.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
NOTE_DIR = Path(os.environ.get("MIMIC_NOTE_DATA", "/path/to/mimic-iv-note/2.2/note"))
from repro_paths import CACHE_DIR as REPRO_CACHE_DIR  # noqa: E402

CACHE = REPRO_CACHE_DIR / "cohort_notes_cache.jsonl"


def load_notes(subject_ids, kinds=("radiology", "discharge"), max_words=260, use_cache=True):
    """Return {subject_id: [ {note_type, charttime, text} ... ]} for the given subjects. Early-stopping chunk
    scan (cohort ids are low -> near the file start). Caches to a small jsonl keyed by the id-set."""
    want = set(int(s) for s in subject_ids)
    if not want:
        return {}
    key_payload = json.dumps(
        {
            "schema": 2,
            "subject_ids": sorted(want),
            "kinds": list(kinds),
            "max_words": int(max_words),
            "note_dir": str(NOTE_DIR.expanduser().resolve()),
        },
        sort_keys=True,
    )
    key = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
    if use_cache and CACHE.is_file():
        cached = [json.loads(l) for l in CACHE.read_text().splitlines() if l.strip()]
        if cached and cached[0].get("_key") == key:
            out = {}
            for r in cached[1:]:
                out.setdefault(r["subject_id"], []).append({k: r[k] for k in ("note_type", "charttime", "text")})
            return out
    out = {}
    maxid = max(want)
    for kind in kinds:
        f = NOTE_DIR / f"{kind}.csv.gz"
        if not f.is_file():
            continue
        for ch in pd.read_csv(f, usecols=["subject_id", "note_type", "charttime", "text"], chunksize=20000,
                              dtype={"subject_id": int}):
            sub = ch[ch.subject_id.isin(want)]
            for r in sub.itertuples():
                txt = " ".join(str(r.text).split()[:max_words])
                out.setdefault(int(r.subject_id), []).append(
                    {"note_type": str(r.note_type), "charttime": str(r.charttime), "text": txt})
            if int(ch.subject_id.min()) > maxid:
                break
    if use_cache:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("w") as fh:
            fh.write(json.dumps({"_key": key}) + "\n")
            for sid, notes in out.items():
                for n in notes:
                    fh.write(json.dumps({"subject_id": sid, **n}) + "\n")
    return out
