"""Minimal MIMIC-IV longitudinal cohort adapter required by MedCache experiments."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import mimic_loader as M
from clinical_facts import Fact

DATA_DIR = M.DATA_DIR


def longhorizon_cohort(
    n_subjects: int = 20,
    min_visits: int = 10,
    by: str = "volume",
    pool_mult: int = 5,
    max_scan_rows: int = 130_000_000,
    data_dir: Path = DATA_DIR,
):
    admissions = pd.read_csv(
        data_dir / "admissions.csv.gz",
        usecols=["subject_id", "hadm_id", "admittime", "dischtime"],
    ).dropna(subset=["hadm_id"])
    admissions["subject_id"] = admissions["subject_id"].astype(int)
    admissions["hadm_id"] = admissions["hadm_id"].astype(int)
    admissions["admittime"] = pd.to_datetime(admissions["admittime"])
    visit_counts = admissions.groupby("subject_id")["hadm_id"].nunique()
    qualifying = visit_counts[visit_counts >= min_visits]
    if by == "lowid":
        chosen = set(sorted(int(subject) for subject in qualifying.index)[:n_subjects])
    else:
        chosen = set(
            int(subject)
            for subject in qualifying.sort_values(ascending=False).index[: n_subjects * pool_mult]
        )
    if not chosen:
        return [], pd.DataFrame(), {}
    first_admit = (
        admissions[admissions.subject_id.isin(chosen)]
        .groupby("subject_id")["admittime"]
        .min()
        .to_dict()
    )
    columns = [
        "subject_id",
        "hadm_id",
        "itemid",
        "charttime",
        "valuenum",
        "valueuom",
        "ref_range_lower",
        "ref_range_upper",
    ]
    parts = []
    scanned = 0
    max_subject = max(chosen)
    for chunk in pd.read_csv(data_dir / "labevents.csv.gz", usecols=columns, chunksize=5_000_000):
        scanned += len(chunk)
        chunk["subject_id"] = chunk["subject_id"].astype(int)
        selected = chunk[chunk.subject_id.isin(chosen)].dropna(subset=["hadm_id", "valuenum"])
        if len(selected):
            parts.append(selected.copy())
        if (by == "lowid" and int(chunk["subject_id"].min()) > max_subject) or scanned >= max_scan_rows:
            break
    labs = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    if len(labs):
        labs["charttime"] = pd.to_datetime(labs["charttime"])
    return sorted(chosen), labs, first_admit


def subject_facts(subject_id, labs, items, first_admit) -> list[Fact]:
    patient_labs = labs[labs.subject_id == subject_id]
    first_time = pd.Timestamp(first_admit[subject_id])
    facts: list[Fact] = []
    for itemid, group in patient_labs.groupby("itemid"):
        rows = list(group.sort_values("charttime").itertuples())
        label = items.get(int(itemid), str(itemid))
        if len(label.strip()) < 3:
            continue
        for index, row in enumerate(rows):
            arrival = (pd.Timestamp(row.charttime) - first_time).total_seconds() / 3600.0
            valid_end = (
                (pd.Timestamp(rows[index + 1].charttime) - first_time).total_seconds() / 3600.0
                if index + 1 < len(rows)
                else None
            )
            unit = row.valueuom if isinstance(row.valueuom, str) else ""
            date = pd.Timestamp(row.charttime).date().isoformat()
            facts.append(
                Fact(
                    id=f"{subject_id}.{int(itemid)}.{index}",
                    text=f"[{date}] Lab — {label}: {row.valuenum:g} {unit}".strip(),
                    keyword=label,
                    synonyms=[],
                    category="lab",
                    arrival_time=arrival,
                    valid_start=arrival,
                    valid_end=valid_end,
                    event_date=date,
                    derivation={"concept": label},
                )
            )
    return sorted(facts, key=lambda fact: fact.arrival_time)
