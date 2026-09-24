"""MIMIC-IV v3.1 (hosp module) -> Fact stream + most-recent-lab questions, mirroring eicu_loader.

Same value-disambiguation regime as eICU: a lab (itemid -> label via d_labitems) is measured many times
per admission at charttime; only the LAST value is current, the rest are superseded (valid_end = next
same-itemid charttime). This is the regime where validity-aware eviction wins.

Data: set MIMIC_DATA to the MIMIC-IV 3.1 hosp directory containing labevents, d_labitems,
and admissions. labevents is sorted by subject_id, so we do a BOUNDED early-stop scan
(stop once n long-stay admissions are fully covered) rather than reading the whole file.

CLI:  .venv/bin/python mimic_loader.py --inspect
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from clinical_facts import Fact  # canonical Fact -> drop-in for every arch / controller

DATA_DIR = Path(os.environ.get("MIMIC_DATA", "/path/to/mimiciv/3.1/hosp"))


def labitems(data_dir=DATA_DIR):
    d = pd.read_csv(data_dir / "d_labitems.csv.gz", usecols=["itemid", "label"])
    return dict(zip(d["itemid"].astype(int), d["label"].astype(str)))


def _hours(t, admit):
    return (pd.Timestamp(t) - pd.Timestamp(admit)).total_seconds() / 3600.0


def pick_cohort(n=25, min_labs=40, min_los_days=3.0, max_scan_rows=60_000_000, data_dir=DATA_DIR):
    """Pick n long-LOS admissions and return (hadm_ids, lab_df, admit_map). Bounded early-stop scan over
    labevents (sorted by subject_id): a hadm is COMPLETE once we've moved past its subject_id, so we keep
    only complete + qualifying stays -> no truncated 'most recent' values."""
    adm = pd.read_csv(data_dir / "admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime", "dischtime"])
    adm = adm.dropna(subset=["hadm_id"]).copy()
    adm["hadm_id"] = adm["hadm_id"].astype(int)
    adm["admittime"] = pd.to_datetime(adm["admittime"])
    adm["dischtime"] = pd.to_datetime(adm["dischtime"])
    los = (adm["dischtime"] - adm["admittime"]).dt.total_seconds() / 86400.0
    cand = adm[los >= min_los_days]
    cand_ids = set(cand["hadm_id"])
    admit_map = dict(zip(cand["hadm_id"], cand["admittime"]))

    use = ["subject_id", "hadm_id", "itemid", "charttime", "valuenum", "valueuom",
           "ref_range_lower", "ref_range_upper"]
    parts = []
    seen_max_subj = 0
    scanned = 0
    for ch in pd.read_csv(data_dir / "labevents.csv.gz", usecols=use, chunksize=5_000_000):
        scanned += len(ch)
        seen_max_subj = max(seen_max_subj, int(ch["subject_id"].max()))
        ch = ch.dropna(subset=["hadm_id", "valuenum"]).copy()
        ch["hadm_id"] = ch["hadm_id"].astype(int)
        parts.append(ch[ch["hadm_id"].isin(cand_ids)])
        lab = pd.concat(parts, ignore_index=True)
        hs = lab.groupby("hadm_id").agg(subj=("subject_id", "first"), nlab=("itemid", "size"))
        complete = hs[(hs["subj"] < seen_max_subj) & (hs["nlab"] >= min_labs)]
        if len(complete) >= n or scanned >= max_scan_rows:
            break

    lab = pd.concat(parts, ignore_index=True)
    hs = lab.groupby("hadm_id").agg(subj=("subject_id", "first"), nlab=("itemid", "size"))
    keep = [int(h) for h in hs[(hs["subj"] < seen_max_subj) & (hs["nlab"] >= min_labs)].index][:n]
    lab = lab[lab["hadm_id"].isin(keep)].copy()
    return keep, lab, admit_map


def stay_facts(hadm_id, lab, items, admit_map, derive_validity=True, include_ref=False) -> list[Fact]:
    """Chronological Fact stream for one admission. Labs supersede by itemid (valid_end = next charttime).
    include_ref appends the reference range to each lab fact text (so abnormality is judged from W, not
    from the model's prior knowledge)."""
    admit = admit_map[hadm_id]
    g = lab[lab["hadm_id"] == hadm_id]
    has_ref = "ref_range_lower" in lab.columns
    facts: list[Fact] = []
    for itemid, grp in g.groupby("itemid"):
        grp = grp.sort_values("charttime")
        rows = list(grp.itertuples())
        label = items.get(int(itemid), str(itemid))
        for i, r in enumerate(rows):
            t = _hours(r.charttime, admit)
            vend = _hours(rows[i + 1].charttime, admit) if (derive_validity and i + 1 < len(rows)) else None
            uom = r.valueuom if isinstance(r.valueuom, str) else ""
            txt = f"Lab — {label}: {r.valuenum:g} {uom}".strip()
            if include_ref and has_ref:
                lo, hi = getattr(r, "ref_range_lower", None), getattr(r, "ref_range_upper", None)
                if pd.notna(lo) and pd.notna(hi):
                    txt += f" (ref {lo:g}–{hi:g})"
            facts.append(Fact(
                id=f"{hadm_id}.lab.{int(itemid)}.{i}",
                text=txt, keyword=label, synonyms=[],
                category="lab", arrival_time=t, valid_start=t, valid_end=vend,
                event_date=f"+{t:.1f}h", derivation={"concept": label}))
    facts.sort(key=lambda f: f.arrival_time)
    return facts


def build_questions(hadm_id, lab, items, admit_map, min_meas=4, max_per_stay=3):
    """Current-value questions for labs measured >= min_meas times with >= 2 distinct values."""
    admit = admit_map[hadm_id]
    g = lab[lab["hadm_id"] == hadm_id]
    out = []
    for itemid, grp in g.groupby("itemid"):
        grp = grp.sort_values("charttime")
        vals = [(float(r.valuenum), _hours(r.charttime, admit)) for r in grp.itertuples() if pd.notna(r.valuenum)]
        if len(vals) < min_meas or len({v for v, _ in vals}) < 2:
            continue
        gold, last_off = vals[-1]
        stale = sorted({f"{v:g}" for v, _ in vals[:-1] if abs(v - gold) > 1e-9})
        label = items.get(int(itemid), str(itemid))
        out.append({"labname": label, "tq_h": last_off + 0.01, "gold": f"{gold:g}", "stale": stale,
                    "question": f"What is the patient's most recent {label} value? Give just the number."})
    out.sort(key=lambda q: -len(q["stale"]))
    return out[:max_per_stay]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--stays", type=int, default=10)
    args = ap.parse_args()
    items = labitems()
    ids, lab, admit_map = pick_cohort(n=args.stays)
    print(f"cohort: {len(ids)} admissions, {len(lab)} lab rows")
    for hid in ids[:3]:
        f = stay_facts(hid, lab, items, admit_map)
        qs = build_questions(hid, lab, items, admit_map)
        sup = sum(x.valid_end is not None for x in f)
        print(f"\nhadm {hid}: {len(f)} lab facts ({sup} superseded), {len(qs)} questions")
        for q in qs:
            print(f"  Q[{q['labname']}] gold={q['gold']} stale={q['stale'][:4]} (|stale|={len(q['stale'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
