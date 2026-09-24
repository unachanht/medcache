"""eICU-CRD 2.0 -> medcache Fact adapter.

eICU is a multi-center ICU database (PhysioNet). It is the real-data realization of two regimes the
validity-aware controller cares about:
  - DENSE SUPERSESSION: a lab (glucose, potassium, creatinine, ...) is re-measured many times per stay,
    so each value is superseded by the next -> clean, frequent `valid_end`.
  - OLD-BUT-VALID: chronic facts (past medical history, allergies) stay valid for the whole stay while
    vitals/labs churn -> under a tight budget, recency evicts them but validity keeps them. This is the
    regime where validity-aware eviction is supposed to beat LRU.

Times in eICU are integer OFFSETS in minutes from unit admission (de-identified). We carry them as HOURS
(offset/60) in `valid_start`/`valid_end`; `event_date` keeps a readable "+Xh" tag.

  eICU table/row                         -> medcache Fact
  ────────────────────────────────────────────────────────
  lab (labname @ labresultoffset)        -> "Lab — <labname>: <value> <unit>"; valid_end = next same-labname offset
  pastHistory (pasthistoryvalue)         -> "History: <value>"; valid_end = None (chronic, valid whole stay)
  allergy (allergyname/drugname)         -> "Allergy: <name>"; valid_end = None
  diagnosis (diagnosisstring @ offset)   -> "Diagnosis: <string>"; valid_end = None (point-in-time, kept open)
  medication (drugname, start..stop)     -> "Med: <drug> <dose>"; valid_end = drugstopoffset (order ends)

Data: download eICU-CRD 2.0 from PhysioNet; point --data or EICU_DATA at the
directory containing the *.csv.gz files.

Validate the schema against the real files:  .venv/bin/python eicu_loader.py --inspect [--data DIR]
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

import pandas as pd

from clinical_facts import Fact  # reuse the canonical Fact -> drop-in for every arch / controller

DATA_DIR = Path(os.environ.get("EICU_DATA", "/path/to/eicu-crd/2.0"))

# table -> (stay-id col, columns we need). Kept minimal to bound memory on the big tables.
_NEED = {
    "patient": ["patientunitstayid", "uniquepid", "gender", "age", "unitdischargeoffset",
                "hospitaldischargestatus", "apacheadmissiondx"],
    "lab": ["patientunitstayid", "labresultoffset", "labname", "labresult", "labresulttext",
            "labmeasurenamesystem"],
    "pastHistory": ["patientunitstayid", "pasthistoryoffset", "pasthistoryvalue", "pasthistorypath"],
    "allergy": ["patientunitstayid", "allergyoffset", "allergyname", "drugname"],
    "diagnosis": ["patientunitstayid", "diagnosisoffset", "diagnosisstring", "diagnosispriority"],
    "medication": ["patientunitstayid", "drugstartoffset", "drugstopoffset", "drugname", "dosage"],
}


def _path(name, data_dir):
    for cand in (data_dir / f"{name}.csv.gz", data_dir / f"{name}.csv"):
        if cand.exists():
            return cand
    return None


def _read(name, data_dir, stay_ids=None, chunksize=1_000_000):
    """Read a table (only the needed columns), optionally filtered to a set of stay ids (chunked so the
    big tables — lab is ~10s of millions of rows — never load whole)."""
    path = _path(name, data_dir)
    if path is None:
        return pd.DataFrame(columns=_NEED.get(name, []))
    cols = _NEED.get(name)
    # tolerate schema drift: keep only columns that actually exist
    head = pd.read_csv(path, nrows=0)
    use = [c for c in (cols or head.columns) if c in head.columns]
    if stay_ids is None:
        return pd.read_csv(path, usecols=use)
    sid = set(stay_ids)
    parts = []
    for ch in pd.read_csv(path, usecols=use, chunksize=chunksize):
        parts.append(ch[ch["patientunitstayid"].isin(sid)])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=use)


def cohort(data_dir=DATA_DIR, n=100, min_los_hours=24, min_labs=40):
    """Pick `n` ICU stays with a reasonable length of stay and enough labs (so supersession exists).
    Returns a list of patientunitstayid (ints)."""
    pat = _read("patient", data_dir)
    pat = pat[pd.to_numeric(pat["unitdischargeoffset"], errors="coerce") >= min_los_hours * 60]
    cand = pat["patientunitstayid"].tolist()
    # count labs per stay (chunked) to require min_labs
    counts = defaultdict(int)
    path = _path("lab", data_dir)
    if path is not None:
        sid = set(cand)
        for ch in pd.read_csv(path, usecols=["patientunitstayid"], chunksize=2_000_000):
            for s in ch["patientunitstayid"][ch["patientunitstayid"].isin(sid)]:
                counts[s] += 1
    keep = [s for s in cand if counts.get(s, 0) >= min_labs]
    return sorted(keep)[:n]


def load_tables(stay_ids, data_dir=DATA_DIR):
    """Read every needed table ONCE, filtered to the cohort -> {name: df}. Reuse across stay_facts()."""
    return {name: _read(name, data_dir, stay_ids=stay_ids) for name in _NEED if name != "patient"}


def _hr(off):
    return float(off) / 60.0


# eICU abbreviates the same clinical concepts that the ownership registry names in full (MIMIC's lab
# vocabulary). Ownership matches on concept strings, so without this map ~48% of eICU facts are unowned and
# routing degrades for a purely lexical reason. The map rewrites the concept to the registry's canonical name
# and leaves the rendered text as recorded, so the eICU value a specialist reads is still verbatim.
EICU_CONCEPT_SYNONYMS = {
    "hgb": "hemoglobin", "hct": "hematocrit", "rbc": "red blood cell",
    "wbc x 1000": "white blood cell", "wbc": "white blood cell", "mcv": "mcv", "mch": "mch",
    "-polys": "white blood cell differential", "-monos": "white blood cell differential",
    "-lymphs": "white blood cell differential", "-eos": "white blood cell differential",
    "-basos": "white blood cell differential", "platelets x 1000": "platelet",
    "bun": "urea nitrogen", "hco3": "bicarbonate", "total co2": "bicarbonate",
    "pt": "prothrombin time inr", "pt - inr": "inr", "ptt": "ptt",
    "ph": "arterial ph", "paco2": "arterial pco2", "pao2": "arterial po2",
    "fio2": "fraction inspired oxygen", "base deficit": "base deficit",
    "alt (sgpt)": "alanine aminotransferase", "ast (sgot)": "asparate aminotransferase",
    "total bilirubin": "bilirubin", "direct bilirubin": "bilirubin",
    "alkaline phos.": "alkaline phosphatase", "albumin": "albumin",
    "creatinine": "creatinine", "glucose": "glucose", "potassium": "potassium",
    "sodium": "sodium", "chloride": "chloride", "calcium": "calcium", "magnesium": "magnesium",
    "phosphate": "phosphate", "lactate": "lactate", "troponin - i": "troponin",
    "troponin - t": "troponin", "bnp": "bnp", "hba1c": "hemoglobin a1c",
}


def canonical_concept(labname):
    """eICU labname -> the ownership registry's concept string (identity when already canonical)."""
    k = str(labname).strip().lower()
    return EICU_CONCEPT_SYNONYMS.get(k, k)


def stay_facts(stay_id, tables, derive_validity=True, include_meds=True) -> list[Fact]:
    """Chronological Fact stream for one ICU stay. Labs supersede by labname (dense `valid_end`);
    pastHistory/allergy/diagnosis stay open (chronic / point-in-time); meds close at drugstopoffset."""
    facts: list[Fact] = []

    lab = tables.get("lab")
    if lab is not None and len(lab):
        g = lab[lab["patientunitstayid"] == stay_id]
        for name, grp in g.groupby("labname"):
            grp = grp.sort_values("labresultoffset")
            offs = grp["labresultoffset"].tolist()
            for i, (_, r) in enumerate(grp.iterrows()):
                val = r.get("labresult")
                val = r.get("labresulttext") if (val is None or pd.isna(val)) else val
                unit = r.get("labmeasurenamesystem") or ""
                vend = _hr(offs[i + 1]) if (derive_validity and i + 1 < len(offs)) else None
                canon = canonical_concept(name)
                facts.append(Fact(
                    id=f"{stay_id}.lab.{name}.{int(r['labresultoffset'])}",
                    text=f"Lab — {name}: {val} {unit}".strip(), keyword=canon,
                    synonyms=[str(name)] if canon != str(name).lower() else [],
                    category="lab", arrival_time=_hr(r["labresultoffset"]),
                    valid_start=_hr(r["labresultoffset"]), valid_end=vend,
                    event_date=f"+{_hr(r['labresultoffset']):.1f}h",
                    derivation={"concept": canon, "source_labname": str(name)}))

    def _open(name, off_col, render, cat):
        df = tables.get(name)
        if df is None or not len(df):
            return
        for _, r in df[df["patientunitstayid"] == stay_id].iterrows():
            off = r.get(off_col)
            if off is None or pd.isna(off):
                off = 0
            txt = render(r)
            if not txt:
                continue
            facts.append(Fact(id=f"{stay_id}.{cat}.{len(facts)}", text=txt, keyword="", synonyms=[],
                              category=cat, arrival_time=_hr(off), valid_start=_hr(off), valid_end=None,
                              event_date=f"+{_hr(off):.1f}h", derivation=None))

    _open("pastHistory", "pasthistoryoffset", lambda r: f"History: {r.get('pasthistoryvalue')}"
          if pd.notna(r.get("pasthistoryvalue")) else None, "history")
    _open("allergy", "allergyoffset",
          lambda r: f"Allergy: {r.get('allergyname') or r.get('drugname')}"
          if pd.notna(r.get("allergyname")) or pd.notna(r.get("drugname")) else None, "allergy")
    _open("diagnosis", "diagnosisoffset", lambda r: f"Diagnosis: {r.get('diagnosisstring')}"
          if pd.notna(r.get("diagnosisstring")) else None, "diagnosis")

    if include_meds:
        med = tables.get("medication")
        if med is not None and len(med):
            for _, r in med[med["patientunitstayid"] == stay_id].iterrows():
                start = r.get("drugstartoffset")
                if start is None or pd.isna(start):
                    continue
                stop = r.get("drugstopoffset")
                vend = _hr(stop) if (derive_validity and pd.notna(stop) and stop != start) else None
                facts.append(Fact(id=f"{stay_id}.med.{len(facts)}",
                                  text=f"Med: {r.get('drugname')} {r.get('dosage') or ''}".strip(),
                                  keyword="", synonyms=[], category="medication",
                                  arrival_time=_hr(start), valid_start=_hr(start), valid_end=vend,
                                  event_date=f"+{_hr(start):.1f}h", derivation=None))

    facts.sort(key=lambda f: (f.valid_start, f.id))
    return facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_DIR))
    ap.add_argument("--inspect", action="store_true", help="validate schema + show a sample fact stream")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    data = Path(args.data)

    print(f"[eicu] data dir: {data}")
    found = {name: (_path(name, data) is not None) for name in _NEED}
    print("  tables found:", {k: v for k, v in found.items()})
    if not any(found.values()):
        raise SystemExit("no eICU tables found — check --data points at the dir with the *.csv.gz files")

    if args.inspect:
        ids = cohort(data, n=args.n)
        print(f"  cohort (LOS≥24h, ≥40 labs): {len(ids)} stays; sample ids {ids[:5]}")
        if not ids:
            return
        tabs = load_tables(ids[:5], data)
        f = stay_facts(ids[0], tabs)
        sup = sum(x.valid_end is not None for x in f)
        chronic = sum(x.category in ("history", "allergy") for x in f)
        print(f"\n  stay {ids[0]}: {len(f)} facts | superseded(lab/med) {sup} ({sup/max(len(f),1):.0%}) "
              f"| chronic(open) {chronic}")
        for x in f[:4] + [x for x in f if x.category == "history"][:2]:
            ve = f"{x.valid_end:.1f}h" if x.valid_end is not None else "open"
            print(f"    [{x.event_date:>8} -> {ve:>6}] ({x.category}) {x.text[:80]}")


if __name__ == "__main__":
    main()
