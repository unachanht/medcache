"""Clinician-annotation harness (PREPARE). Assembles a REAL MIMIC patient's full record — labs (validity-
curated + creatinine trajectory) + real medications (prescriptions) + real notes (discharge/radiology) — gives
every item a stable ATOM ID, renders a clinician-readable markdown, and emits a per-patient authoring TEMPLATE
the clinician fills with patient-specific MCQs (question / options / gold / supporting_atom_ids / specialty /
rationale / reviewer_id).

Two clinicians each fill a copy (reviewer_1, reviewer_2); `annotate_load.py` then validates, computes Cohen's
kappa on the gold labels, and flags disagreements for adjudication. This produces genuine clinician gold; it
does NOT author anything itself.

Run:  HF_HOME=/data/hf_home .venv/bin/python scripts/annotate_prepare.py --n 20 --out annotations
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments"))

from pipeline import specialist_memory as SM  # noqa: E402
from pipeline.real_notes import load_notes  # noqa: E402
from _evidence_extractor import _fval, _matches  # noqa: E402

PRESC = Path(os.environ.get("MIMIC_PRESCRIPTIONS", Path(os.environ.get("MIMIC_DATA", "/path/to/mimiciv/3.1/hosp")) / "prescriptions.csv.gz"))


def load_prescriptions(subject_ids, first_admit):
    want = set(int(s) for s in subject_ids)
    if not want:
        return {}
    maxid = max(want); out = {}
    for ch in pd.read_csv(PRESC, usecols=["subject_id", "drug", "dose_val_rx", "dose_unit_rx", "starttime", "stoptime"],
                          chunksize=300000, dtype={"subject_id": int}):
        sub = ch[ch.subject_id.isin(want)]
        for r in sub.itertuples():
            out.setdefault(int(r.subject_id), []).append(
                {"drug": str(r.drug), "dose": f"{r.dose_val_rx} {r.dose_unit_rx}".strip(),
                 "start": str(r.starttime)[:10], "stop": str(r.stoptime)[:10]})
        if int(ch.subject_id.min()) > maxid:
            break
    return out


def assemble(sid, facts, tq, presc, notes, t0):
    """Return (atoms, sections). atoms: [{id,text,kind,time}]; sections for rendering."""
    atoms, labs_sec, med_sec, note_sec = [], [], [], []
    # labs: validity-curated current values + creatinine trajectory
    curated = SM.central_curated(facts, tq)
    creat = sorted([f for f in facts if _matches(f, ["creatinine"]) and _fval(f) is not None and f.arrival_time <= tq],
                   key=lambda f: f.arrival_time)
    li = 0
    for f in sorted([x for x in curated if x.category == "lab"], key=lambda x: (x.keyword, x.arrival_time)):
        li += 1; aid = f"L{li:03d}"; line = f"[{aid}] {f.text}"
        atoms.append({"id": aid, "text": f.text, "kind": "lab", "time": f.event_date}); labs_sec.append(line)
    # a compact creatinine trajectory (validity/trend questions)
    if len(creat) >= 2:
        traj = "; ".join(f"{_fval(f):g}@{f.event_date}" for f in creat[-8:])
        atoms.append({"id": "LTRAJ", "text": f"creatinine trajectory: {traj}", "kind": "lab_traj", "time": None})
        labs_sec.append(f"[LTRAJ] creatinine trajectory (recent): {traj}")
    # meds
    for i, m in enumerate(presc.get(sid, [])[:60], 1):
        aid = f"M{i:03d}"; txt = f"{m['drug']} {m['dose']} (start {m['start']}, stop {m['stop']})"
        atoms.append({"id": aid, "text": txt, "kind": "med", "time": m["start"]}); med_sec.append(f"[{aid}] {txt}")
    # notes (real discharge/radiology, truncated)
    for i, nt in enumerate(notes.get(sid, [])[:8], 1):
        aid = f"N{i:03d}"; txt = f"({nt['note_type']} {str(nt['charttime'])[:10]}) {nt['text']}"
        atoms.append({"id": aid, "text": txt, "kind": "note", "time": str(nt["charttime"])[:10]}); note_sec.append(f"[{aid}] {txt}")
    return atoms, {"Medications": med_sec, "Labs (validity-curated current values + trajectory)": labs_sec,
                   "Notes (real discharge / radiology)": note_sec}


# available full specialty guideline corpora the gold must derive from (patient evidence + guideline -> answer)
GUIDELINE_CORPORA = {"nephrology": "KDIGO-2012", "endocrinology": "ADA-2025", "anticoagulation": "apixaban-FDA",
                     "cardiology": "ACC-AHA-HF", "broad": "MedRAG-textbooks"}


def render_md(sid, tq_date, sections):
    out = [f"# Patient {sid} — ATOMIZED record (validity-curated; for authoring + curated/distributed systems)\n",
           f"_Assessment/last-data time: {tq_date}. Each atom carries a date; set a per-question record_cutoff so "
           "the question is answerable only from atoms dated <= cutoff (prevents downstream/discharge leakage). "
           "Older superseded values exist; validity questions may reference them via the trajectory._\n"]
    for name, lines in sections.items():
        out.append(f"\n## {name}\n")
        out += (lines if lines else ["_(none)_"])
    return "\n".join(out) + "\n"


def render_raw(sid, facts, presc, notes, tq_date):
    """The RAW record (original labs+meds+notes, unprocessed) — ONLY for Central-Full / Central-RAG, so the
    long-context baseline does NOT get extraction/compilation for free. Curated/distributed systems use atoms."""
    lines = [f"# Patient {sid} RAW record (Central-Full / Central-RAG ONLY)", f"Assessment: {tq_date}", "", "LABS:"]
    lines += [f.text for f in sorted(facts, key=lambda f: f.arrival_time)]
    lines += ["", "MEDICATIONS:"] + [f"{m['drug']} {m['dose']} (start {m['start']} stop {m['stop']})" for m in presc.get(sid, [])]
    lines += ["", "NOTES:"] + [f"({nt['note_type']} {str(nt['charttime'])[:10]}) {nt['text']}" for nt in notes.get(sid, [])]
    return "\n".join(lines) + "\n"


def template(sid, atoms, cutoff_default):
    return {"patient_id": sid, "reviewer_id": "reviewer1", "record_cutoff_default": cutoff_default,
            "available_guideline_corpora": GUIDELINE_CORPORA, "atoms": atoms,
            "instructions": (
                "Author 3-6 patient-SPECIFIC reasoning MCQs answerable ONLY from THIS record + full specialty "
                "guideline knowledge. For each MCQ fill EVERY field: 4 option TEXTS (order as written); "
                "gold_index (0-3) and gold_text (must equal options[gold_index]) — the CANONICAL decision (do "
                "not rely on the letter); decision_timestamp (when the decision is made) and record_cutoff "
                "(atoms dated AFTER this are hidden — the question must be answerable from atoms <= cutoff; set "
                "an intra-admission cutoff if the discharge summary would leak the answer, or the discharge "
                "index time for an explicitly retrospective decision); supporting_atom_ids (all must be dated "
                "<= record_cutoff); supporting_guideline_ids (e.g. 'KDIGO-2012:2.1.1') and guideline_version — "
                "the gold must follow from patient evidence + these guideline clauses, not personal habit; "
                "required_specialties; answerable (yes/no); ambiguity_or_missing_information; specialty; "
                "cross_specialty (>=1 MCQ must be true); rationale."),
            "mcqs": [{"question": "", "options": ["", "", "", ""], "gold_index": 0, "gold_text": "",
                      "decision_timestamp": "", "record_cutoff": cutoff_default,
                      "supporting_atom_ids": [], "supporting_guideline_ids": [], "guideline_version": "",
                      "required_specialties": [], "answerable": "yes", "ambiguity_or_missing_information": "",
                      "specialty": "", "cross_specialty": False, "rationale": ""} for _ in range(4)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--pool", type=int, default=40)
    ap.add_argument("--min-visits", type=int, default=8)
    ap.add_argument("--out", default="annotations")
    args = ap.parse_args()
    import mimic_loader as M
    from mimic_longhorizon import longhorizon_cohort, subject_facts
    items = M.labitems()
    ids, lab, first_admit = longhorizon_cohort(args.pool, args.min_visits, by="lowid")
    cohort = []
    for sid in ids:
        f = subject_facts(sid, lab, items, first_admit)
        if f:
            cohort.append((sid, f))
        if len(cohort) >= args.n:
            break
    sids = [s for s, _ in cohort]
    presc = load_prescriptions(sids, first_admit)
    notes = load_notes(sids)
    outdir = REPO / args.out; outdir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for sid, facts in cohort:
        tq = max(f.arrival_time for f in facts) + 1.0
        tq_date = max((f.event_date for f in facts), default="?")
        t0 = pd.Timestamp(first_admit[sid])
        atoms, sections = assemble(sid, facts, tq, presc, notes, t0)
        (outdir / f"patient_{sid}.md").write_text(render_md(sid, tq_date, sections))            # atomized (curated systems)
        (outdir / f"patient_{sid}.raw.txt").write_text(render_raw(sid, facts, presc, notes, tq_date))  # raw (Central-Full/RAG only)
        p = outdir / f"patient_{sid}.reviewer1.template.json"
        if not p.exists():
            p.write_text(json.dumps(template(sid, atoms, tq_date), indent=2))  # reviewer2 gets an ANSWER SHEET, not an authoring template
        manifest.append({"patient_id": sid, "n_atoms": len(atoms), "n_meds": len(presc.get(sid, [])),
                         "n_notes": len(notes.get(sid, []))})
    (outdir / "manifest.json").write_text(json.dumps({"n_patients": len(cohort), "patients": manifest,
                                                      "schema": "question/options/gold/supporting_atom_ids/specialty/cross_specialty/rationale"}, indent=2))
    print(f"[prepare] wrote {len(cohort)} patient records + reviewer1/reviewer2 templates to {outdir}/")
    print("  atoms/patient (median):", sorted(m["n_atoms"] for m in manifest)[len(manifest)//2])
    print("  next: 2 clinicians each fill patient_<sid>.reviewerN.template.json, then run annotate_load.py")


if __name__ == "__main__":
    raise SystemExit(main())
