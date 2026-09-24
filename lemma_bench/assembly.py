"""Fact and evidence-atom construction ported from the original MIMIC pipeline."""
import re
import pandas as pd
from .facts import Fact
from . import curation as SM

def _fval(f):
    """Parse the numeric value out of a fact's text (e.g. 'Creatinine: 1.1 mg/dL' -> 1.1)."""
    try:
        return float(re.findall(r"-?\d+(?:\.\d+)?", f.text.split(":", 1)[1])[0])
    except (IndexError, ValueError, AttributeError):
        return None


def _matches(f, keys):
    hay = f"{(f.keyword or '')} {f.text}".lower()
    return any(k in hay for k in keys)

def subject_facts(subject_id, lab, items, first_admit) -> list[Fact]:
    """Chronological cross-visit Fact stream for one PATIENT (all admissions). arrival_time = hours since
    the patient's first admission (horizon spans years). Labs supersede by concept ACROSS visits:
    valid_end = next same-itemid charttime (possibly a later admission)."""
    g = lab[lab.subject_id == subject_id]
    t0 = pd.Timestamp(first_admit[subject_id])
    facts: list[Fact] = []
    for itemid, grp in g.groupby("itemid"):
        grp = grp.sort_values("charttime", kind="stable")
        rows = list(grp.itertuples())
        label = items.get(int(itemid), str(itemid))
        if len(label.strip()) < 3:                                  # skip junk single/double-char labs
            continue
        for i, r in enumerate(rows):
            t = (pd.Timestamp(r.charttime) - t0).total_seconds() / 3600.0
            vend = ((pd.Timestamp(rows[i + 1].charttime) - t0).total_seconds() / 3600.0) if i + 1 < len(rows) else None
            uom = r.valueuom if isinstance(r.valueuom, str) else ""
            date = pd.Timestamp(r.charttime).date().isoformat()
            txt = f"[{date}] Lab — {label}: {r.valuenum:g} {uom}".strip()
            facts.append(Fact(id=f"{subject_id}.{int(itemid)}.{i}", text=txt, keyword=label, synonyms=[],
                              category="lab", arrival_time=t, valid_start=t, valid_end=vend,
                              event_date=date, derivation={"concept": label}))
    facts.sort(key=lambda f: f.arrival_time)
    return facts

GUIDELINE_CORPORA = {"nephrology": "KDIGO-2012", "endocrinology": "ADA-2025", "anticoagulation": "apixaban-FDA", "cardiology": "ACC-AHA-HF"}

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
    # Medication and note inputs have already been bounded to the record cutoff.
    for i, m in enumerate(presc.get(sid, [])[:60], 1):
        aid = f"M{i:03d}"; txt = f"{m['drug']} {m['dose']} (start {m['start']}, stop {m['stop']})"
        atoms.append({"id": aid, "text": txt, "kind": "med", "time": m["start"]}); med_sec.append(f"[{aid}] {txt}")
    # notes (real discharge/radiology, truncated)
    for i, nt in enumerate(notes.get(sid, [])[:8], 1):
        aid = f"N{i:03d}"; txt = f"({nt['note_type']} {str(nt['charttime'])[:10]}) {nt['text']}"
        atoms.append({"id": aid, "text": txt, "kind": "note", "time": str(nt["charttime"])[:10]}); note_sec.append(f"[{aid}] {txt}")
    return atoms, {"Medications": med_sec, "Labs (validity-curated current values + trajectory)": labs_sec,
                   "Notes (real discharge / radiology)": note_sec}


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
