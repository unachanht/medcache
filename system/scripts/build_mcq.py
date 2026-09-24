"""Auto-build the 100-patient patient-specific MCQ benchmark (Exp 2 scale). Per patient: 5 MCQs = 3 CROSS-
specialty REASONING (>=2 specialties, must integrate patient evidence + guideline clauses) + 2 RETRIEVAL
(single-specialty fact lookup from the record). q36 authors them grounded in the REAL record atoms + the full
specialty guideline modules, filling the FROZEN schema (question / 4 option texts / gold_text / record_cutoff /
supporting_atom_ids / supporting_guideline_ids / required_specialties / specialty / cross_specialty).

MODEL-authored (NOT clinician gold) — `verify_mcq.py` filters for grounded/necessary items, and a small
clinician-verified subset calibrates reliability. Writes annotations/gen/patient_<sid>.generated.json.

Run:  HF_HOME=/data/hf_home .venv/bin/python scripts/build_mcq.py --config configs/unified_qwen36_vllm.yaml --n 100
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments"))

from pipeline.expert_executor import make_backend  # noqa: E402
from pipeline.guideline_registry import GuidelineRegistry  # noqa: E402
from pipeline import specialist_memory as SM  # noqa: E402
from annotate_prepare import assemble, load_prescriptions, GUIDELINE_CORPORA  # noqa: E402
from pipeline.real_notes import load_notes  # noqa: E402

FULL = {"nephrology": "nephrology_full", "cardiology": "cardiology_full", "endocrinology": "endocrinology_full",
        "hematology": "anticoagulation_full", "pharmacy": "anticoagulation_full",
        "hepatology": "hepatology_full", "critical_care": "critical_care_full", "pulmonology": "pulmonology_full",
        "neurology": "neurology_full", "infectious_disease": "infectious_disease_full"}  # K-expansion distractors
GVER = {"nephrology": "KDIGO-2012", "cardiology": "ACC-AHA-HF", "endocrinology": "ADA-2025",
        "hematology": "apixaban-FDA", "pharmacy": "apixaban-FDA", "hepatology": "AASLD", "critical_care": "SSC",
        "pulmonology": "ATS", "neurology": "AAN", "infectious_disease": "IDSA"}
_JSON = re.compile(r"\{.*\}", re.S)


def gen_json(be, prompt, max_new=1500, retries=2):
    for _ in range(retries + 1):
        text, _ = be.client.chat("", prompt + "\nReason briefly if needed, then output the JSON object last.",
                                 max_tokens=max_new)
        m = _JSON.search(text or "")
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                continue
    return None


def normalize(j):
    """Fix common generation issues: strip 'A.'/'1)' prefixes from option texts, ensure gold_text==options[gi]."""
    if not isinstance(j, dict) or not isinstance(j.get("options"), list) or len(j["options"]) != 4:
        return None
    # strip ONLY letter list-markers ("A. "/"B) "/"c: ") — never digit prefixes, which would
    # corrupt decimal lab values ("2.2 mg/dL" -> "2 mg/dL").
    _pfx = re.compile(r"^\s*[A-Da-d][\.\):]\s+")
    opts = [_pfx.sub("", str(o)).strip() for o in j["options"]]
    if len(set(opts)) != 4 or not all(opts):
        return None
    gi = j.get("gold_index")
    if not isinstance(gi, int) or gi not in range(4):
        gt = _pfx.sub("", str(j.get("gold_text", ""))).strip()
        gi = opts.index(gt) if gt in opts else -1
        if gi < 0:
            return None
    j["options"], j["gold_index"], j["gold_text"] = opts, gi, opts[gi]
    return j


def atom_block(atoms, keep=None):
    return "\n".join(f"{a['id']}: {a['text']}" for a in atoms if keep is None or a["id"] in keep)


def present_specialties(facts, tq):
    mems = SM.build_specialist_memories(facts, tq)
    return [s for s in SM.SPECIALTIES if mems[s]]


def cross_prompt(atoms, s1, s2, m1, m2, cutoff):
    return (f"Patient record atoms (id: value; dates shown):\n{atom_block(atoms)}\n\n"
            f"{s1.upper()} guideline knowledge:\n{m1}\n\n{s2.upper()} guideline knowledge:\n{m2}\n\n"
            f"Author ONE hard multiple-choice question about THIS patient that REQUIRES integrating {s1} AND "
            f"{s2} and reasoning over the patient's evidence together with these guideline clauses (NOT "
            "answerable from general knowledge or one specialty alone). Distractors must be plausible. "
            'JSON schema: {"question":str,"options":[str,str,str,str],"gold_index":int,"gold_text":str,'
            '"supporting_atom_ids":[str],"required_specialties":[str,str],"supporting_guideline_ids":[str],'
            f'"guideline_version":str,"record_cutoff":"{cutoff}","specialty":"{s1}+{s2}","cross_specialty":true,'
            '"rationale":str}. gold_text must equal options[gold_index]; supporting_atom_ids must be real atom '
            f"ids; supporting_guideline_ids like '{GVER[s1]}:<clause>' or '{GVER[s2]}:<clause>'.")


def retr_prompt(atoms, s, m, cutoff):
    return (f"Patient record atoms (id: value; dates shown):\n{atom_block(atoms)}\n\n{s.upper()} guideline:\n{m}\n\n"
            f"Author ONE multiple-choice RETRIEVAL question about THIS patient testing whether one finds the "
            f"RIGHT fact in the record for {s} (e.g. the current/most-recent value, whether a medication is "
            "active, the trajectory direction). Answerable from the cited atoms only. "
            'JSON: {"question":str,"options":[str,str,str,str],"gold_index":int,"gold_text":str,'
            f'"supporting_atom_ids":[str],"required_specialties":["{s}"],"supporting_guideline_ids":[],'
            f'"guideline_version":"","record_cutoff":"{cutoff}","specialty":"{s}","cross_specialty":false,'
            '"rationale":str}.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--pool", type=int, default=160)
    ap.add_argument("--min-visits", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)  # concurrent patients -> vLLM batches -> ~Nx throughput
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text())
    be = make_backend(cfg)
    reg = GuidelineRegistry(sorted(set(FULL.values())))
    modtext = {s: reg.module_text(FULL[s]) for s in SM.SPECIALTIES}

    import mimic_loader as M
    import pandas as pd
    from mimic_longhorizon import subject_facts
    from pipeline.cohort_cache import get_cohort
    items = M.labitems()
    ids, lab, first_admit = get_cohort(args.pool, args.min_visits)
    cohort = []
    for sid in ids:
        f = subject_facts(sid, lab, items, first_admit)
        if f:
            cohort.append((sid, f))
        if len(cohort) >= args.n:
            break
    sids = [s for s, _ in cohort]
    presc = load_prescriptions(sids, first_admit); notes = load_notes(sids)
    outdir = REPO / "annotations" / "gen"; outdir.mkdir(parents=True, exist_ok=True)

    def build_one(sid, facts):
        outp = outdir / f"patient_{sid}.generated.json"
        if outp.exists():
            return sid, -1
        tq = max(f.arrival_time for f in facts) + 1.0
        cutoff = max((f.event_date for f in facts), default="?")
        t0 = pd.Timestamp(first_admit[sid])
        atoms, _ = assemble(sid, facts, tq, presc, notes, t0)
        specs = present_specialties(facts, tq)
        mcqs = []
        # 3 cross-specialty reasoning
        pairs = [(specs[i % len(specs)], specs[(i + 1) % len(specs)]) for i in range(3)] if len(specs) >= 2 else []
        for s1, s2 in pairs:
            if s1 == s2:
                s2 = next((x for x in specs if x != s1), s1)
            j = normalize(gen_json(be, cross_prompt(atoms, s1, s2, modtext[s1][:2200], modtext[s2][:2200], cutoff)))
            if j and j.get("cross_specialty") is not False:
                j["kind"] = "cross_reasoning"; j["cross_specialty"] = True; mcqs.append(j)
        # 2 retrieval
        for s in (specs[:2] if len(specs) >= 2 else specs * 2)[:2]:
            j = normalize(gen_json(be, retr_prompt(atoms, s, modtext[s][:2200], cutoff)))
            if j:
                j["kind"] = "retrieval"; j["cross_specialty"] = False; mcqs.append(j)
        outp.write_text(json.dumps({"patient_id": sid, "record_cutoff": cutoff,
                                    "atoms": atoms, "mcqs": mcqs}, indent=2))
        return sid, len(mcqs)

    done = 0
    # patient-level thread pool: each worker runs one patient's 5 gens; concurrent requests let vLLM batch.
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(build_one, sid, facts) for sid, facts in cohort]
        for fut in as_completed(futs):
            try:
                sid, n = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"  ERROR: {e}", flush=True); continue
            done += 1
            if n >= 0:
                print(f"  {sid}: {n} MCQs [{done}/{len(cohort)}]", flush=True)
    print(f"[build_mcq] done ({len(list(outdir.glob('*.generated.json')))} files) -> {outdir}/  (next: verify_mcq.py)")


if __name__ == "__main__":
    raise SystemExit(main())
