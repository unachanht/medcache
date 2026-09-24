"""Ingest-time, gold-blind, concept-owned SPECIALIST MEMORY + generic router + shared relevance ranker.

The three locks from the plan:
  LOCK 1 (ingest-time construction): specialist memories are built by streaming the event history and assigning
    each event to owning specialties AS IT ARRIVES, maintaining validity (supersession) incrementally. The
    memory is QUERY-INDEPENDENT — it is NOT sliced from a central packet after the question arrives (that would
    be mere query-time context filtering). Only relevance ranking is query-time, applied ON TOP of the memory.
  LOCK 2 (ownership never reads task/gold): events are routed to specialist memories by a GENERIC clinical
    concept->specialty map (overlap-aware: a concept may be owned by several specialties). The gold active set
    is used ONLY by the scorer.
  LOCK 3 (same relevance algorithm for Shared and Distributed): `relevance_rank` is the one ranker both use;
    the NATURAL setting lets Distributed read fewer tokens because its pool is smaller, the EQUAL-COMPUTE
    setting caps both to the same token budget to test interference reduction independent of token count.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from _evidence_extractor import _fval  # noqa: E402

SPECIALTIES = ["nephrology", "cardiology", "endocrinology", "hematology", "pharmacy"]
SPECIALTY_MODULE = {"nephrology": "nephro_aki_xl", "cardiology": "cardiology_hf_xl",
                    "endocrinology": "endocrinology_xl", "hematology": "anticoagulation_xl",
                    "pharmacy": "anticoagulation_xl"}
# FULL-SPECIALTY tier: task-focused core + adjacent within-specialty content (realistic specialist memory,
# longer fixed prefix, more within-specialty distractors, larger centralized union).
SPECIALTY_MODULE_FULL = {"nephrology": "nephrology_full", "cardiology": "cardiology_full",
                         "endocrinology": "endocrinology_full", "hematology": "anticoagulation_full",
                         "pharmacy": "anticoagulation_full"}


def module_map(tier="focused"):
    return SPECIALTY_MODULE_FULL if tier == "full" else SPECIALTY_MODULE

# GENERIC concept -> owning specialties (NO task/gold). Overlap-aware (a concept can have several owners).
OWNERSHIP = [
    (["creatinine", "urea nitrogen", "egfr", "gfr"], ["nephrology"]),
    (["potassium"], ["nephrology", "cardiology"]),
    (["bicarbonate", "anion gap", "phosphate", "chloride", "sodium", "magnesium", "calcium"], ["nephrology"]),
    (["bnp", "nt-probnp", "troponin", "ejection fraction", "lvef", "heart failure", "hfref"], ["cardiology"]),
    (["furosemide", "lisinopril", "enalapril", "metoprolol", "carvedilol", "spironolactone", "digoxin",
      "sacubitril", "valsartan"], ["cardiology"]),
    (["atrial fibrillation"], ["cardiology", "hematology"]),
    (["hemoglobin a1c", "a1c", "glucose", "tsh", "thyroid"], ["endocrinology"]),
    (["apixaban", "warfarin", "rivaroxaban", "dabigatran", "anticoagul", "inr", "ptt"], ["hematology"]),
    (["platelet", "hemoglobin", "hematocrit", "transfusion", "erythropoietin", "anemia", "mch", "mcv",
      "mchc", "rdw", "red blood cell", "white blood cell", "reticulocyte"], ["hematology"]),
    (["naproxen", "ibuprofen", "nsaid", "ketoconazole", "itraconazole", "ritonavir", "clarithromycin",
      "rifampin", "carbamazepine", "phenytoin"], ["pharmacy"]),
]
# generic router triggers (defining/actionable concepts). Recall-biased: creatinine is ubiquitous so nephrology
# is ~always active; other specialties activate only when their defining concept appears.
TRIGGERS = {
    "nephrology": ["creatinine"],
    "cardiology": ["bnp", "nt-probnp", "ejection fraction", "heart failure", "hfref", "furosemide",
                   "lisinopril", "metoprolol", "carvedilol", "atrial fibrillation"],
    "endocrinology": ["hemoglobin a1c", "a1c", "tsh"],
    "hematology": ["apixaban", "warfarin", "rivaroxaban", "anticoagul", "transfusion", "atrial fibrillation",
                   "erythropoietin"],
    "pharmacy": ["naproxen", "ibuprofen", "nsaid", "ketoconazole", "itraconazole", "ritonavir",
                 "clarithromycin", "rifampin"],
}

if os.environ.get("MEDCACHE_EXPAND_K", "1") == "1":
    # K-expansion stress test (K 5->10): +5 distractor specialties that OWN the previously-orphaned labs, plus
    # give hematology its CBC-diff/iron. They activate on their own concept triggers, so the router faces a
    # realistic multi-specialty universe (not just the 2 in-domain targets). Keyword strings match the atom
    # spellings in the data (e.g. "aminotransferase" catches "Asparate/Alanine Aminotransferase (AST/ALT)").
    SPECIALTIES = SPECIALTIES + ["hepatology", "critical_care", "pulmonology", "neurology", "infectious_disease"]
    OWNERSHIP = OWNERSHIP + [
        (["aminotransferase", "alkaline phosphatase", "bilirubin", "albumin"], ["hepatology"]),
        (["lactate"], ["critical_care"]),                                  # Lactate + Lactate Dehydrogenase
        (["arterial blood gas", "pao2", "pco2", "oxygen saturation", "fio2"], ["pulmonology"]),
        (["seizure", "levetiracetam", "phenytoin", "glasgow", "stroke"], ["neurology"]),
        (["vancomycin", "meropenem", "cefepime", "piperacillin", "blood culture", "procalcitonin"], ["infectious_disease"]),
        (["basophil", "eosinophil", "lymphocyte", "monocyte", "neutrophil", "ferritin", "iron binding",
          "reticulocyte", "epithelial"], ["hematology"]),
    ]
    TRIGGERS = {**TRIGGERS,
                "hepatology": ["aminotransferase", "bilirubin", "alkaline phosphatase"],
                "critical_care": ["lactate"],
                "pulmonology": ["arterial blood gas", "pao2", "pco2"],
                "neurology": ["seizure", "levetiracetam", "phenytoin", "glasgow"],
                "infectious_disease": ["vancomycin", "meropenem", "blood culture", "procalcitonin"]}


def _hay(f):
    return f"{f.keyword or ''} {f.text}".lower()


def owners(fact):
    specs = set()
    hay = _hay(fact)
    for keys, sp in OWNERSHIP:
        if any(k in hay for k in keys):
            specs.update(sp)
    return specs


# Concepts whose clinical criteria depend on the TREND rather than the latest reading alone; each keeps a
# bounded chronological sequence, while every other lab concept keeps its current value. Creatinine is the
# only such concept in the evaluated configuration (AKI is defined by a rise, not by a fixed threshold).
# Adding a concept here changes the compiled patient state, so the end-to-end tables must be re-run.
TRAJECTORY_CONCEPTS = ("creatinine",)
TRAJECTORY_LEN = 6


def is_trajectory_concept(keyword):
    return any(t in (keyword or "").lower() for t in TRAJECTORY_CONCEPTS)


def _validity(facts, tq):
    """Incremental validity: current value per lab concept, with a bounded sequence kept for the
    trend-sensitive concepts in TRAJECTORY_CONCEPTS; active meds/current notes (drop discontinued/outdated
    via valid_end). This is the continuous-update rule applied during ingest."""
    out, labs = [], defaultdict(list)
    for f in sorted(facts, key=lambda f: f.arrival_time):
        if f.arrival_time > tq:
            continue
        if f.category in ("medication", "note"):
            if f.valid_end is None or f.valid_end > tq:
                out.append(f)
        elif f.category == "lab":
            labs[f.keyword].append(f)
        else:
            out.append(f)
    K = int(os.environ.get("MEDCACHE_VALIDITY_K", "1"))       # B1 sensitivity knob: labs kept per concept (default 1 = current)
    for k, fs in labs.items():
        out.extend(fs[-max(TRAJECTORY_LEN, K):] if is_trajectory_concept(k) else fs[-K:])
    return out


def build_specialist_memories(facts, tq):
    """LOCK 1+2: stream events (<= tq), assign each to owning specialties by concept (no gold), maintain
    validity per specialty. Returns {specialty: [valid facts owned by it]} — query-independent.
    MEDCACHE_RAW_PARTITIONS=1 ablation: skip the validity semantics -> keep ALL historical owned values."""
    owned = {s: [] for s in SPECIALTIES}
    for f in facts:
        if f.arrival_time > tq:
            continue
        for s in owners(f):
            owned[s].append(f)
    if os.environ.get("MEDCACHE_RAW_PARTITIONS") == "1":
        return {s: sorted(owned[s], key=lambda f: f.arrival_time) for s in SPECIALTIES}
    return {s: _validity(owned[s], tq) for s in SPECIALTIES}


def central_curated(facts, tq):
    """Shared central curated memory = validity over ALL concepts (the Shared / Central-Curated memory)."""
    return _validity(facts, tq)


def route(facts, tq):
    """Generic (gold-blind) active set: a specialty is activated if a defining trigger concept is present by tq."""
    active = set()
    present = [f for f in facts if f.arrival_time <= tq]
    for s, keys in TRIGGERS.items():
        if any(any(k in _hay(f) for k in keys) for f in present):
            active.add(s)
    return active


def render(facts):
    return "\n".join(f.text for f in sorted(facts, key=lambda f: f.arrival_time))


def relevance_rank(facts, query, budget_tok, ntok):
    """LOCK 3: the ONE relevance algorithm both Shared and Distributed use. BM25 over the fact pool vs the
    query, greedily filled to budget_tok. Natural setting passes a large budget (Distributed's smaller pool
    self-limits tokens); equal-compute passes the same budget to both."""
    from pipeline.rag import BM25Retriever
    if not facts:
        return "", 0
    chunks = [(f.text, i) for i, f in enumerate(facts)]
    _c, ids, _t, _ = BM25Retriever(chunks).retrieve(query, budget_tok, ntok)
    picked = [facts[i] for i in ids]
    txt = render(picked)
    return txt, ntok(txt)
