"""Paper construction ownership and validity rules from pipeline/specialist_memory.py.

These frozen construction rules are separate from the configurable Ours answer method.
"""
from collections import defaultdict

SPECIALTIES = ["nephrology", "cardiology", "endocrinology", "hematology", "pharmacy"]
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

TRAJECTORY_CONCEPTS = ("creatinine",)
TRAJECTORY_LEN = 6

def _hay(f):
    return f"{f.keyword or ''} {f.text}".lower()


def owners(fact):
    specs = set()
    hay = _hay(fact)
    for keys, sp in OWNERSHIP:
        if any(k in hay for k in keys):
            specs.update(sp)
    return specs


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
    K = 1       # Frozen construction policy: current value per non-trajectory concept.
    for k, fs in labs.items():
        out.extend(fs[-max(TRAJECTORY_LEN, K):] if is_trajectory_concept(k) else fs[-K:])
    return out


def build_specialist_memories(facts, tq):
    """LOCK 1+2: stream events (<= tq), assign each to owning specialties by concept (no gold), maintain
    validity per specialty. Returns {specialty: [valid facts owned by it]} — query-independent.
"""
    owned = {s: [] for s in SPECIALTIES}
    for f in facts:
        if f.arrival_time > tq:
            continue
        for s in owners(f):
            owned[s].append(f)
    return {s: _validity(owned[s], tq) for s in SPECIALTIES}


def central_curated(facts, tq):
    """Shared central curated memory = validity over ALL concepts (the Shared / Central-Curated memory)."""
    return _validity(facts, tq)
