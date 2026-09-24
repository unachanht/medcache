"""Task registry for the multi-specialty / prefix-cardinality experiment.

A ClinicalNeed is (specialty_id, task_id, patient packet, question). The MODULE is keyed by specialty_id (one
compiled specialist memory serves many tasks); the QUESTION / labels / required clauses are keyed by task_id.
This decoupling is the point: MedCache's cache prefix cardinality == number of SPECIALTIES, while a
task+patient-conditioned RAG's retrieved chunk combinations (and thus its APC prefixes) grow with task/patient
diversity WITHIN a specialty.

`clause_query` is the guideline vocabulary a task needs — it drives task-specific retrieval so different tasks
in the SAME specialty retrieve DIFFERENT chunk sets. It contains guideline terms only (facts), never a gold
label, required-clause id, or a completed applicability conclusion.
`routing_triggers` are auto-detectable evidence keywords the shared router uses to decide a task may apply.
"""
from __future__ import annotations

from dataclasses import dataclass

STAGING_LABELS = ("no_aki", "stage_1", "stage_2", "stage_3", "baseline_or_window_insufficient")
YESNO = ("no", "yes", "insufficient")
ADA_LABELS = ("confirmed", "repeat_confirmation_required", "use_plasma_glucose_not_a1c",
              "not_diabetes", "insufficient_or_discordant")


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    specialty_id: str
    question: str
    labels: tuple
    required_variables: tuple
    routing_triggers: tuple
    clause_query: str


NEPHROLOGY = [
    TaskSpec("aki_detection", "nephrology",
             "Does the patient meet KDIGO creatinine criteria for acute kidney injury? "
             "First line: 'ANSWER: <yes|no|insufficient>'.",
             YESNO, ("serum_creatinine",), ("creatinine", "kidney"),
             "acute kidney injury definition serum creatinine increase 0.3 mg/dL within 48 hours or 1.5 times "
             "baseline within 7 days limb criteria"),
    TaskSpec("aki_staging", "nephrology",
             "Assign the KDIGO creatinine-based AKI stage. First line: 'ANSWER: <no_aki|stage_1|stage_2|"
             "stage_3|baseline_or_window_insufficient>'.",
             STAGING_LABELS, ("serum_creatinine",), ("creatinine", "kidney"),
             "KDIGO staging stage 1 stage 2 stage 3 creatinine 1.5 2.0 3.0 times baseline absolute 4.0 mg/dL "
             "highest applicable stage table"),
    TaskSpec("baseline_validity", "nephrology",
             "Is a valid KDIGO baseline creatinine establishable for this record? "
             "First line: 'ANSWER: <yes|no|insufficient>'.",
             YESNO, ("serum_creatinine",), ("creatinine", "kidney"),
             "baseline creatinine lowest value preceding 7 days premorbid steady state estimate insufficient "
             "window isolated single measurement"),
    TaskSpec("nephrotoxin_interpretation", "nephrology",
             "Given the medication/exposure context, could the creatinine change reflect a nephrotoxic exposure "
             "rather than intrinsic AKI? First line: 'ANSWER: <yes|no|insufficient>'.",
             YESNO, ("serum_creatinine", "medications"), ("nsaid", "contrast", "vancomycin", "ace", "arb"),
             "nephrotoxic drugs NSAID ACE inhibitor ARB aminoglycoside vancomycin amphotericin calcineurin "
             "iodinated contrast tubular secretion trimethoprim cimetidine interpretation pitfalls"),
    TaskSpec("rrt_escalation", "nephrology",
             "Do the complications indicate consideration of renal replacement therapy? "
             "First line: 'ANSWER: <yes|no|insufficient>'.",
             YESNO, ("serum_creatinine", "potassium", "bicarbonate"), ("dialysis", "hyperkalemia", "acidosis"),
             "renal replacement therapy dialysis indications refractory hyperkalemia severe metabolic acidosis "
             "diuretic resistant volume overload symptomatic uremia escalation complications"),
]

# Endocrinology tasks — registered for the cross-specialty extension (needs an ADA RAG corpus; deferred).
ENDOCRINOLOGY = [
    TaskSpec("diabetes_confirmation", "endocrinology",
             "Is diabetes diagnostically confirmed? First line: 'ANSWER: <one label>'.",
             ADA_LABELS, ("hba1c", "fasting_glucose", "ogtt_2h", "random_glucose"), ("a1c", "glucose"),
             "diabetes diagnosis HbA1c 6.5 fasting plasma glucose 126 2-hour 200 OGTT confirmation repeat "
             "testing two results threshold"),
    TaskSpec("a1c_reliability", "endocrinology",
             "Is HbA1c reliable for diagnosis here, or must plasma glucose be used? First line: 'ANSWER: <one label>'.",
             ADA_LABELS, ("hba1c", "a1c_confounders"), ("a1c", "transfusion", "anemia"),
             "HbA1c unreliable red cell turnover transfusion hemolytic anemia blood loss pregnancy "
             "hemoglobinopathy erythropoietin dialysis use plasma glucose instead"),
    TaskSpec("discordant_glycemic_tests", "endocrinology",
             "Resolve discordant glycemic tests to a diagnostic status. First line: 'ANSWER: <one label>'.",
             ADA_LABELS, ("hba1c", "fasting_glucose", "ogtt_2h"), ("a1c", "glucose"),
             "discordant tests one above threshold one below repeat the abnormal test confirmation diagnosis "
             "rests on confirmed abnormal test"),
]

ANTICOAGULATION = [
    TaskSpec("apixaban_af_dosing", "anticoagulation",
             "Decide the apixaban dose or applicability for this atrial-fibrillation patient. First line: "
             "'ANSWER: <label>'.",
             ("apixaban_5mg_bid", "apixaban_2p5mg_bid", "avoid_or_alternative", "insufficient_or_specialist"),
             ("indication", "age", "weight", "serum_creatinine", "interacting_drugs"),
             ("apixaban", "anticoagulant", "atrial fibrillation"),
             "apixaban atrial fibrillation dose 5 mg 2.5 mg twice daily reduction age 80 weight 60 kg serum "
             "creatinine 1.5 strong dual CYP3A4 P-gp inhibitor ketoconazole contraindication mechanical valve "
             "antiphospholipid hepatic"),
]

REGISTRY = {t.task_id: t for t in NEPHROLOGY + ENDOCRINOLOGY + ANTICOAGULATION}
SPECIALTIES = sorted({t.specialty_id for t in REGISTRY.values()})


def tasks_for(specialty_id):
    return [t for t in REGISTRY.values() if t.specialty_id == specialty_id]
