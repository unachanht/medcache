"""Deterministic ADA diabetes-diagnosis applicability engine + a labeled patient-feature generator.

The DECISION gold is a deterministic function of the extracted evidence (thresholds + confirmation +
A1c-reliability + pregnancy applicability) — the same rules the module states in prose. This is the scorer's
gold ONLY; the runtime never sees it. It lets the serving experiment report downstream DECISION accuracy (not
just clause recall) with no human adjudication. As on KDIGO, a deterministic gold means a rule engine ceilings
the task and the LLM can only match/err — so the LLM comparison here is a SERVING comparison (does compiled-
memory delivery preserve accuracy vs retrieval), plus an honest calculator-ceiling reference.

Labels: confirmed / repeat_confirmation_required / use_plasma_glucose_not_a1c / not_diabetes /
insufficient_or_discordant  (== ADA_APPLICABILITY_LABELS).
"""
from __future__ import annotations

import random

LABELS = ["confirmed", "repeat_confirmation_required", "use_plasma_glucose_not_a1c", "not_diabetes",
          "insufficient_or_discordant"]
CONFOUNDERS = ["recent red blood cell transfusion", "hemolytic anemia", "erythropoietin therapy",
               "end-stage renal disease on hemodialysis", "sickle cell trait (hemoglobin variant)"]


def ada_decision(f):
    """Deterministic ADA applicability label from features:
    a1c(%), fpg, ogtt_2h, random (mg/dL), symptoms(bool), confounder(bool), pregnant(bool). None = absent."""
    a1c, fpg, ogtt, rnd = f.get("a1c"), f.get("fpg"), f.get("ogtt"), f.get("random")
    sym, conf, preg = f.get("symptoms", False), f.get("confounder", False), f.get("pregnant", False)

    if preg:                                                    # A1c not valid for GDM -> need OGTT/fasting
        if (ogtt is not None and ogtt >= 153) or (fpg is not None and fpg >= 92):
            return "confirmed"
        return "insufficient_or_discordant"

    if rnd is not None and rnd >= 200 and sym:                  # unequivocal hyperglycemia
        return "confirmed"

    plasma_present = fpg is not None or ogtt is not None
    plasma_abn = sum([fpg is not None and fpg >= 126, ogtt is not None and ogtt >= 200])
    a1c_usable = (a1c is not None) and not conf
    a1c_abn = bool(a1c_usable and a1c >= 6.5)

    if conf and a1c is not None:                                # A1c present but unreliable
        if plasma_abn >= 2 or (plasma_abn >= 1 and False):
            return "confirmed"
        if plasma_abn >= 2:
            return "confirmed"
        return "use_plasma_glucose_not_a1c"                     # defer to plasma glucose criteria

    n_abn = plasma_abn + (1 if a1c_abn else 0)
    if n_abn >= 2:
        return "confirmed"
    if n_abn == 1:
        return "repeat_confirmation_required"
    if a1c is not None or plasma_present:
        return "not_diabetes"
    return "insufficient_or_discordant"


def _cues(f):
    """RAW auto-extractable findings only (no gold, no conclusion) — the retrieval routing summary."""
    parts = []
    if f.get("a1c") is not None:
        parts.append(f"HbA1c {f['a1c']:.1f}%")
    if f.get("fpg") is not None:
        parts.append(f"fasting plasma glucose {f['fpg']:.0f} mg/dL")
    if f.get("ogtt") is not None:
        parts.append(f"2-hour OGTT glucose {f['ogtt']:.0f} mg/dL")
    if f.get("random") is not None:
        parts.append(f"random glucose {f['random']:.0f} mg/dL" + (" with polyuria and polydipsia" if f.get("symptoms") else ""))
    if f.get("pregnant"):
        parts.append("currently pregnant (second trimester)")
    if f.get("confounder_desc"):
        parts.append(f["confounder_desc"])
    return "; ".join(parts)


def evidence_text(f):
    """The patient packet suffix the model reads (extracted evidence; NO thresholds/labels leaked)."""
    return "Patient endocrine evidence extracted from the record:\n- " + "\n- ".join(_cues(f).split("; ")) + "\n"


def gen_patients(n, seed=0):
    """N labeled patients spread across 4 task families (clear / a1c_reliability / discordance / pregnancy) plus
    not_diabetes. Returns dicts with task_family, features, cues, evidence_text, gold."""
    r = random.Random(seed)
    fams = ["clear", "a1c_reliability", "discordance", "pregnancy", "not_diabetes"]
    out = []
    for i in range(n):
        fam = fams[i % len(fams)]
        f = {}
        if fam == "clear":
            f = {"a1c": round(r.uniform(6.6, 9.5), 1), "fpg": round(r.uniform(130, 240))}
        elif fam == "a1c_reliability":
            cd = r.choice(CONFOUNDERS)
            f = {"a1c": round(r.uniform(6.5, 7.4), 1), "fpg": round(r.uniform(95, 122)),
                 "confounder": True, "confounder_desc": cd}
        elif fam == "discordance":
            f = {"a1c": round(r.uniform(6.5, 7.0), 1), "fpg": round(r.uniform(95, 123))}  # 1 abnormal (A1c), fpg below
        elif fam == "pregnancy":
            f = {"a1c": round(r.uniform(5.9, 6.4), 1), "pregnant": True,
                 "ogtt": round(r.uniform(120, 210)), "fpg": round(r.uniform(78, 100))}
        else:  # not_diabetes
            f = {"a1c": round(r.uniform(5.0, 5.6), 1), "fpg": round(r.uniform(80, 99))}
        f["symptoms"] = f.get("symptoms", False)
        out.append({"pid": f"endo{seed}_{i}", "task_family": fam, "features": f,
                    "cues": _cues(f), "evidence_text": evidence_text(f), "gold": ada_decision(f)})
    return out
