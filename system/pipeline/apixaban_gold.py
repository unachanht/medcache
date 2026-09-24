"""Deterministic apixaban (atrial-fibrillation) dosing/applicability engine + factor-varied patient generator.

Each patient needs a DIFFERENT subset of the module's factor clauses (dose-reduction rule / strong dual
interaction / contraindication), so a fixed lean retrieval cannot cover everyone and per-patient retrieval
genuinely varies — the workload designed to widen the accuracy gap AND stress RAG's cache. Decision gold is a
deterministic function of the raw factors (the same rules the module states), scorer-only.

Labels: apixaban_5mg_bid / apixaban_2p5mg_bid / avoid_or_alternative / insufficient_or_specialist.
"""
from __future__ import annotations

import random

LABELS = ["apixaban_5mg_bid", "apixaban_2p5mg_bid", "avoid_or_alternative", "insufficient_or_specialist"]
INHIBITORS = ["ketoconazole", "itraconazole", "ritonavir", "clarithromycin"]
INDUCERS = ["rifampin", "carbamazepine", "phenytoin", "St John's wort"]


def apixaban_decision(f):
    """AF stroke-prevention dosing from raw factors: age, weight, scr (mg/dL), inhibitor(bool), inducer(bool),
    active_bleeding, mechanical_valve, antiphospholipid, hepatic('none'/'moderate'/'severe')."""
    if (f.get("active_bleeding") or f.get("mechanical_valve") or f.get("antiphospholipid")
            or f.get("hepatic") == "severe" or f.get("inducer")):
        return "avoid_or_alternative"
    if f.get("age") is None or f.get("weight") is None or f.get("scr") is None:
        return "insufficient_or_specialist"
    reduce = sum([f["age"] >= 80, f["weight"] <= 60, f["scr"] >= 1.5]) >= 2       # >=2 of 3 criteria
    if f.get("inhibitor"):
        return "avoid_or_alternative" if reduce else "apixaban_2p5mg_bid"          # avoid if already 2.5; else halve
    return "apixaban_2p5mg_bid" if reduce else "apixaban_5mg_bid"


def _cues(f):
    p = ["indication atrial fibrillation (stroke prevention)"]
    if f.get("age") is not None:
        p.append(f"age {f['age']}")
    if f.get("weight") is not None:
        p.append(f"body weight {f['weight']} kg")
    if f.get("scr") is not None:
        p.append(f"serum creatinine {f['scr']:.1f} mg/dL")
    if f.get("inhibitor_name"):
        p.append(f"currently taking {f['inhibitor_name']}")
    if f.get("inducer_name"):
        p.append(f"currently taking {f['inducer_name']}")
    if f.get("mechanical_valve"):
        p.append("mechanical prosthetic heart valve")
    if f.get("antiphospholipid"):
        p.append("triple-positive antiphospholipid syndrome")
    if f.get("active_bleeding"):
        p.append("active gastrointestinal bleeding")
    if f.get("hepatic") == "severe":
        p.append("severe hepatic impairment (Child-Pugh C)")
    return "; ".join(p)


def evidence_text(f):
    return "Patient anticoagulation evidence extracted from the record:\n- " + "\n- ".join(_cues(f).split("; ")) + "\n"


def gen_patients(n, seed=0):
    r = random.Random(seed)
    fams = ["standard", "reduce_2crit", "inhibitor_only", "inhibitor_plus_reduce", "contraindication",
            "single_criterion"]
    out = []
    for i in range(n):
        fam = fams[i % len(fams)]
        f = {"age": r.randint(55, 78), "weight": r.randint(65, 95), "scr": round(r.uniform(0.7, 1.3), 1)}
        if fam == "reduce_2crit":                                                  # >=2 criteria -> 2.5
            f = {"age": r.choice([81, 84, 88]), "weight": r.choice([52, 56, 59]), "scr": round(r.uniform(0.8, 1.3), 1)}
        elif fam == "inhibitor_only":                                              # 1 or 0 crit + inhibitor -> 2.5
            nm = r.choice(INHIBITORS); f.update({"inhibitor": True, "inhibitor_name": nm})
        elif fam == "inhibitor_plus_reduce":                                       # >=2 crit + inhibitor -> avoid
            nm = r.choice(INHIBITORS)
            f = {"age": r.choice([82, 85]), "weight": r.choice([54, 58]), "scr": round(r.uniform(1.5, 2.2), 1),
                 "inhibitor": True, "inhibitor_name": nm}
        elif fam == "contraindication":
            kind = r.choice(["mechanical_valve", "antiphospholipid", "active_bleeding", "hepatic_severe", "inducer"])
            if kind == "hepatic_severe":
                f["hepatic"] = "severe"
            elif kind == "inducer":
                f.update({"inducer": True, "inducer_name": r.choice(INDUCERS)})
            else:
                f[kind] = True
        elif fam == "single_criterion":                                           # exactly 1 crit -> still 5mg
            which = r.choice(["age", "weight", "scr"])
            if which == "age":
                f["age"] = r.choice([81, 85])
            elif which == "weight":
                f["weight"] = r.choice([55, 58])
            else:
                f["scr"] = round(r.uniform(1.6, 2.0), 1)
        out.append({"pid": f"apix{seed}_{i}", "task_family": fam, "features": f,
                    "cues": _cues(f), "evidence_text": evidence_text(f), "gold": apixaban_decision(f)})
    return out
