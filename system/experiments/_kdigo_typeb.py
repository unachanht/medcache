"""Full-KDIGO AKI Type-B: registry module (real, versioned KDIGO-2012 §2.1 prefix) + the temporal GOLD engine.

The gold applies the FULL KDIGO creatinine limbs over real timestamps (hours) — ≥0.3 mg/dL within 48h OR
≥1.5× baseline within 7d — with baseline = lowest creatinine in the prior 7d window, and abstains when the
window is insufficient. This is deterministically adjudicable ("Type-B-lite"), but it is NOT the simplistic
`peak/min ≥ 1.5` the old benchmark used — that ignores the 48h limb, the 7-day baseline window, and
insufficiency, so a model that only applies peak/min gets the edge cases wrong. The task tests whether the
model reads the (rule-NOT-leaked-in-the-question) guideline prefix and the evidence timestamps.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

XL = Path(__file__).resolve().parents[1] / "data" / "expert_criteria_xl"

KDIGO_LABELS = ["aki_present_creatinine", "aki_present_urine_output", "aki_present_both",
                "aki_not_demonstrated", "baseline_or_window_insufficient"]


@dataclass
class ExpertModule:
    criterion_id: str
    guideline_version: str
    guideline_text: str                       # fixed, real, versioned prefix (same for all patients)
    required_variables: list
    output_labels: list
    provenance: dict = field(default_factory=dict)


def kdigo_module() -> ExpertModule:
    """Frozen KDIGO-2012 §2.1 creatinine module, pulled from the real guideline corpus (not a distractor)."""
    man = json.loads((XL / "manifest.json").read_text())
    d = json.loads((XL / man["aki"]["json"]).read_text())
    sec = d["sections"][d["rule_section_idx"]]
    text = (f"Reference guideline (KDIGO-2012, AKI Definition & Staging §2.1):\n"
            f"## {sec['heading']}\n{sec['body']}\n")
    return ExpertModule(
        criterion_id="aki_kdigo", guideline_version="KDIGO-2012-§2.1",
        guideline_text=text, required_variables=["serum_creatinine", "urine_output"],
        output_labels=KDIGO_LABELS,
        provenance={"source": "KDIGO 2012 Clinical Practice Guideline for AKI",
                    "section": "2.1 Definition and Staging", "corpus": str(XL / man["aki"]["file"])})


def kdigo_gold(cr_series, has_urine_output=False):
    """cr_series = [(value_mg_dL, time_hours), ...]. Returns the KDIGO label (creatinine limbs; urine=N/A here).
    48h limb: a rise of >=0.3 within any trailing 48h. 7d limb: value >= 1.5x the lowest creatinine in the
    prior 7d (168h). Abstain if <2 creatinine readings or no reading has a >=7d-eligible baseline before it."""
    s = sorted([(float(v), float(t)) for v, t in cr_series if v is not None], key=lambda x: x[1])
    if len(s) < 2:
        return "baseline_or_window_insufficient"
    limb_48h = limb_7d = False
    assessable = False
    for i, (v, t) in enumerate(s):
        prior48 = [pv for pv, pt in s[:i] if 0 < t - pt <= 48]
        prior7d = [pv for pv, pt in s if 0 <= t - pt <= 168]          # includes v itself as its own baseline floor
        if prior48:
            assessable = True
            if v - min(prior48) >= 0.3:
                limb_48h = True
        if len(prior7d) >= 2:                                         # need a baseline reading in the window
            assessable = True
            baseline = min(prior7d)
            if baseline > 0 and v >= 1.5 * baseline:
                limb_7d = True
    cr_pos = limb_48h or limb_7d
    if not assessable:
        return "baseline_or_window_insufficient"
    if cr_pos and has_urine_output:
        return "aki_present_both"
    if cr_pos:
        return "aki_present_creatinine"
    return "aki_not_demonstrated"


def naive_peak_min(cr_series):
    """The OLD simplistic rule (what the model does if it ignores the guideline): peak/min >= 1.5 -> present."""
    vals = [float(v) for v, _ in cr_series if v is not None]
    if len(vals) < 2 or min(vals) <= 0:
        return "baseline_or_window_insufficient"
    return "aki_present_creatinine" if (max(vals) / min(vals) >= 1.5 and max(vals) >= 1.5) else "aki_not_demonstrated"
