"""KDIGO AKI Type-B-lite — temporal evidence packet, sufficiency, gold, and the two non-LLM baselines.

Contract (creatinine-only v1):
- Runtime evidence is a TEMPORAL packet built from raw creatinine events by real timestamp (hours) — NOT a
  "last-7-readings" slice. It keeps every creatinine in the trailing window (>= 7 days) so the 48h-pair and
  7d-baseline judgments are possible, and it does NOT leak the 0.3/48h or 1.5x/7d thresholds (those live in the
  guideline module the expert reads, not in the evidence).
- Gold is computed ONLY by the scorer, AFTER the pipeline, directly from raw facts via the full-KDIGO engine.
- Labels are creatinine-only: aki_present_creatinine / aki_not_demonstrated / baseline_or_window_insufficient.
  No urine_output / both (no reliable UO extractor -> those labels are not offered).
- naive_peak_min is a shortcut baseline (whole-record peak/min) that gets the 48h limb + insufficiency wrong;
  comparing to it tests whether the model actually READ the guideline. The full-KDIGO engine on the extracted
  evidence is a RULE-ENGINE CEILING, not a MedCache reasoning result.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from _evidence_extractor import _fval, _matches            # noqa: E402  (value/keyword parsing, no gold)
from _kdigo_typeb import kdigo_gold, naive_peak_min         # noqa: E402  (the shared temporal engine)

CRITERION = "aki_kdigo"
KDIGO_V1_LABELS = ["aki_present_creatinine", "aki_not_demonstrated", "baseline_or_window_insufficient"]
WINDOW_HOURS = 336        # trailing window kept in the packet (14d >= the 7d baseline window + 48h pairs)


def cr_series(facts, query_time, window_hours=WINDOW_HOURS):
    """[(creatinine_mg_dL, time_hours), ...] within the trailing window before query_time, oldest->newest."""
    lo = query_time - window_hours
    s = [(_fval(f), f.arrival_time) for f in facts
         if _matches(f, ["creatinine"]) and _fval(f) is not None and lo <= f.arrival_time <= query_time]
    return sorted(s, key=lambda x: x[1])


def packet_text(series, query_time):
    """Render the temporal packet — timestamps relative to assessment, NO thresholds leaked."""
    if not series:
        return "Patient evidence: no serum creatinine measurements found in the record.\n"
    lines = [f"- serum creatinine {v:g} mg/dL, measured {query_time - t:.0f} h before assessment"
             for v, t in series]
    return ("Patient serum-creatinine time series (chronological; times are hours before the assessment point):\n"
            + "\n".join(lines) + "\n")


def sufficient(series):
    return len(series) >= 2                                   # need >=2 readings to judge any limb


def gold(facts, query_time, window_hours=WINDOW_HOURS):
    """Scorer-side gold: full-KDIGO creatinine limbs on the raw trailing-window series (urine N/A)."""
    return kdigo_gold(cr_series(facts, query_time, window_hours), has_urine_output=False)


def naive_label(series):
    """Shortcut baseline: whole-window peak/min (ignores the 48h limb, the 7d window, and insufficiency)."""
    return naive_peak_min(series)


def rule_engine_ceiling(series):
    """Deterministic full-KDIGO on the EXTRACTED evidence -> a rule-engine CEILING (not MedCache reasoning)."""
    return kdigo_gold(series, has_urine_output=False)


# --- creatinine-based STAGING (Type-B) -------------------------------------------------------------------
# Highest stage the serum-creatinine limbs support. Urine-output / RRT / pediatric staging are OUT OF SCOPE
# for this creatinine module -> the pipeline abstains when they would be required (see the module text).
KDIGO_STAGING_LABELS = ["no_aki", "stage_1", "stage_2", "stage_3", "baseline_or_window_insufficient"]


def _cr_stage(series):
    """Return the highest creatinine stage as an int 0-3, or None if insufficient (window/baseline)."""
    s = [(float(v), float(t)) for v, t in series if v is not None]
    if len(s) < 2:
        return None
    s.sort(key=lambda x: x[1])
    peak = max(v for v, _ in s)
    max_ratio = 0.0; rise_48h = False; assessable = False
    for i, (v, t) in enumerate(s):
        prior48 = [pv for pv, pt in s[:i] if 0 < t - pt <= 48]
        prior7d = [pv for pv, pt in s if 0 <= t - pt <= 168]
        if prior48:
            assessable = True
            if v - min(prior48) >= 0.3:
                rise_48h = True
        if len(prior7d) >= 2:
            assessable = True
            b = min(prior7d)
            if b > 0:
                max_ratio = max(max_ratio, v / b)
    if not assessable:
        return None
    if not (rise_48h or max_ratio >= 1.5):          # no creatinine limb met -> no AKI
        return 0
    if max_ratio >= 3.0 or peak >= 4.0:             # >=3x baseline OR abs >=4.0 mg/dL (with an acute rise)
        return 3
    if max_ratio >= 2.0:
        return 2
    return 1                                         # 1.5-1.9x baseline OR >=0.3 mg/dL / 48h


def _stage_label(st):
    return "baseline_or_window_insufficient" if st is None else ("no_aki" if st == 0 else f"stage_{st}")


def staging_gold(facts, query_time, window_hours=WINDOW_HOURS):
    """Scorer-side creatinine staging gold from raw facts (highest creatinine stage; UO/RRT out of scope)."""
    return _stage_label(_cr_stage(cr_series(facts, query_time, window_hours)))


def naive_staging(series):
    """Shortcut baseline: whole-window peak/min ratio -> stage (ignores 48h limb, window, insufficiency)."""
    vals = [float(v) for v, _ in series if v is not None]
    if len(vals) < 2 or min(vals) <= 0:
        return "baseline_or_window_insufficient"
    r, peak = max(vals) / min(vals), max(vals)
    if r < 1.5:
        return "no_aki"
    return "stage_3" if (r >= 3.0 or peak >= 4.0) else ("stage_2" if r >= 2.0 else "stage_1")


def staging_ceiling(series):
    """Deterministic creatinine-staging on the EXTRACTED evidence -> rule-engine CEILING (not MedCache)."""
    return _stage_label(_cr_stage(series))


def branch(facts, query_time, window_hours=WINDOW_HOURS):
    """Categorize a patient by which KDIGO limb fires — for the branch-balanced challenge cohort.
    Returns one of: 48h_only / 7d_only / both / sufficient_negative / insufficient."""
    s = cr_series(facts, query_time, window_hours)
    if len(s) < 2:
        return "insufficient"
    limb_48h = limb_7d = assessable = False
    for i, (v, t) in enumerate(s):
        prior48 = [pv for pv, pt in s[:i] if 0 < t - pt <= 48]
        prior7d = [pv for pv, pt in s if 0 <= t - pt <= 168]
        if prior48:
            assessable = True
            if v - min(prior48) >= 0.3:
                limb_48h = True
        if len(prior7d) >= 2:
            assessable = True
            if min(prior7d) > 0 and v >= 1.5 * min(prior7d):
                limb_7d = True
    if not assessable:
        return "insufficient"
    if limb_48h and limb_7d:
        return "both"
    if limb_48h:
        return "48h_only"
    if limb_7d:
        return "7d_only"
    return "sufficient_negative"
