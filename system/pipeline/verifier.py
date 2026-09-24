"""Stage 6 — the FLAG-ONLY verifier.

It NEVER overrides the system prediction and NEVER reads gold / gold-source / det_label. It recomputes a
value-vs-threshold label from the automatic evidence PACKET only, and flags a disagreement. The scorer (in
`unified_e2e`) later compares flags to gold-correctness to report error-detection recall / flag precision;
the verifier itself is gold-free at runtime.

`recompute_label` is also reused by the Deterministic-Calculator DIAGNOSTIC — a Type-A best-baseline that
maps the extracted values straight to a label with no LLM. Both read the packet, not gold.
"""
from __future__ import annotations

# Thresholds are the PUBLISHED rule cuts, applied to values EXTRACTED from the packet (not to gold source).
ABNORMAL = {"anion_gap": {"high"}, "aki": {"yes"}, "hba1c": {"diabetes", "prediabetes"},
            "tsh": {"hypothyroidism", "hyperthyroidism"}}


def recompute_label(criterion, values):
    """Deterministic label from packet values; None when undecidable (missing inputs)."""
    try:
        if criterion == "anion_gap":
            ag = values["sodium"] - values["chloride"] - values["bicarbonate"]
            return "high" if ag > 12 else "normal"
        if criterion == "hba1c":
            x = values["hba1c"]; return "diabetes" if x >= 6.5 else ("prediabetes" if x >= 5.7 else "normal")
        if criterion == "tsh":
            x = values["tsh"]; return "hypothyroidism" if x > 4.0 else ("hyperthyroidism" if x < 0.4 else "normal")
        if criterion == "aki":                      # simplified KDIGO (Type-A form): peak vs baseline
            seq = values.get("aki") or []
            seq = [x for x in seq if x is not None]
            if len(seq) < 2:
                return None
            baseline, peak = min(seq), max(seq)
            return "yes" if (baseline > 0 and peak / baseline >= 1.5 and peak >= 1.5) else "no"
    except (KeyError, TypeError, ZeroDivisionError):
        return None
    return None


def verify(criterion, system_label, packet_values):
    """Flag-only. Returns (flag: bool, recomputed_label). flag=True means 'the value-recompute disagrees with
    the system's label' — surfaced for review, NOT applied. Undecidable recompute -> no flag (abstain)."""
    rl = recompute_label(criterion, packet_values)
    if rl is None or system_label is None:
        return False, rl
    return (rl != system_label), rl
