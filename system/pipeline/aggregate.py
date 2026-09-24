"""Stage 5 — schema merge of independent per-expert decisions into one system output.

Pure/deterministic: no LLM, no gold. Every expert (ALL of them, run per patient) contributes one decision;
criteria are independent, so the merge is a keyed union plus applicability bookkeeping. Genuine
cross-specialty coordination is out of scope for the main line (reported separately as a boundary).
"""
from __future__ import annotations

# an expert's decision.applicability is one of:
APPLICABLE = "applicable"
NOT_APPLICABLE = "not_applicable"
INSUFFICIENT = "insufficient_evidence"


def merge(decisions):
    """decisions: list of dicts {criterion, label, applicability}. Returns the merged system output plus
    applicability counts. `label` is the criterion label for APPLICABLE decisions, else None."""
    out = {}
    counts = {APPLICABLE: 0, NOT_APPLICABLE: 0, INSUFFICIENT: 0}
    for d in decisions:
        out[d["criterion"]] = {"label": d.get("label"), "applicability": d["applicability"]}
        counts[d["applicability"]] = counts.get(d["applicability"], 0) + 1
    return {"decisions": out, "applicability_counts": counts}
