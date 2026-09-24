"""Stage 1 — automatic evidence compilation from the RAW longitudinal EHR.

HARD RULE: this stage reads ONLY the patient's raw fact stream and a query time. It must never touch
`gold`, `active[qt]["src"]`, `det_label`, an oracle active-criterion set, or an oracle section index. It is
the runtime's only source of patient values. Gold is used by the scorer AFTER the pipeline completes.

Wraps `experiments/_evidence_extractor.extract_evidence` (deterministic structured-EHR extraction, no gold).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from _evidence_extractor import extract_evidence, REQUIRED  # noqa: E402


def compile_packet(raw_facts, criterion, query_time):
    """Return the provenance-bearing EvidencePacket for one criterion (evidence / missing / warnings)."""
    return extract_evidence(raw_facts, criterion, query_time)


def packet_text(packet):
    """The USER-suffix evidence text (no rule/threshold leaked)."""
    return packet.as_text()


def packet_values(packet):
    """Numeric values for the verifier / calculator: {concept: value} for current criteria, {concept: [values]}
    for trajectory criteria. Reads the packet only (never gold)."""
    spec = REQUIRED.get(packet.criterion, {})
    if spec.get("mode") == "trajectory":
        seq = [e.value for e in packet.evidence]
        return {packet.criterion: seq} if seq else {}
    return {e.concept: e.value for e in packet.evidence}


def has_evidence(packet):
    return bool(packet.evidence) and not packet.missing


def sufficient(packet):
    """Criterion-specific evidence SUFFICIENCY (not mere presence). A single creatinine cannot decide AKI;
    a threshold criterion needs all its required concepts. Returns False -> the expert abstains
    (insufficient_evidence) instead of guessing."""
    spec = REQUIRED.get(packet.criterion, {})
    if packet.missing or not packet.evidence:
        return False
    if spec.get("mode") == "trajectory":
        return len(packet.evidence) >= 2          # AKI-v1: >=2 ordered readings to compute a delta
    return True                                    # current criteria: all required concepts present (no missing)


def raw_context(raw_facts, query_time, budget_tokens, ntok):
    """Recency-truncated RAW patient context for the Mono-Raw baseline: most-recent facts (known by
    query_time) whose rendered lines fit budget_tokens. `ntok` is a token-counter callable."""
    known = [f for f in raw_facts if f.arrival_time <= query_time]
    kept, total = [], 0
    for f in reversed(known):
        line = f"- {f.text[:200]}\n"
        t = ntok(line)
        if total + t > budget_tokens:
            break
        kept.append(line); total += t
    return "Patient record (most-recent entries):\n" + "".join(reversed(kept))
