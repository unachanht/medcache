"""Raw-EHR evidence extractor (the honesty fix for the value-extraction path).

Extracts a criterion's required variables from the patient's RAW fact stream ONLY — it must NOT touch
`active[qt]["src"]` (the gold generator's chosen facts), `gold`, or `det_label`. Given the raw facts,
the criterion's required-variable spec, and a query time, it returns a provenance-annotated evidence
packet (or marks variables missing). Deterministic extraction over structured EHR is fine; the cheat is
using the gold-selected source, which this avoids.

Evaluated SEPARATELY from downstream accuracy: value exact-match vs a reference, temporal-window recall,
unit-normalization, and abstention/missingness — so "did the extractor recover the right evidence" is a
first-class number, not assumed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# criterion -> required variables (lab keywords as they appear in fact.keyword / fact.text), and how many
# readings the rule needs (aki needs a trajectory; the rest need the current value).
REQUIRED = {
    "anion_gap": {"vars": {"sodium": ["sodium"], "chloride": ["chloride"], "bicarbonate": ["bicarbonate"]},
                  "mode": "current"},
    "aki":       {"vars": {"creatinine": ["creatinine"]}, "mode": "trajectory", "window_k": 7},
    "hba1c":     {"vars": {"hba1c": ["a1c", "hemoglobin a1c"]}, "mode": "current"},
    "tsh":       {"vars": {"tsh": ["tsh", "thyroid stimulating"]}, "mode": "current"},
}


def _fval(f):
    """Parse the numeric value out of a fact's text (e.g. 'Creatinine: 1.1 mg/dL' -> 1.1)."""
    try:
        return float(re.findall(r"-?\d+(?:\.\d+)?", f.text.split(":", 1)[1])[0])
    except (IndexError, ValueError, AttributeError):
        return None


def _unit(f):
    m = re.search(r"[\d.]+\s*([a-zA-Z/%µ]+)", f.text.split(":", 1)[-1] if ":" in f.text else f.text)
    return m.group(1) if m else None


def _matches(f, keys):
    hay = f"{(f.keyword or '')} {f.text}".lower()
    return any(k in hay for k in keys)


@dataclass
class Evidence:
    concept: str
    value: float
    unit: str | None
    time: str
    source_id: object
    normalized_from: str | None


@dataclass
class EvidencePacket:
    criterion: str
    evidence: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def to_dict(self):
        return {"criterion": self.criterion,
                "evidence": [e.__dict__ for e in self.evidence],
                "missing": self.missing, "warnings": self.warnings}

    def as_text(self):
        """Render the packet as the USER-suffix evidence text (provenance kept; NO rule/threshold leaked)."""
        if not self.evidence and self.missing:
            return "Patient evidence: NONE of the required values were found in the record " \
                   f"(missing: {', '.join(self.missing)}).\n"
        lines = [f"- {e.concept}: {e.value:g}{(' ' + e.unit) if e.unit else ''} "
                 f"(measured {e.time}; source {e.source_id})" for e in self.evidence]
        tail = f"\n(missing: {', '.join(self.missing)})" if self.missing else ""
        return "Patient evidence extracted from the record:\n" + "\n".join(lines) + tail + "\n"


def extract_evidence(raw_facts, criterion, query_time=None) -> EvidencePacket:
    """Extract `criterion`'s required variables from RAW facts (no gold source). `query_time` (arrival_time)
    bounds to facts known by then; for 'current' take the most-recent per variable, for 'trajectory' the
    last window_k readings oldest->newest."""
    spec = REQUIRED[criterion]
    pkt = EvidencePacket(criterion=criterion)
    facts = [f for f in raw_facts if (query_time is None or f.arrival_time <= query_time)]
    for concept, keys in spec["vars"].items():
        hits = sorted([f for f in facts if _matches(f, keys) and _fval(f) is not None],
                      key=lambda f: f.arrival_time)
        if not hits:
            pkt.missing.append(concept); continue
        if spec["mode"] == "trajectory":
            for f in hits[-spec.get("window_k", 7):]:
                pkt.evidence.append(Evidence(concept, _fval(f), _unit(f), str(getattr(f, "event_date", "?")),
                                             getattr(f, "id", None), getattr(f, "keyword", None)))
        else:
            f = hits[-1]
            pkt.evidence.append(Evidence(concept, _fval(f), _unit(f), str(getattr(f, "event_date", "?")),
                                         getattr(f, "id", None), getattr(f, "keyword", None)))
    return pkt
