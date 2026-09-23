"""REASONING | deterministic primitives (paper 4.3.7 generalized): COMPUTE what is rule-decidable.

Thin, audited delegates to the validated ours3 implementations (goldens pin them); the memory package's
series index supplies the values. Each returns None when undecidable -> the chain falls through."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "experiments"))


def extremum_or_trend(q, facts):
    """axis-6-shaped questions: computed answer string, ('MC', letter), or None."""
    import mm20_ours3 as O3
    det = O3.axis6_deterministic(q, facts)
    if q.get("options") and not any(o.get("is_correct") for o in q["options"]):
        return None                                    # 2 legacy MCs carry no gold letter
    return det


def referral_packet(q, facts, visit_owner):
    import mm20_ours3 as O3
    return O3.axis7_packet(q, facts, visit_owner)


def due_scaffold(q, facts, visit_owner):
    import mm20_ours3 as O3
    return O3.axis8_scaffold(q, facts, visit_owner)
