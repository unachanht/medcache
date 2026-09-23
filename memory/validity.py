"""MEMORY | C1 validity curation (paper 4.2.2) — supersession with the trajectory carve-out generalized.

Frozen paper semantics: keep the last K per concept (K=1 = current value), EXCEPT concepts whose clinical
meaning is a series — the paper hardcodes creatinine; the data-derived rule (trajectory_rule=True) keeps the
full series for ANY numeric concept recurring >= min_recur times. `aggregates` additionally keeps and TAGS
each numeric concept's min/max/latest facts so extremum questions survive K=1 (ours2 repair 2; tags are
rendered so the reader can cite them, and the det tier recomputes from the series regardless).

Both sides of the trade are measured (FINDINGS Tables 3/8): K=1 is the only arm with NEGATIVE stale-carry,
and the arm that halves history delivery — validity is a query-mix-dependent controller, not a free win.
"""
from __future__ import annotations

import collections
import re

from .series import fval_legacy as fval

_ANY_DIGIT = re.compile(r"\d")


def trajectory_concepts(facts, min_recur=3):
    """A concept is a trajectory concept when it recurs >= min_recur times with numeric content.
    "Numeric content" is ANY digit in the fact text — deliberately loose, matching the validated ours3
    runs (a stricter measured-value test (fval) shrinks the set by ~70 concepts/patient and would change
    behavior; adopt only via a new preset + re-benchmark, not silently)."""
    c = collections.Counter(f.keyword for f in facts if _ANY_DIGIT.search(f.text))
    return {k for k, n in c.items() if n >= min_recur}


def curate(facts, tq, cfg, traj=None):
    """Return (kept_facts, tags{fact_id: tag}) for one partition at time tq."""
    by = collections.defaultdict(list)
    for f in sorted(facts, key=lambda f: f.arrival_time):
        if f.arrival_time <= tq:
            by[f.keyword].append(f)
    traj = traj or set()
    keep, tags = [], {}
    K = cfg.validity_k
    for k, seq in by.items():
        is_traj = (k in traj) if cfg.trajectory_rule else ("creatinine" in k.lower())
        if is_traj:
            keep.extend(seq if cfg.trajectory_rule else seq[-max(6, K):])   # paper: creatinine keeps 6
            if cfg.aggregates:
                vals = [(fval(f), f) for f in seq]
                vals = [(v, f) for v, f in vals if v is not None]
                if vals:
                    tags[max(vals, key=lambda x: x[0])[1].id] = f"[highest {k} on record]"
                    tags[min(vals, key=lambda x: x[0])[1].id] = f"[lowest {k} on record]"
            continue
        if not cfg.aggregates:
            keep.extend(seq[-K:])
            continue
        chosen = {seq[-1].id: seq[-1]}
        tags[seq[-1].id] = f"[latest {k} on record]"
        vals = [(fval(f), f) for f in seq]
        vals = [(v, f) for v, f in vals if v is not None]
        if len(vals) >= 2:
            hi = max(vals, key=lambda x: x[0])[1]; lo = min(vals, key=lambda x: x[0])[1]
            chosen[hi.id] = hi; tags[hi.id] = f"[highest {k} on record]"
            chosen[lo.id] = lo; tags.setdefault(lo.id, f"[lowest {k} on record]")
        keep.extend(chosen.values())
    return keep, tags
