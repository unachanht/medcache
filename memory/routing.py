"""MEMORY | routing (paper 4.3.3-4.3.4): τ-cascade over the gate, lean union, grounded expansion.

route() is pure over (question stem, PatientMemory, gate prediction): it never sees gold. Grounded
expansion is deterministic string matching — stem-named CONCEPTS pull their owners, stem-named SERVICES
join directly (registry-backed). always_broaden reproduces Ours-Union-Routed (coverage 1.0, gate unused).
"""
from __future__ import annotations

import re


def route(stem, mem, requesting, gate_pred, cfg, registry):
    """Return (keep:set, broadened:bool). gate_pred = (service, conf) or None (always_broaden)."""
    tq_active = mem.active_set(mem._route_tq)          # set by caller via mem._route_tq
    if cfg.always_broaden or gate_pred is None:
        return set(tq_active), True
    gsvc, conf = gate_pred
    if conf < cfg.tau:
        keep, broadened = set(tq_active), True
    else:
        keep, broadened = {requesting, gsvc} & (tq_active or {requesting}), False
    if cfg.grounded_routing:
        low = stem.lower()
        for k in mem.vocab:                             # stem-named concepts -> their owners
            if re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", low):
                keep |= {s for s, t0 in mem.key_first[k].items() if t0 <= mem._route_tq}
        keep |= registry.stem_services(stem)            # stem-named services
        keep &= tq_active or keep
    return keep, broadened
