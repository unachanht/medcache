"""MEMORY | C2a ownership (paper 4.2.3) — registry-backed, data-derived overlap.

Registries are DATA (memory/registries/*.json), not code: services.json (dept string -> canonical service;
latin patterns matched on word boundaries — 'neurology' contains 'urology' — CJK as substrings),
service_aliases.json (stem name -> service), concept_aliases.json (question phrase -> concept-key
fragments), specialty_map.json (native -> 5/10-registry ablation).

Overlap ownership generalizes the paper's hand map ("potassium -> nephrology AND cardiology"): a concept is
co-owned by every service that has RECORDED it for this patient by tq — read from the record, gold-blind.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

_R = Path(__file__).parent / "registries"
_LAT = re.compile(r"[a-z]")


def load_registry(name):
    return json.loads((_R / f"{name}.json").read_text())


class ServiceRegistry:
    def __init__(self):
        self.services = load_registry("services")
        self.aliases = load_registry("service_aliases")
        self.concept_aliases = load_registry("concept_aliases")
        self.specialty_map = load_registry("specialty_map")
        self._latin = [(s, re.compile(r"(?<![a-z])" + re.escape(p) + r"(?![a-z])"))
                       for s, d in self.services.items() for p in d["latin"]]
        self._cjk = [(s, p) for s, d in self.services.items() for p in d["cjk"]]

    def normalize(self, raw):
        low = str(raw or "").lower()
        for s, rx in self._latin:
            if rx.search(low):
                return s
        for s, p in self._cjk:
            if p in low:
                return s
        return "other"

    def stem_services(self, stem):
        """Services NAMED in a question stem (deterministic grounded routing)."""
        low = stem.lower()
        return {svc for w, svc in self.aliases.items()
                if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", low)}


def owner_index(facts, overlap=True):
    """{keyword: {service: first_arrival}} — the per-patient co-ownership map (overlap) or the
    single recording-service map (frozen)."""
    idx = {}
    for f in facts:
        s = f.derivation["owner"]
        d = idx.setdefault(f.keyword, {})
        if s not in d or f.arrival_time < d[s]:
            d[s] = f.arrival_time
    if overlap:
        return idx
    return idx  # same structure; single-owner semantics are enforced at partition build (store.py)
