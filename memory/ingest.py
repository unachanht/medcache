"""MEMORY | Source adapters -> the Fact stream (paper 4.2.1).

Every source is normalized to the repo Fact contract (medmem_loader.Fact): keyword (concept key), text,
category, arrival_time, valid_start/valid_end, derivation{owner, service, visit, field}. Two adapters:

  mm20   per-visit structured event_chain (delegates to repo-root mm20_loader — single source of truth;
         registry equality is guarded by tests/test_medcache_memory.py)
  mimic  structured labs/prescriptions/notes via scripts.exp2_run.full_record (paper cohort) — import-light
         wrapper; requires the MIMIC data tree.

LOCK 2 holds at this layer: adapters read the record only — never a question, never gold.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments"))


def mm20_patients():
    import mm20_loader as L
    return L.patients()


def mm20_facts(pid, partition="native"):
    """Fact stream for one mm20 patient (owner = native hospital service)."""
    import mm20_loader as L
    return L.patient_facts(pid, partition)


def mm20_visit_owner(pid, partition="native"):
    import mm20_loader as L
    return L.visit_owner(pid, partition)


def mm20_questions(pid):
    """Benchmark questions (EVAL input, not memory input) — surfaced here for runner convenience."""
    import mm20_loader as L
    return L.questions(pid)


def mimic_facts(sid, lab, items, first_admit):
    """Paper-cohort adapter: labs (+prescriptions/notes via exp2 helpers) -> Facts."""
    from mimic_longhorizon import subject_facts
    return subject_facts(sid, lab, items, first_admit)
