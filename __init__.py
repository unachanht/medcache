"""MedCache — validity-curated, service-partitioned longitudinal memory + a conditional reasoning chain.

    from pipeline.medcache import MedCache, PRESETS
    mc = MedCache(PRESETS["OURS3"])           # or "PAPER" to reproduce the frozen paper system
    mem = mc.build_mm20(patient_id)           # Phase A: query-independent memory
    ans = mc.answer(mem, question)            # Phase B: route -> det/focused/coordination/reader

See README.md (how to run), memory/README.md and reasoning/README.md (part-level docs).
"""
from .config import MedCacheConfig, PRESETS  # noqa: F401
from .memory import PatientMemory, ServiceRegistry  # noqa: F401
from .answer import MedCache  # noqa: F401
