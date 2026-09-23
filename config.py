"""MedCacheConfig — every method lever in one place; PRESETS reproduce the paper ladder.

The config IS the ablation surface: each boolean below corresponds to one row of the repair ladder
(FINDINGS Tables 9/10/15/16), so `replace(PRESETS["PAPER"], overlap_ownership=True)` etc. reproduces any
intermediate arm without code changes.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace  # noqa: F401  (replace re-exported for sweeps)


@dataclass(frozen=True)
class MedCacheConfig:
    # ---- memory: validity (paper C1) ----
    validity_k: int = 1                  # labs kept per concept (B1 knob)
    trajectory_rule: bool = True         # data-derived series retention (>=min_recur numeric recurrences);
    min_recur: int = 3                   #   False -> only the frozen creatinine carve-out (paper literal)
    aggregates: bool = True              # keep+tag min/max/latest per numeric concept (ours2 repair 2)
    # ---- memory: ownership (paper C2a) ----
    overlap_ownership: bool = True       # concept co-owned by every service that recorded it (potassium rule,
                                         #   data-derived); False -> single owner = recording service (frozen)
    # ---- memory: routing (paper C2b + 4.3.3/4.3.4) ----
    tau: float = 0.5                     # cascade confidence threshold
    always_broaden: bool = False         # Ours-Union-Routed mode (coverage 1.0, no gate needed)
    grounded_routing: bool = True        # stem-named concepts/services join the route (deterministic)
    gate_assets: str = "gate_mm20.pt"    # shipped trained head (memory/assets/); "" -> must retrain
    # ---- reasoning ----
    det_tier: bool = True                # deterministic primitives answer rule-decidable questions
    coordination: bool = True            # §4.3.6 conditional coupled path (assess -> coordinate); the
                                         #   condition is >=2 routed owners on a coupled decision, NOT per-query MAS
    attribution_prompt: bool = True      # answer-first prompt (ours2 repair 1); False -> benchmark-native prompt
    # ---- reader/judge serving ----
    reader_url: str = field(default_factory=lambda: os.environ.get("MM20_VLLM_URL", "http://localhost:8011/v1"))
    reader_model: str = field(default_factory=lambda: os.environ.get("MM20_READER_MODEL", "q36c"))
    judge_url: str = field(default_factory=lambda: os.environ.get("MM20_JUDGE_URL", ""))   # "" -> reader
    judge_model: str = field(default_factory=lambda: os.environ.get("MM20_JUDGE_MODEL", "q36c"))
    mc_budget: int = field(default_factory=lambda: int(os.environ.get("MM20_DIRECT_BUDGET", "512")))
    open_budget: int = field(default_factory=lambda: int(os.environ.get("MM20_OPEN_BUDGET", "200")))
    ctx_cap_tok: int = 100_000           # relevance-rank to fit when a rendered context exceeds this
    seed: int = 0


PRESETS = {
    # The paper's frozen method (METHOD_OUTLINE 2026-07-16): single-owner partitions, current-value
    # curation with the creatinine carve-out only, lean gate cascade, single reader + conditional
    # coordination, deterministic verifier as flag-only (det tier off as ANSWERER).
    "PAPER": MedCacheConfig(trajectory_rule=False, aggregates=False, overlap_ownership=False,
                            grounded_routing=False, det_tier=False, attribution_prompt=False),
    # The evolved method (mm20 Tables 15/16): every repair on. THE default.
    "OURS3": MedCacheConfig(),
    # ladder intermediates
    "OURS2": MedCacheConfig(det_tier=False),
    "UNION_RAW": MedCacheConfig(always_broaden=True, validity_k=10**9, trajectory_rule=False,
                                aggregates=False, det_tier=False, attribution_prompt=False),
}
