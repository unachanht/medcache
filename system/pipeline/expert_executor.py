"""Stages 3-4 — run the guideline experts and produce independent per-expert decisions.

ALL experts are executed for EVERY patient (no oracle active set). Each expert returns exactly one of:
applicable (with a criterion label) / insufficient_evidence. The request text (guideline module -> evidence
-> question) is built by ONE shared helper, so Factorized-Fresh and Factorized-Cached issue byte-identical
requests; only whether the module prefix is re-encoded (fresh) or reused (cached) differs. Any accuracy gap
between them is therefore a bug, not a reuse trade-off.

Token accounting is named honestly:
  context_tokens          total tokens attended at generation (module + suffix)
  forward_prefill_tokens  tokens actually forwarded THIS call (fresh: module+suffix; cached: suffix only)
  reused_prefix_tokens    module tokens served from a warm prefix (cached: module; fresh: 0)

Backends: HFBackend (runnable now; real KV reuse) and VLLMBackend (true APC serving study; hook only).
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from pipeline.aggregate import APPLICABLE, INSUFFICIENT  # noqa: E402

# Explicit per-criterion label registry (ORDER = display order; first is the "negative"/normal label).
LABELS = {
    "anion_gap": ["normal", "high"],
    "aki": ["no", "yes"],
    "hba1c": ["normal", "prediabetes", "diabetes"],
    "tsh": ["normal", "hypothyroidism", "hyperthyroidism"],
    "aki_kdigo_cr": ["no_aki", "stage_1", "stage_2", "stage_3", "baseline_or_window_insufficient"],
}

# Fixed per-criterion question templates (NOT derived from the patient -> no gold/oracle leakage).
QUESTION = {
    "anion_gap": "Using the rule and the patient evidence above, is the anion gap HIGH? "
                 "Your first and only line must be 'ANSWER: high' or 'ANSWER: normal'. Do not output reasoning.",
    "aki": "Using the rule and the patient evidence above, does the patient meet AKI? "
           "Your first and only line must be 'ANSWER: yes' or 'ANSWER: no'. Do not output reasoning.",
    "hba1c": "Using the rule and the patient evidence above, classify glycemic status. Your first and only "
             "line must be 'ANSWER: normal', 'ANSWER: prediabetes', or 'ANSWER: diabetes'. Do not output reasoning.",
    "tsh": "Using the rule and the patient evidence above, classify thyroid status. Your first and only line "
           "must be 'ANSWER: normal', 'ANSWER: hypothyroidism', or 'ANSWER: hyperthyroidism'. Do not output reasoning.",
    "aki_kdigo_cr": "Using the reference above and the patient's serum-creatinine time series, assign the KDIGO "
                    "creatinine-based AKI stage. Your first and only line must be 'ANSWER: <label>' where <label> "
                    "is exactly one of: no_aki, stage_1, stage_2, stage_3, baseline_or_window_insufficient. "
                    "Do not output reasoning.",
}

APC_PAGE_TOKENS = 1056   # measured vLLM block size; a module below this caches 0 blocks


def expert_suffix(criterion, evidence_text):
    """The ONE request suffix (evidence + question) used by BOTH fresh and cached paths -> identical tokens."""
    return "\n" + evidence_text + "\n" + QUESTION[criterion]


def expert_answer_patterns(criterion):
    """Regex contract shared by generation stopping and completion diagnostics."""
    choices = "|".join(re.escape(label) for label in LABELS[criterion])
    return [rf"^\s*ANSWER\s*:\s*(?:{choices})\b"]


def composite_answer_patterns(criteria):
    patterns = []
    for criterion in criteria:
        choices = "|".join(re.escape(label) for label in LABELS[criterion])
        patterns.append(rf"^\s*{re.escape(criterion)}\s*:\s*(?:{choices})\b")
    return patterns


def completion_satisfied(text, patterns):
    return bool(patterns) and all(re.search(pattern, text, re.I | re.M) for pattern in patterns)


class HFBackend:
    def __init__(self, model_id, gpu, max_new):
        raise RuntimeError(
            "The clean reproduction snapshot supports the vLLM backend. "
            "Set model.backend: vllm and start the server described in "
            "experiments/README.md."
        )


def make_backend(cfg):
    m = cfg["model"]
    # per-call budgets in cfg['execution'] always override; this is only the backend's fallback default.
    default_max_new = cfg.get("execution", {}).get("factorized_quality_max_new", m.get("max_new", 200))
    if m["backend"] == "hf":
        return HFBackend(m["id"], m["gpu"], default_max_new)
    if m["backend"] == "vllm":                          # engine-managed APC prefix caching (real serving metrics)
        from pipeline.vllm_backend import VLLMHarnessBackend
        return VLLMHarnessBackend(cfg)
    raise ValueError(f"unknown backend {m['backend']}")


def decide(criterion, gen_text, sufficient):
    """Map a generation to a per-expert decision (no gold). Insufficient evidence -> abstain (never a label)."""
    if not sufficient:
        return {"criterion": criterion, "label": None, "applicability": INSUFFICIENT}
    choices = LABELS[criterion]
    match = re.search(
        r"^\s*ANSWER\s*:\s*(" + "|".join(map(re.escape, choices)) + r")\b",
        gen_text or "",
        re.I | re.M,
    )
    label = match.group(1).lower() if match else None
    return {"criterion": criterion, "label": label, "applicability": APPLICABLE}
