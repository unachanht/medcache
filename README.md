# MedCache — the consolidated system

Validity-curated, service-partitioned longitudinal memory (**memory part**) + a conditional answer chain
with a deterministic tier (**reasoning part**). This package reproduces the MedCache paper's system
(METHOD_OUTLINE, frozen 2026-07-16) via the `PAPER` preset, and the evolved mm20 method (`OURS3`, default)
— every intermediate arm of the repair ladder is a config, not a code fork.

## How to run

```bash
# 0) environment (from the repo root)
source .venv/bin/activate            # torch, transformers; no vLLM needed for memory-only use

# 1) serve a reader (any OpenAI-compatible vLLM endpoint; the paper model:)
CUDA_VISIBLE_DEVICES=<gpu> HF_HOME=/data/hf_home vllm serve Qwen/Qwen3.6-35B-A3B \
  --served-model-name q36c --port 8011 --max-model-len 131072 \
  --gpu-memory-utilization 0.62 --max-num-seqs 64 --enable-prefix-caching
export MM20_VLLM_URL=http://localhost:8011/v1   # + MM20_JUDGE_URL for a separately pinned judge

# 2) python API
python - <<'PY'
from pipeline.medcache import MedCache, PRESETS
mc  = MedCache(PRESETS["OURS3"])       # "PAPER" reproduces the frozen paper system
mem = mc.build_mm20(1000151835)        # Phase A: build the memory once (CPU, sub-second)
q   = mc.mm20_questions(1000151835)[0]
ans = mc.answer(mem, q)                # Phase B: route -> det/focused/coordination/reader
print(ans.lane, ans.text)              # ans.trace has the packet/series/route audit record
PY

# 3) full mm20 benchmark run (writes experiments/mm20_answer_<tag>.json, per-axis report)
python -m pipeline.medcache.eval.mm20 --preset OURS3 --workers 16 --tag _pkgsmoke

# 4) tests (LLM-free goldens; must stay green)
python - <<'PY'
import sys; sys.path.insert(0,'tests')
import test_medcache_memory as T
[getattr(T,n)() for n in dir(T) if n.startswith('test_')]; print("goldens OK")
PY
```

## Config quick reference

`MedCacheConfig` fields are the ablation surface (see `config.py` docstrings). Presets: `PAPER` (frozen
paper method incl. conditional coordination), `OURS3` (default; all repairs + det tier), `OURS2`,
`UNION_RAW` (delivery ceiling). Reader budgets/URLs come from env (`MM20_*`) or the dataclass.

## Layout

- `memory/`     Phase A + routing — see `memory/README.md`
- `reasoning/`  the answer chain — see `reasoning/README.md`
- `eval/`       mm20 benchmark runner, judge (+canary), micro/macro-8 reports
- `trace.py`    per-question audit records (always persisted)

## Reproducibility contract

- Goldens (`tests/test_medcache_memory.py`) pin the package to the validated runs at fact-id level.
- The gate ships trained (`memory/assets/gate_mm20.pt`: weights + fold split + standardization + seed);
  `memory/assets/retrain_gate.py` retrains for a new dataset.
- Legacy wart, documented: aggregate hi/lo TAGS use the ours2-era value parser (`series.fval_legacy`),
  the det tier uses the corrected one (`series.fval`) — collapsing them changes behavior; re-benchmark first.
- `PAPER` preset on mm20 must reproduce ≈0.344 micro; `OURS3` ≈0.59 (q36c reader+judge).
