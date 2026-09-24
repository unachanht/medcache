#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/_common.sh"

"${PYTHON_BIN}" scripts/ablation_multiseed.py \
  --config "${MEDCACHE_CONFIG}" \
  --benchmark annotations/benchmark_100.json \
  --pool "${MEDCACHE_POOL:-160}" \
  --min-visits "${MEDCACHE_MIN_VISITS:-8}" \
  --workers "${MEDCACHE_WORKERS:-10}" \
  --seeds "${MEDCACHE_SEEDS:-0,1,2}" \
  --mode both \
  --out-suffix _cat3

"${PYTHON_BIN}" scripts/router_ablation.py --config "${MEDCACHE_CONFIG}"

"${PYTHON_BIN}" scripts/coordination_factorial.py \
  --config "${MEDCACHE_CONFIG}" \
  --pool "${MEDCACHE_POOL:-160}" \
  --min-visits "${MEDCACHE_MIN_VISITS:-8}" \
  --workers "${MEDCACHE_WORKERS:-8}"
