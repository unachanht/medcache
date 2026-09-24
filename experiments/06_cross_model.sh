#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/_common.sh"

export MEDCACHE_OUT_SUFFIX="${MEDCACHE_OUT_SUFFIX:-_mistral}"

"${PYTHON_BIN}" scripts/main_table_gated.py \
  --config configs/mistral24_vllm.yaml \
  --benchmark annotations/benchmark_100.json \
  --pool "${MEDCACHE_POOL:-160}" \
  --min-visits "${MEDCACHE_MIN_VISITS:-8}" \
  --workers "${MEDCACHE_WORKERS:-8}"
