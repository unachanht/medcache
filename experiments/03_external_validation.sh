#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/_common.sh"

export MEDCACHE_OUT_SUFFIX="${MEDCACHE_OUT_SUFFIX:-_scopedfix}"

"${PYTHON_BIN}" scripts/eicu_routing_bench.py \
  --config "${MEDCACHE_CONFIG}" \
  --stays "${MEDCACHE_EICU_STAYS:-150}" \
  --max-q "${MEDCACHE_EICU_QUESTIONS:-360}" \
  --workers "${MEDCACHE_WORKERS:-8}" \
  --seed "${MEDCACHE_SEED:-0}"

"${PYTHON_BIN}" scripts/ehrnoteqa_eval.py \
  --config "${MEDCACHE_CONFIG}" \
  --task both \
  --workers "${MEDCACHE_WORKERS:-10}"

"${PYTHON_BIN}" scripts/longhealth_eval.py \
  --config "${MEDCACHE_CONFIG}" \
  --task both \
  --workers "${MEDCACHE_WORKERS:-10}"
