#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/_common.sh"

export MEDCACHE_BENCHMARK="${MEDCACHE_BENCHMARK:-annotations/benchmark_100.json}"
export MEDCACHE_POOL="${MEDCACHE_POOL:-160}"
export MEDCACHE_WORKERS="${MEDCACHE_WORKERS:-6}"

"${PYTHON_BIN}" scripts/mdagents_style.py
"${PYTHON_BIN}" scripts/med_sraf_style.py
"${PYTHON_BIN}" scripts/clinicalagents_style.py
