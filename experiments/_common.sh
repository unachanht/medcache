#!/usr/bin/env bash
set -euo pipefail

REPRO_ROOT="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -f "${REPRO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPRO_ROOT}/.env"
  set +a
fi

export MEDCACHE_CONFIG="${MEDCACHE_CONFIG:-configs/reproduction_qwen.yaml}"
export MEDCACHE_OUTPUT_DIR="${MEDCACHE_OUTPUT_DIR:-${REPRO_ROOT}/experiment_data/generated}"
export MEDCACHE_EXPAND_K="${MEDCACHE_EXPAND_K:-1}"
export PYTHON_BIN="${PYTHON_BIN:-python3}"
cd "${REPRO_ROOT}/system"
