#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/_common.sh"

"${PYTHON_BIN}" scripts/apc_server_sweep.py \
  --config "${MEDCACHE_CONFIG}" \
  --patients "${MEDCACHE_APC_PATIENTS:-60}" \
  --seeds "${MEDCACHE_SEEDS:-0,1,2}"
