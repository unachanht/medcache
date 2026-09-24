#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/_common.sh"

if [[ -z "${MIMIC_DATA:-}" || ! -d "${MIMIC_DATA}" ]]; then
  echo "MIMIC_DATA must point to an existing MIMIC-IV hosp directory." >&2
  exit 1
fi

"${PYTHON_BIN}" scripts/smoke_mimic_pipeline.py \
  --data "${MIMIC_DATA}" \
  --subjects "${MEDCACHE_SMOKE_SUBJECTS:-1}" \
  --min-visits "${MEDCACHE_MIN_VISITS:-1}"
