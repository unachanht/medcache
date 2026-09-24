#!/usr/bin/env bash
set -euo pipefail

REPRO_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
SOURCE_DIR="${REPRO_ROOT}/experiment_data/restricted/mimic/annotations"
LINK_PATH="${REPRO_ROOT}/system/annotations"

if [[ ! -d "${SOURCE_DIR}" ]]; then
  echo "Missing ${SOURCE_DIR}"
  echo "Place the credentialed/derived MIMIC annotation bundle there first."
  exit 1
fi

if [[ -e "${LINK_PATH}" || -L "${LINK_PATH}" ]]; then
  echo "Already present: ${LINK_PATH}"
  exit 0
fi

ln -s ../experiment_data/restricted/mimic/annotations "${LINK_PATH}"
echo "Linked ${LINK_PATH} -> ${SOURCE_DIR}"
