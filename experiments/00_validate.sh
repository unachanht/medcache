#!/usr/bin/env bash
set -euo pipefail
REPRO_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "${REPRO_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
"${PYTHON_BIN}" -B tests/smoke_imports.py
"${PYTHON_BIN}" -B -m unittest discover -s tests -v
"${PYTHON_BIN}" -B - <<'PYTHON'
import ast
from pathlib import Path
for folder in ("system", "lemma_bench", "tests"):
    for path in Path(folder).rglob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
print("Python syntax: PASS")
PYTHON
