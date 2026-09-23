"""Per-question audit trace — always persisted (the reconstruction the colleague needed, institutionalized)."""
from __future__ import annotations

import json
from pathlib import Path


class TraceWriter:
    def __init__(self, path):
        self.path = Path(path)
        self._fh = open(self.path, "a")

    def write(self, **rec):
        self._fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()

    def close(self):
        self._fh.close()
