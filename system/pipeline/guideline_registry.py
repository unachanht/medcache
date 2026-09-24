"""Stage 2 — the versioned specialty guideline modules (the experts' FIXED knowledge).

RUNTIME BOUNDARY: this reads ONLY `data/guideline_modules/manifest.json` and the fixed `.txt` bytes it names,
resolved by criterion ID. It must NEVER import the authoring tool, read the source corpus, or use an authoring
section index for content selection (that provenance lives in the manifest, not in a runtime path). The bytes
are hash-verified on load, so a silently edited module fails fast.

Modules are authored offline by `scripts/build_guideline_modules.py`. The Type-A modules are labelled
`hand_authored_rule_summary` — they are NOT verbatim guideline text; see each module's `source_kind`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "data" / "guideline_modules"
ALLOWED_SOURCE_KIND = {"verbatim_guideline_excerpt", "curated_from_guideline", "hand_authored_rule_summary"}


class GuidelineRegistry:
    def __init__(self, criteria, root=ROOT):
        self.root = Path(root)
        man = json.loads((self.root / "manifest.json").read_text())
        self.criteria = list(criteria)
        self._m, self._text = {}, {}
        for c in self.criteria:
            if c not in man:
                raise KeyError(f"criterion '{c}' not in {self.root}/manifest.json — run "
                               f"scripts/build_guideline_modules.py")
            e = man[c]
            assert e["source_kind"] in ALLOWED_SOURCE_KIND, f"{c}: bad source_kind {e['source_kind']}"
            raw = (self.root / e["module_file"]).read_bytes()
            got = hashlib.sha256(raw).hexdigest()
            if got != e["sha256"]:
                raise ValueError(f"{c}: module bytes sha256 {got[:12]} != manifest {e['sha256'][:12]} — "
                                 f"module edited without re-running the authoring tool")
            self._m[c] = e
            self._text[c] = raw.decode()

    def module_text(self, criterion):
        return self._text[criterion]

    def token_count(self, criterion):
        return self._m[criterion].get("token_count")           # None until the authoring tool is run with a tokenizer

    def source_kind(self, criterion):
        return self._m[criterion]["source_kind"]

    def output_labels(self, criterion):
        return self._m[criterion]["output_labels"]

    def required_variables(self, criterion):
        return self._m[criterion]["required_variables"]

    def specialty(self, criterion):
        return self._m[criterion].get("specialty", criterion)

    def manifest_entry(self):
        """Provenance for the run's manifest.json — proves the exact module bytes + source_kind used."""
        return {c: {k: self._m[c].get(k) for k in
                    ("task_class", "module_version", "source_kind", "sha256", "token_count",
                     "expected_cacheable_blocks", "source_citations")} for c in self.criteria}
