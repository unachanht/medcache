"""CPU-only smoke check for the reproduction layout and core imports."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ROOT / "system"
sys.path.insert(0, str(SYSTEM))
sys.path.insert(0, str(SYSTEM / "experiments"))

from clinical_facts import Fact  # noqa: E402
from pipeline.guideline_registry import GuidelineRegistry  # noqa: E402
from pipeline import specialist_memory as specialist_memory  # noqa: E402


def main() -> int:
    fact = Fact(
        id="smoke.creatinine",
        text="Lab — creatinine: 2.2 mg/dL",
        keyword="creatinine",
        synonyms=[],
        category="lab",
        arrival_time=1.0,
        valid_start=1.0,
        valid_end=None,
        event_date="+1h",
        derivation={"concept": "creatinine"},
    )
    memories = specialist_memory.build_specialist_memories([fact], 2.0)
    assert "nephrology" in memories
    registry = GuidelineRegistry(["nephrology_full"])
    assert registry.module_text("nephrology_full")
    print("smoke imports: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
