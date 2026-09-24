"""CPU smoke test for the MIMIC -> MedCache -> reasoning-call pipeline.

The recording backend does not provide a clinical answer. It verifies that
real MIMIC rows can traverse temporal curation, memory placement, routing,
evidence assembly, specialist calls, and coordinator integration without
requiring a GPU or model server.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SYSTEM_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = SYSTEM_ROOT.parent
sys.path.insert(0, str(SYSTEM_ROOT))
sys.path.insert(0, str(SYSTEM_ROOT / "experiments"))


class RecordingClient:
    def __init__(self, ntok):
        self.ntok = ntok
        self.last = {}
        self.calls = []

    def chat(self, system, user, max_tokens=96, **_kwargs):
        if "You are the coordinating physician" in user:
            text = "ANSWER: A"
            stage = "coordinator"
        elif "HANDOFF CARD" in user:
            text = (
                "DECISION: dry-run\nEVIDENCE: packet received\n"
                "CONFLICTS: none checked\nUNCERTAINTY: model not invoked\n"
                "NEEDS: none"
            )
            stage = "specialist_handoff"
        elif "ASSESSMENT:" in user:
            text = "ASSESSMENT: dry-run evidence packet received"
            stage = "specialist_assessment"
        else:
            text = "ANSWER: A"
            stage = "single_reader"
        prompt_tokens = self.ntok(system) + self.ntok(user)
        self.last = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": self.ntok(text),
            "cached_tokens": 0,
            "ttft": 0.0,
            "finish_reason": "stop",
        }
        self.calls.append(
            {
                "stage": stage,
                "system_chars": len(system),
                "user_chars": len(user),
                "max_tokens": max_tokens,
            }
        )
        return text, 0.0


class RecordingBackend:
    def __init__(self):
        self.ntok = lambda text: len((text or "").split())
        self.client = RecordingClient(self.ntok)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=os.environ.get("MIMIC_DATA"),
        help="MIMIC-IV hosp directory",
    )
    parser.add_argument(
        "--benchmark",
        default="annotations/benchmark_100.json",
    )
    parser.add_argument("--subjects", type=int, default=1)
    parser.add_argument("--min-visits", type=int, default=1)
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "experiment_data" / "generated" / "mimic_pipeline_smoke.json"),
    )
    args = parser.parse_args()
    if not args.data:
        parser.error("--data or MIMIC_DATA is required")

    data_dir = Path(args.data).expanduser().resolve()
    required = [
        "admissions.csv.gz",
        "d_labitems.csv.gz",
        "labevents.csv.gz",
        "prescriptions.csv.gz",
    ]
    missing = [name for name in required if not (data_dir / name).is_file()]
    if missing:
        raise SystemExit(f"missing MIMIC files under {data_dir}: {missing}")
    os.environ["MIMIC_DATA"] = str(data_dir)
    os.environ.setdefault("MIMIC_NOTE_DATA", str(data_dir / "_notes_not_available"))

    import pandas as pd

    import mimic_loader as M
    from mimic_longhorizon import longhorizon_cohort, subject_facts
    from pipeline import specialist_memory as SM
    from pipeline.guideline_registry import GuidelineRegistry
    from pipeline.real_notes import load_notes
    from annotate_prepare import load_prescriptions
    from build_mcq import FULL
    from scripts.exp2_run import full_record
    from scripts.mas_factorial_e2e import SYSTEMS, answer

    benchmark_path = SYSTEM_ROOT / args.benchmark
    benchmark = json.loads(benchmark_path.read_text())["benchmark"]
    questions_by_patient = {}
    for item in benchmark:
        questions_by_patient.setdefault(int(item["patient_id"]), []).append(item)

    patient_ids, labs, first_admit = longhorizon_cohort(
        n_subjects=max(args.subjects * 5, args.subjects),
        min_visits=args.min_visits,
        by="volume",
        pool_mult=1,
        data_dir=data_dir,
    )
    selected = [
        patient_id
        for patient_id in patient_ids
        if patient_id in questions_by_patient
    ][: args.subjects]
    if not selected:
        raise SystemExit(
            "no overlap between the selected MIMIC cohort and benchmark patients"
        )

    items = M.labitems(data_dir)
    prescriptions = load_prescriptions(selected, first_admit)
    notes = load_notes(selected)
    registry = GuidelineRegistry(sorted(set(FULL.values())))
    module_text = {
        specialty: registry.module_text(FULL[specialty])
        for specialty in SM.SPECIALTIES
    }
    union_text = "\n\n".join(sorted(set(module_text.values())))

    output = {
        "mode": "recording_backend_no_clinical_answer",
        "code_root": str(SYSTEM_ROOT),
        "mimic_data": str(data_dir),
        "patients": [],
    }
    for patient_id in selected:
        lab_facts = subject_facts(patient_id, labs, items, first_admit)
        query_time = max(fact.arrival_time for fact in lab_facts) + 1.0
        extended = full_record(
            patient_id,
            lab_facts,
            prescriptions,
            notes,
            pd.Timestamp(first_admit[patient_id]),
            query_time,
        )
        curated = SM.central_curated(extended, query_time)
        memories = SM.build_specialist_memories(extended, query_time)
        active = SM.route(extended, query_time)

        candidates = questions_by_patient[patient_id]
        benchmark_item = next(
            (item for item in candidates if item.get("cross_specialty")),
            candidates[0],
        )
        required_specialties = [
            specialty
            for specialty in benchmark_item.get("required_specialties", [])
            if specialty in SM.SPECIALTIES
        ] or ["nephrology"]
        question = {
            "stem": benchmark_item["question"],
            "options": benchmark_item["options"],
            "gold_idx": benchmark_item["gold_index"],
            "kind": (
                "cross"
                if benchmark_item.get("cross_specialty")
                else "local"
            ),
            "specialty": required_specialties[0],
        }
        patient_state = {
            "ext": extended,
            "curated": curated,
            "mems": memories,
            "active": active,
            "mod": module_text,
            "union_text": union_text,
        }
        backend = RecordingBackend()
        prediction, cost = answer(
            backend,
            SYSTEMS["Ours-Union-Routed"],
            patient_state,
            question,
            "natural",
            backend.ntok,
        )
        output["patients"].append(
            {
                "patient_id": patient_id,
                "question_kind": question["kind"],
                "lab_facts": len(lab_facts),
                "extended_facts": len(extended),
                "curated_facts": len(curated),
                "active_specialties": sorted(active),
                "memory_sizes": {
                    specialty: len(facts)
                    for specialty, facts in memories.items()
                    if facts
                },
                "reasoning_calls": backend.client.calls,
                "reasoning_call_count": len(backend.client.calls),
                "recording_prediction": prediction,
                "cost_shape": cost,
            }
        )

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))
    print(f"saved -> {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
