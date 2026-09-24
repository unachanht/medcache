"""Matched answer-integration comparison on the 60 cross-specialty MCQs."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from repro_paths import GENERATED_RESULTS_DIR, ensure_runtime_dirs  # noqa: E402
from pipeline.expert_executor import make_backend  # noqa: E402
from pipeline.guideline_registry import GuidelineRegistry  # noqa: E402
from pipeline import specialist_memory as SM  # noqa: E402
from pipeline.real_notes import load_notes  # noqa: E402
from annotate_prepare import load_prescriptions  # noqa: E402
from scripts.mas_factorial_e2e import (  # noqa: E402
    COORD_BUDGET,
    _add,
    _assess,
    _call,
    _coord,
    _ctx,
    _opts,
    _parse,
    _zero,
)
from scripts.exp2_run import full_record  # noqa: E402
from build_mcq import FULL  # noqa: E402

SUBCALL = 60
SINGLE_NAT = 700
SINGLE_MATCH = COORD_BUDGET
CELLS = ["union_single", "union_decomp", "partition_coord", "partition_nocoord"]


def union_pool(patient):
    seen, out = set(), []
    for specialty in sorted(patient["active"]):
        for fact in patient["mems"].get(specialty, []):
            if id(fact) not in seen:
                seen.add(id(fact))
                out.append(fact)
    return out


def reason_prompt(context, question):
    return (
        f"{context}\nQuestion: {question['stem']}\n{_opts(question)}\n"
        "Reason through the relevant specialties, then end with "
        "'ANSWER: <A|B|C|D>'."
    )


def aspect_subquestion(context, question, specialty):
    return (
        f"{context}\nConsider specifically the {specialty} aspects of this case. "
        f"In one line, state the key consideration for: {question['stem']}\n"
        "Format: 'CONSIDERATION: <text>'."
    )


def answer_cell(backend, cell, patient, question, ntok, budget):
    cost = _zero()
    if cell == "union_single":
        context = _ctx(union_pool(patient), question, "natural", ntok)
        text, call_cost = _call(
            backend, "", reason_prompt(context, question), budget, ntok
        )
        _add(cost, call_cost)
        return _parse(text), cost

    if cell == "union_decomp":
        context = _ctx(union_pool(patient), question, "natural", ntok)
        cards = []
        for specialty in sorted(patient["active"]):
            text, call_cost = _call(
                backend,
                "",
                aspect_subquestion(context, question, specialty),
                SUBCALL,
                ntok,
            )
            _add(cost, call_cost)
            cards.append((specialty, (text or "").strip()[:280]))
        if not cards:
            return -1, cost
        text, call_cost = _call(
            backend, "", _coord(cards, question), budget, ntok
        )
        _add(cost, call_cost)
        return _parse(text), cost

    contributors = [
        specialty
        for specialty in sorted(patient["active"])
        if patient["mems"].get(specialty)
    ]
    if cell == "partition_coord":
        cards = []
        for specialty in contributors:
            context = _ctx(
                patient["mems"][specialty], question, "natural", ntok
            )
            text, call_cost = _call(
                backend,
                patient["mod"].get(specialty, ""),
                _assess(context, question, specialty),
                40,
                ntok,
            )
            _add(cost, call_cost)
            cards.append((specialty, (text or "").strip()[:280]))
        if not cards:
            return -1, cost
        text, call_cost = _call(
            backend, "", _coord(cards, question), budget, ntok
        )
        _add(cost, call_cost)
        return _parse(text), cost

    votes = []
    for specialty in contributors:
        context = _ctx(patient["mems"][specialty], question, "natural", ntok)
        prompt = (
            f"{context}\nQuestion: {question['stem']}\n{_opts(question)}\n"
            "Respond with only 'ANSWER: <A|B|C|D>'."
        )
        text, call_cost = _call(
            backend, patient["mod"].get(specialty, ""), prompt, 8, ntok
        )
        _add(cost, call_cost)
        vote = _parse(text)
        if vote >= 0:
            votes.append(vote)
    if not votes:
        return -1, cost
    return Counter(votes).most_common(1)[0][0], cost


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--pool", type=int, default=160)
    parser.add_argument("--min-visits", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text())
    backend = make_backend(cfg)
    ntok = backend.ntok
    registry = GuidelineRegistry(sorted(set(FULL.values())))
    module_text = {
        specialty: registry.module_text(FULL[specialty])
        for specialty in SM.SPECIALTIES
    }
    benchmark = json.loads(
        (REPO / "annotations/benchmark_100.json").read_text()
    )["benchmark"]
    cross = [item for item in benchmark if item.get("cross_specialty")]
    wanted = {item["patient_id"] for item in cross}

    import mimic_loader as M
    from mimic_longhorizon import subject_facts
    from pipeline.cohort_cache import get_cohort

    items = M.labitems()
    subject_ids, lab, first_admit = get_cohort(args.pool, args.min_visits)
    cohort = {
        subject_id: subject_facts(
            subject_id, lab, items, first_admit
        )
        for subject_id in subject_ids
        if subject_id in wanted
    }
    prescriptions = load_prescriptions(list(cohort), first_admit)
    notes = load_notes(list(cohort))

    patients = {}
    for subject_id, lab_facts in cohort.items():
        if not lab_facts:
            continue
        query_time = max(fact.arrival_time for fact in lab_facts) + 1.0
        extended = full_record(
            subject_id,
            lab_facts,
            prescriptions,
            notes,
            pd.Timestamp(first_admit[subject_id]),
            query_time,
        )
        patients[subject_id] = {
            "mems": SM.build_specialist_memories(extended, query_time),
            "active": SM.route(extended, query_time),
            "mod": module_text,
        }

    questions = [
        (
            item["patient_id"],
            {
                "stem": item["question"],
                "options": item["options"],
                "gold_idx": item["gold_index"],
            },
        )
        for item in cross
        if item["patient_id"] in patients
    ]
    print(
        f"cross MCQs={len(questions)} | patients={len(patients)}",
        flush=True,
    )

    thread_local = threading.local()

    def thread_backend():
        if not hasattr(thread_local, "backend"):
            thread_local.backend = make_backend(cfg)
        return thread_local.backend

    tasks = [
        (subject_id, question, cell, "natural")
        for subject_id, question in questions
        for cell in CELLS
    ]
    tasks.extend(
        (subject_id, question, "union_single", "matched")
        for subject_id, question in questions
    )
    records = defaultdict(lambda: {"n": 0, "ok": 0, "cost": _zero()})

    def run(task):
        subject_id, question, cell, mode = task
        budget = (
            SINGLE_MATCH
            if mode == "matched"
            else SINGLE_NAT
            if cell == "union_single"
            else COORD_BUDGET
        )
        prediction, cost = answer_cell(
            thread_backend(),
            cell,
            patients[subject_id],
            question,
            ntok,
            budget,
        )
        name = cell if mode == "natural" else "union_single@matched"
        return name, int(prediction == question["gold_idx"]), cost

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run, task) for task in tasks]
        for future in as_completed(futures):
            name, correct, cost = future.result()
            records[name]["n"] += 1
            records[name]["ok"] += correct
            _add(records[name]["cost"], cost)

    print(f"done in {time.perf_counter() - started:.0f}s", flush=True)
    output = {}
    order = [
        "union_single",
        "union_single@matched",
        "union_decomp",
        "partition_coord",
        "partition_nocoord",
    ]
    for name in order:
        record = records[name]
        n = max(record["n"], 1)
        output[name] = {
            "cross_acc": record["ok"] / n,
            "dec_tok": record["cost"]["dec"] // n,
            "calls": round(record["cost"]["calls"] / n, 1),
            "n": record["n"],
        }
        print(name, output[name])

    ensure_runtime_dirs()
    path = GENERATED_RESULTS_DIR / "coordination_factorial_results.json"
    path.write_text(json.dumps(output, indent=1))
    print(f"saved -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
