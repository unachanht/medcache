"""Exp 2 RUN — the systems ladder over the verified 100-patient benchmark, with the FULL specialty guideline
modules as expert knowledge. Reuses the FROZEN answer() + systems from mas_factorial_e2e. Data-layer
separation honored: Central-Full reads the RAW record (labs+meds+notes); Central-Curated / Shared / Distributed
/ Hybrid / KnowledgeUnion read the atomized validity memory. Cross-specialty MCQs -> the coordination path.

Run:  HF_HOME=/data/hf_home .venv/bin/python scripts/exp2_run.py --config configs/unified_qwen36_vllm.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments"))
from repro_paths import GENERATED_RESULTS_DIR, ensure_runtime_dirs

from pipeline.expert_executor import make_backend  # noqa: E402
from pipeline.guideline_registry import GuidelineRegistry  # noqa: E402
from pipeline import specialist_memory as SM  # noqa: E402
from clinical_facts import make_fact as _mkfact  # noqa: E402
from pipeline.real_notes import load_notes  # noqa: E402
from annotate_prepare import load_prescriptions  # noqa: E402
from scripts.mas_factorial_e2e import answer, SYSTEMS, _zero, _add  # noqa: E402  (FROZEN)
from build_mcq import FULL  # noqa: E402

# Guideline access held CONSTANT (all have guidelines) so the contrast is memory-organization + routing, not
# guideline availability. Central-RAG-G = fair budget + guidelines; KnowledgeUnion = oracle ceiling (curated +
# all guidelines); the 4 MAS cells = {shared,distributed}x{all,routed} 2x2 (MAS-*-All isolate memory from
# routing; MAS-Shared-All has the SAME info as Union -> controls the verification circularity).
EXP2_SYS = ["Central-RAG-G", "Central-KnowledgeUnion",
            "MAS-Shared-All", "MAS-Shared-Routed", "MAS-Distributed-All", "Ours-Distributed-Routed",
            "Hybrid-Distributed-Routed",
            "Ours-Union-Routed", "MAS-Distributed-All-Union"]  # the over-inclusive-routing retrieval fix


def _hrs(dt, t0):
    try:
        return (pd.Timestamp(dt) - t0).total_seconds() / 3600.0
    except Exception:
        return 0.0


def full_record(sid, labfacts, presc, notes, t0, tq):
    facts = list(labfacts)
    for i, m in enumerate(presc.get(sid, [])):
        st, sp = _hrs(m["start"], t0), _hrs(m["stop"], t0)
        facts.append(_mkfact(f"med.{i}", f"Medication — {m['drug']} {m['dose']} (start {m['start']}, stop {m['stop']})",
                             m["drug"], "medication", st, valid_end=(sp if sp and sp < tq else None)))
    for i, nt in enumerate(notes.get(sid, [])):
        facts.append(_mkfact(f"note.{i}", f"[NOTE {nt['note_type']} {str(nt['charttime'])[:10]}] {nt['text']}",
                             "note", "note", _hrs(nt["charttime"], t0)))
    return sorted([f for f in facts if f.arrival_time <= tq], key=lambda f: f.arrival_time)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--benchmark", default="annotations/benchmark_100.json")
    ap.add_argument("--pool", type=int, default=160)
    ap.add_argument("--min-visits", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)  # per-thread backends -> vLLM batches the answer() calls
    ap.add_argument("--limit", type=int, default=0)     # >0: cap number of tasks (smoke test the threading)
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text())
    be = make_backend(cfg); ntok = be.ntok
    reg = GuidelineRegistry(sorted(set(FULL.values())))
    modtext = {s: reg.module_text(FULL[s]) for s in SM.SPECIALTIES}
    union_text = "\n\n".join(sorted(set(modtext.values())))

    bench = json.loads((REPO / args.benchmark).read_text())["benchmark"]
    by_pt = defaultdict(list)
    for m in bench:
        by_pt[m["patient_id"]].append(m)
    want = set(by_pt)

    import mimic_loader as M
    from mimic_longhorizon import subject_facts
    from pipeline.cohort_cache import get_cohort
    items = M.labitems()
    ids, lab, first_admit = get_cohort(args.pool, args.min_visits)
    cohort = [(sid, subject_facts(sid, lab, items, first_admit)) for sid in ids if sid in want]
    presc = load_prescriptions([s for s, _ in cohort], first_admit); notes = load_notes([s for s, _ in cohort])

    _tls = threading.local()

    def get_be():
        if not hasattr(_tls, "be"):
            _tls.be = make_backend(cfg)   # own OpenAI client + own .last -> thread-safe cost accounting
        return _tls.be

    # Phase 1 (CPU only): build each patient's memory views P, then flatten to (P, q, system) tasks.
    rec = {"natural": {s: {"c": 0, "n": 0, "cross_c": 0, "cross_n": 0, "cost": _zero()} for s in EXP2_SYS}}
    tasks = []
    for sid, labfacts in cohort:
        if not labfacts:
            continue
        tq = max(f.arrival_time for f in labfacts) + 1.0
        t0 = pd.Timestamp(first_admit[sid])
        ext = full_record(sid, labfacts, presc, notes, t0, tq)
        P = {"ext": ext, "curated": SM.central_curated(ext, tq), "mems": SM.build_specialist_memories(ext, tq),
             "active": SM.route(ext, tq), "mod": modtext, "union_text": union_text}
        for m in by_pt[sid]:
            rs = [s for s in m.get("required_specialties", []) if s in SM.SPECIALTIES] or ["nephrology"]
            q = {"stem": m["question"], "options": m["options"], "gold_idx": m["gold_index"],
                 "kind": "cross" if m.get("cross_specialty") else "local", "specialty": rs[0]}
            for s in EXP2_SYS:
                tasks.append((sid, P, q, s))
    if args.limit:
        tasks = tasks[:args.limit]
    npat = len({sid for sid, lf in cohort if lf})

    # Phase 2 (server, parallel): answer() per (MCQ, system) on a thread-local backend; tally in main thread.
    def run_task(t):
        sid, P, q, s = t
        be_t = get_be()
        pred, cost = answer(be_t, SYSTEMS[s], P, q, "natural", be_t.ntok)
        return sid, s, q["kind"], int(pred == q["gold_idx"]), cost

    done = 0; items = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_task, t) for t in tasks]
        for fut in as_completed(futs):
            sid, s, kind, ok, cost = fut.result()
            items.append({"pid": sid, "system": s, "kind": kind, "ok": ok})
            d = rec["natural"][s]
            _add(d["cost"], cost); d["n"] += 1; d["c"] += ok
            if kind == "cross":
                d["cross_n"] += 1; d["cross_c"] += ok
            done += 1
            if done % 300 == 0:
                print(f"  {done}/{len(tasks)} tasks done", flush=True)

    out = {"n_patients": npat, "n_mcqs": sum(len(v) for v in by_pt.values()), "systems": {}}
    for s in EXP2_SYS:
        d = rec["natural"][s]; c = d["cost"]
        out["systems"][s] = {"accuracy": round(d["c"] / max(d["n"], 1), 3),
                             "cross_accuracy": round(d["cross_c"] / max(d["cross_n"], 1), 3),
                             "in_tok_pt": round(c["in"] / max(npat, 1)),
                             "module_tok_pt": round(c["mod_in"] / max(npat, 1)),
                             "ctx_tok_amortized_pt": round((c["in"] - c["mod_in"]) / max(npat, 1)),
                             "calls_pt": round(c["calls"] / max(npat, 1), 1)}
    ensure_runtime_dirs()
    (GENERATED_RESULTS_DIR / "exp2_results.json").write_text(json.dumps(out, indent=2))
    (GENERATED_RESULTS_DIR / "exp2_items.json").write_text(json.dumps(items))   # per-item for cluster-bootstrap CI
    print(json.dumps(out, indent=2))
    print("\naccuracy(overall|cross): " + " | ".join(f"{s.split('-')[0]}={out['systems'][s]['accuracy']}/{out['systems'][s]['cross_accuracy']}" for s in EXP2_SYS))


if __name__ == "__main__":
    raise SystemExit(main())
