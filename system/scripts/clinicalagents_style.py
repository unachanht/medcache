"""ClinicalAgents-style DualMemory (paper-spec REIMPLEMENTATION — the official repo has only a README, so this is
NOT a reproduction). Faithful to the paper's design on OUR benchmark/backbone/atoms/MCQ contract:
  - Working Memory: a single SHARED pool of all the patient's (validity-curated) facts (NOT specialty-partitioned).
  - Experience Memory: the same guideline knowledge + top-k similar PATIENT-DISJOINT historical cases (69 held-out
    MIMIC patients, never in the benchmark).
  - Perceive -> Hypothesize -> Verify -> Update loop with bounded backtracking (active re-examination when the
    draft flags missing evidence).
Answers: does centralized shared memory + active search beat our specialty-partition + active-team union?
Reports accuracy by category + cost (agent calls, tokens, latency). Run with MEDCACHE_EXPAND_K=1 for the K=10 world.
"""
from __future__ import annotations

import glob
import json
import sys
import time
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
from pipeline.real_notes import load_notes  # noqa: E402
from annotate_prepare import load_prescriptions  # noqa: E402
from scripts.mas_factorial_e2e import _opts, _parse, COORD_BUDGET  # noqa: E402
from scripts.exp2_run import full_record  # noqa: E402
from build_mcq import FULL  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

MAX_BACKTRACK = 1   # bounded active-search rounds


def atom_owners(text):
    t = text.lower(); s = set()
    for keys, sp in SM.OWNERSHIP:
        if any(k in t for k in keys):
            s.update(sp)
    return s


def main():
    import yaml, threading, os as _osc
    cfg = yaml.safe_load((REPO / _osc.environ.get("MEDCACHE_CONFIG", "configs/reproduction_qwen.yaml")).read_text())
    make_backend(cfg)  # validate server
    reg = GuidelineRegistry(sorted(set(FULL.values())))
    modtext = {s: reg.module_text(FULL[s]) for s in SM.SPECIALTIES}

    atom_text = {}
    for f in glob.glob(str(REPO / "annotations/gen/patient_*.generated.json")):
        d = json.loads(Path(f).read_text()); atom_text[d["patient_id"]] = {a["id"]: a["text"] for a in d["atoms"]}
    import os as _os
    bench = json.loads((REPO / _os.environ.get("MEDCACHE_BENCHMARK", "annotations/benchmark_100.json")).read_text())["benchmark"]
    if _os.environ.get("MEDCACHE_CROSS_ONLY") == "1":
        bench = [m for m in bench if m.get("cross_specialty")]
    if int(_os.environ.get("MEDCACHE_LIMIT", "0")):
        bench = bench[:int(_os.environ["MEDCACHE_LIMIT"])]
    want = {m["patient_id"] for m in bench}

    import mimic_loader as M
    from mimic_longhorizon import subject_facts
    from pipeline.cohort_cache import get_cohort
    items = M.labitems(); ids, lab, first_admit = get_cohort(int(_os.environ.get("MEDCACHE_POOL", "160")), 8)
    coh = [(s, subject_facts(s, lab, items, first_admit)) for s in ids]
    presc = load_prescriptions([s for s, _ in coh], first_admit); notes = load_notes([s for s, _ in coh])

    def working_mem(sid, lf):
        tq = max(f.arrival_time for f in lf) + 1.0
        t0 = pd.Timestamp(first_admit[sid])
        return SM.central_curated(full_record(sid, lf, presc, notes, t0, tq), tq)

    WM, CASES, case_ids = {}, [], []
    for sid, lf in coh:
        if not lf:
            continue
        cur = working_mem(sid, lf)
        if sid in want:
            WM[sid] = cur
        else:                                          # patient-disjoint historical case DB (Experience Memory)
            CASES.append(SM.render(cur)[:1500]); case_ids.append(sid)
    print(f"[dualmem] benchmark patients={len(WM)} | historical case DB={len(CASES)} (disjoint)", flush=True)
    case_bm = BM25Okapi([c.lower().split() for c in CASES])

    def experience(query, reqspecs):
        sc = case_bm.get_scores(query.lower().split())
        top = sorted(range(len(CASES)), key=lambda i: -sc[i])[:2]
        cases = "\n---\n".join(CASES[i][:600] for i in top)
        gl = "\n\n".join(modtext[s] for s in reqspecs if s in modtext)
        return gl, cases

    _tls = threading.local()

    def be():
        if not hasattr(_tls, "b"):
            _tls.b = make_backend(cfg)
        return _tls.b

    def run(m):
        sid = m["patient_id"]
        if sid not in WM:
            return None
        b = be()
        wm = SM.render(WM[sid])
        reqs = [s for s in m.get("required_specialties", []) if s in SM.SPECIALTIES] or ["nephrology"]
        gl, cases = experience(m["question"], reqs)
        opts = _opts({"options": m["options"]})
        ctx = (f"WORKING MEMORY (shared patient facts):\n{wm}\n\nGUIDELINE KNOWLEDGE:\n{gl}\n\n"
               f"SIMILAR PAST CASES (experience):\n{cases}\n\nQUESTION: {m['question']}\n{opts}")
        calls = tin = tout = 0; t0 = time.perf_counter()
        # Perceive + Hypothesize + flag missing evidence
        p1 = (ctx + "\n\nStep 1 (Hypothesize): state your leading answer and the specific evidence it rests on. "
              "If any needed evidence is missing from working memory, list it.\nFormat:\nHYPOTHESIS: <A|B|C|D>\n"
              "EVIDENCE: <key values>\nMISSING: <concepts or none>")
        r1, _ = b.client.chat("", p1, max_tokens=COORD_BUDGET); calls += 1
        u = b.client.last; tin += u.get("prompt_tokens") or 0; tout += u.get("completion_tokens") or 0
        # Verify -> Update (bounded active re-examination / backtracking)
        p2 = (ctx + f"\n\nYour draft:\n{r1[-600:]}\n\nStep 2 (Verify & Update): re-examine the working memory and "
              "guideline; confirm the evidence actually supports the answer, and REVISE if it does not (backtrack). "
              "Then give the final choice. End with 'ANSWER: <A|B|C|D>'.")
        r2, _ = b.client.chat("", p2, max_tokens=COORD_BUDGET); calls += 1
        u = b.client.last; tin += u.get("prompt_tokens") or 0; tout += u.get("completion_tokens") or 0
        pred = _parse(r2)
        lat = time.perf_counter() - t0
        # categorize
        opa = [o for a in m.get("supporting_atom_ids", []) for o in atom_owners(atom_text.get(sid, {}).get(a, ""))]
        req0 = reqs[0]; owners = set(opa)
        kind = "cross" if m.get("cross_specialty") else "retr"
        sub = "same" if (not m.get("cross_specialty") and req0 in owners) else \
              ("cross_cov" if (not m.get("cross_specialty") and owners and req0 not in owners) else kind)
        return {"pid": sid, "kind": kind, "sub": sub, "ok": int(pred == m["gold_index"]), "calls": calls,
                "tin": tin, "tout": tout, "lat": lat}

    rows = []
    with ThreadPoolExecutor(max_workers=int(_os.environ.get("MEDCACHE_WORKERS", "6"))) as ex:
        for fut in as_completed([ex.submit(run, m) for m in bench]):
            r = fut.result()
            if r:
                rows.append(r)
    n = len(rows)

    def acc(sel):
        xs = [r for r in rows if sel(r)]
        return (sum(x["ok"] for x in xs) / len(xs), len(xs)) if xs else (0.0, 0)
    ov = sum(r["ok"] for r in rows) / n
    retr = acc(lambda r: r["kind"] == "retr"); cross = acc(lambda r: r["kind"] == "cross")
    same = acc(lambda r: r["sub"] == "same"); ccov = acc(lambda r: r["sub"] == "cross_cov")
    print(f"\nClinicalAgents-style DualMemory (paper-spec reimpl) | n={n} MCQs (K={len(SM.SPECIALTIES)})")
    print(f"  overall      {ov:.3f}")
    print(f"  retrieval    {retr[0]:.3f} (n={retr[1]})   cross {cross[0]:.3f} (n={cross[1]})")
    print(f"  same-owner   {same[0]:.3f} (n={same[1]})   cross-covered {ccov[0]:.3f} (n={ccov[1]})")
    print(f"  cost: {sum(r['calls'] for r in rows)/n:.1f} calls | in {sum(r['tin'] for r in rows)//n} tok | "
          f"out {sum(r['tout'] for r in rows)//n} tok | {sum(r['lat'] for r in rows)/n:.1f}s/MCQ")
    out = {"n": n, "overall": ov, "retrieval": retr[0], "cross": cross[0], "same_owner": same[0],
           "cross_covered": ccov[0], "calls_per_mcq": sum(r["calls"] for r in rows) / n,
           "in_tok_per_mcq": sum(r["tin"] for r in rows) // n, "out_tok_per_mcq": sum(r["tout"] for r in rows) // n,
           "s_per_mcq": sum(r["lat"] for r in rows) / n}
    _sfx = _os.environ.get("MEDCACHE_OUT_SUFFIX", "")
    ensure_runtime_dirs()
    (GENERATED_RESULTS_DIR / f"clinicalagents_style_results{_sfx}.json").write_text(json.dumps(out, indent=1))
    (GENERATED_RESULTS_DIR / f"clinicalagents_style_items{_sfx}.json").write_text(
        json.dumps([{"pid": r["pid"], "kind": r["kind"], "sub": r["sub"], "ok": r["ok"]} for r in rows]))


if __name__ == "__main__":
    raise SystemExit(main())
