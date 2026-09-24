"""Med-SRAF-style (no UMLS) — a routing-substituted adaptation (NOT a reproduction: UMLS is license-gated and
unavailable here, so the UMLS semantic router is replaced by an LLM query->dimension router). Faithful to the
Med-SRAF design otherwise: SEMANTIC ROUTING decides which dimensions to consult FROM THE QUERY, each dimension
agent retrieves separately from its own memory, and a FusionAgent resolves cross-evidence conflicts. Same patient
atoms + guidelines + backbone + MCQ contract as every other system.

The load-bearing contrast: Med-SRAF routes from QUERY semantics; Ours activates specialties from the full PATIENT
STATE and gates to the evidence-owner. Our cross-covered result (query/requesting specialty != fact owner) is the
stress test for whether query-only routing suffices. Run with MEDCACHE_EXPAND_K=1 for K=10.
"""
from __future__ import annotations

import glob
import json
import re
import sys
import time
from collections import Counter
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
from scripts.mas_factorial_e2e import _opts, _parse  # noqa: E402
from scripts.exp2_run import full_record  # noqa: E402
from build_mcq import FULL  # noqa: E402


def atom_owners(text):
    t = text.lower(); s = set()
    for keys, sp in SM.OWNERSHIP:
        if any(k in t for k in keys):
            s.update(sp)
    return s


def main():
    import yaml, threading, os as _osc
    cfg = yaml.safe_load((REPO / _osc.environ.get("MEDCACHE_CONFIG", "configs/reproduction_qwen.yaml")).read_text())
    be0 = make_backend(cfg); ntok = be0.ntok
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
    cohort = {s: subject_facts(s, lab, items, first_admit) for s in ids if s in want}
    presc = load_prescriptions(list(cohort), first_admit); notes = load_notes(list(cohort))
    MEM = {}
    for sid, lf in cohort.items():
        if not lf:
            continue
        tq = max(f.arrival_time for f in lf) + 1.0
        t0 = pd.Timestamp(first_admit[sid])
        MEM[sid] = SM.build_specialist_memories(full_record(sid, lf, presc, notes, t0, tq), tq)

    _tls = threading.local()

    def be():
        if not hasattr(_tls, "b"):
            _tls.b = make_backend(cfg)
        return _tls.b

    def run(m):
        sid = m["patient_id"]
        if sid not in MEM:
            return None
        b = be(); mems = MEM[sid]
        opts = _opts({"options": m["options"]})
        calls = tin = tout = 0; t0 = time.perf_counter()

        def ask(system, msg, mx=700):
            nonlocal calls, tin, tout
            text, _ = b.client.chat(system, msg, max_tokens=mx); calls += 1
            u = b.client.last; tin += u.get("prompt_tokens") or 0; tout += u.get("completion_tokens") or 0
            return text or ""

        # 1. SEMANTIC ROUTING from the QUERY (UMLS-substituted by an LLM router)
        rt0 = time.perf_counter()
        rr = ask("You route a clinical query to the relevant knowledge dimensions.",
                 f"Question: {m['question']}\nWhich 2-3 medical specialty dimensions are semantically relevant to "
                 f"answer it? Choose from: {', '.join(SM.SPECIALTIES)}. Reply only 'DIMENSIONS: s1; s2; s3'.", 40)
        route_lat = time.perf_counter() - rt0
        rr = rr.split("DIMENSIONS:")[-1]
        dims = [p.strip().lower() for p in re.split(r"[;,\n]", rr) if p.strip()]
        dims = [s for s in SM.SPECIALTIES if any(s in p or p in s for p in dims)][:3] or [SM.SPECIALTIES[0]]

        # 2. per-dimension retrieval agents (each reads only its own dimension memory)
        views = []
        for d in dims:
            pool = mems.get(d, [])
            ctx, _ = SM.relevance_rank(pool, m["question"], 800, ntok) if pool else ("", 0)
            v = ask(f"You are the {d} dimension agent.", f"{d.upper()} EVIDENCE:\n{ctx}\n\nGUIDELINE:\n"
                    f"{modtext.get(d, '')}\n\nQuestion: {m['question']}\n{opts}\nGive the {d} view of the evidence "
                    "and your option; end with 'ANSWER: <A|B|C|D>'.", 800)
            views.append(f"[{d}] {v[-500:]}")

        # 3. FusionAgent — resolve cross-dimension conflicts
        fus = ask("You are the FusionAgent that reconciles evidence from multiple dimension agents and resolves "
                  "conflicts.", "Dimension agent reports:\n" + "\n".join(views) + f"\n\nQuestion: {m['question']}\n"
                  f"{opts}\nReconcile conflicting evidence across dimensions and choose the best option; end with "
                  "'ANSWER: <A|B|C|D>'.", 1500)
        pred = _parse(fus)

        lat = time.perf_counter() - t0
        opa = [o for a in m.get("supporting_atom_ids", []) for o in atom_owners(atom_text.get(sid, {}).get(a, ""))]
        req0 = ([s for s in m.get("required_specialties", []) if s in SM.SPECIALTIES] or ["nephrology"])[0]
        owners = set(opa); kind = "cross" if m.get("cross_specialty") else "retr"
        sub = "same" if (kind == "retr" and req0 in owners) else \
              ("cross_cov" if (kind == "retr" and owners and req0 not in owners) else kind)
        return {"pid": sid, "kind": kind, "sub": sub, "ok": int(pred == m["gold_index"]), "calls": calls,
                "tin": tin, "tout": tout, "lat": lat, "route_lat": route_lat, "ndims": len(dims)}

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
    print(f"\nMed-SRAF-style (no UMLS; LLM query->dimension routing) | n={n} MCQs (K={len(SM.SPECIALTIES)})")
    print(f"  overall      {ov:.3f}")
    print(f"  retrieval    {acc(lambda r: r['kind']=='retr')[0]:.3f}   cross {acc(lambda r: r['kind']=='cross')[0]:.3f}")
    print(f"  same-owner   {acc(lambda r: r['sub']=='same')[0]:.3f}   cross-covered {acc(lambda r: r['sub']=='cross_cov')[0]:.3f}")
    print(f"  mean dims routed: {sum(r['ndims'] for r in rows)/n:.1f}")
    print(f"  cost: {sum(r['calls'] for r in rows)/n:.1f} calls | in {sum(r['tin'] for r in rows)//n} tok | "
          f"out {sum(r['tout'] for r in rows)//n} tok | {sum(r['lat'] for r in rows)/n:.1f}s/MCQ")
    out = {"n": n, "overall": ov, "retrieval": acc(lambda r: r["kind"]=="retr")[0],
           "cross": acc(lambda r: r["kind"]=="cross")[0], "same_owner": acc(lambda r: r["sub"]=="same")[0],
           "cross_covered": acc(lambda r: r["sub"]=="cross_cov")[0], "calls_per_mcq": sum(r["calls"] for r in rows)/n,
           "in_tok_per_mcq": sum(r["tin"] for r in rows)//n, "s_per_mcq": sum(r["lat"] for r in rows)/n}
    _sfx = _os.environ.get("MEDCACHE_OUT_SUFFIX", "")
    ensure_runtime_dirs()
    (GENERATED_RESULTS_DIR / f"med_sraf_style_results{_sfx}.json").write_text(json.dumps(out, indent=1))
    (GENERATED_RESULTS_DIR / f"med_sraf_style_items{_sfx}.json").write_text(
        json.dumps([{"pid": r["pid"], "kind": r["kind"], "sub": r["sub"], "ok": r["ok"]} for r in rows]))


if __name__ == "__main__":
    raise SystemExit(main())
