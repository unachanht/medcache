"""MedCache component ablation + multi-seed CI on the 188-MCQ set.

Ablations (toggle ONE component off the full pipeline):
  Full            gate -> {req+owner} curated lean union -> reader (local); active-set specialists+coordinator (cross)
  -validity       specialty memories keep ALL historical values (no supersession) [MEDCACHE_RAW_PARTITIONS]
  -ownership      no specialty partitioning: one central curated pool + guidelines, single reader (== KnowledgeUnion)
  -gate           replace learned gate with requesting-specialty-only selection (local); cross unchanged
  -coordination   cross answered by a single reader over the active union (no specialists, no coordinator)

Path selection: as in main_table_gated.py, the gate decides from the question text whether a question takes the
single-reader or the multi-specialist path (MEDCACHE_PATH_SELECT=label restores label-given paths). The -gate
ablation removes owner selection only; the path decision stays.

Multi-seed: Full is re-run over --seeds (gate 5-fold CV shuffle differs per seed) -> mean +/- sd + per-item CI.

Run: MEDCACHE_EXPAND_K=1 EMBED_GPU=<free> python scripts/ablation_multiseed.py \
       --config configs/unified_qwen36_vllm.yaml --workers 10 --seeds 0,1,2
"""
from __future__ import annotations
import argparse, glob, json, os, random, sys, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
import torch
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments"))
from repro_paths import GENERATED_RESULTS_DIR, ensure_runtime_dirs
from pipeline.expert_executor import make_backend
from pipeline.guideline_registry import GuidelineRegistry
from pipeline import specialist_memory as SM
from pipeline.real_notes import load_notes
from annotate_prepare import load_prescriptions
from scripts.mas_factorial_e2e import answer, SYSTEMS, _call, _ctx, _mcq, _decomp, _parse, _zero, _add, COORD_BUDGET, NAT_FULL_CAP, DIRECT_BUDGET
from scripts.exp2_run import full_record
from build_mcq import FULL

PATH_SELECT = os.environ.get("MEDCACHE_PATH_SELECT", "gate").strip().lower()   # gate: inferred | label: given
if PATH_SELECT not in ("gate", "label"):
    raise ValueError(f"MEDCACHE_PATH_SELECT must be gate or label; got {PATH_SELECT!r}")
PATH_TAU = float(os.environ.get("MEDCACHE_PATH_TAU", "0.5"))

ABLATIONS = ["Full", "-validity", "-ownership", "-gate", "-coordination"]


def lean_local(be, P, q, ntok, use_gate, mems_key):
    """Lean reader over the union of {requesting (+gate owner)} specialty partitions + requesting guideline."""
    req = q["specialty"]
    keep = {req, q.get("gate_owner", req)} if use_gate else {req}
    seen, pool = set(), []
    for s in sorted(keep):
        for f in P[mems_key].get(s, []):
            if id(f) not in seen:
                seen.add(id(f)); pool.append(f)
    text, c = _call(be, P["mod"].get(req, ""), _mcq(_ctx(pool, q, "natural", ntok), q), DIRECT_BUDGET, ntok)
    return _parse(text), c


def cross_single(be, P, q, ntok, mems_key):
    """No coordination: single reader over the ACTIVE union (matched reasoning budget)."""
    seen, pool = set(), []
    for s in sorted(P["active"]):
        for f in P[mems_key].get(s, []):
            if id(f) not in seen:
                seen.add(id(f)); pool.append(f)
    ctx = _ctx(pool, q, "natural", ntok, cap=NAT_FULL_CAP)
    text, c = _call(be, P["union_text"], _decomp(ctx, q), COORD_BUDGET, ntok)
    return _parse(text), c


def answer_abl(be, abl, P, q, ntok):
    mems_key = "mems_raw" if abl == "-validity" else "mems"
    if abl == "-ownership":                                    # single central pool, no routing (== KnowledgeUnion)
        return answer(be, SYSTEMS["Central-KnowledgeUnion"], P, q, "natural", ntok) if q["kind"] == "cross" \
            else answer(be, SYSTEMS["Central-KnowledgeUnion"], P, q, "natural", ntok)
    if q.get("path", q["kind"]) == "local":                    # path: decided by the gate; kind: benchmark label
        pred, c = lean_local(be, P, q, ntok, use_gate=(abl != "-gate"), mems_key=mems_key)
        return pred, c
    # cross
    if abl == "-coordination":
        return cross_single(be, P, q, ntok, mems_key)
    # Full / -validity / -gate: active-set specialists + coordinator (over the chosen memory)
    Praw = dict(P); Praw["mems"] = P[mems_key]                 # coordinator reads P["mems"]; swap for -validity
    return answer(be, SYSTEMS["Ours-Union-Routed"], Praw, dict(q, kind="cross"), "natural", ntok)   # gate-decided path


def build_cohort(cfg, args):
    be = make_backend(cfg); ntok = be.ntok
    reg = GuidelineRegistry(sorted(set(FULL.values())))
    modtext = {s: reg.module_text(FULL[s]) for s in SM.SPECIALTIES}
    union_text = "\n\n".join(sorted(set(modtext.values())))
    atom_text = {}
    for f in glob.glob(str(REPO / "annotations/gen/patient_*.generated.json")):
        d = json.loads(Path(f).read_text()); atom_text[d["patient_id"]] = {a["id"]: a["text"] for a in d["atoms"]}
    bench = json.loads((REPO / args.benchmark).read_text())["benchmark"]
    by_pt = defaultdict(list)
    for m in bench:
        by_pt[m["patient_id"]].append(m)
    import mimic_loader as M
    from mimic_longhorizon import subject_facts
    from pipeline.cohort_cache import get_cohort
    items = M.labitems(); ids, lab, fa = get_cohort(args.pool, args.min_visits)
    cohort = [(sid, subject_facts(sid, lab, items, fa)) for sid in ids if sid in by_pt]
    presc = load_prescriptions([s for s, _ in cohort], fa); notes = load_notes([s for s, _ in cohort])
    P_by = {}
    for sid, lf in cohort:
        if not lf:
            continue
        tq = max(f.arrival_time for f in lf) + 1.0
        ext = full_record(sid, lf, presc, notes, pd.Timestamp(fa[sid]), tq)
        os.environ.pop("MEDCACHE_RAW_PARTITIONS", None)
        mems = SM.build_specialist_memories(ext, tq)
        os.environ["MEDCACHE_RAW_PARTITIONS"] = "1"
        mems_raw = SM.build_specialist_memories(ext, tq)
        os.environ.pop("MEDCACHE_RAW_PARTITIONS", None)
        P_by[sid] = {"ext": ext, "curated": SM.central_curated(ext, tq), "mems": mems, "mems_raw": mems_raw,
                     "active": SM.route(ext, tq), "mod": modtext, "union_text": union_text}
    # MCQ list + retrieval-owner labels for the gate
    def atom_owners(text):
        t = (text or "").lower(); s = set()
        for keys, sp in SM.OWNERSHIP:
            if any(k in t for k in keys):
                s.update(sp)
        return s
    import glob as _glob, re as _re
    from collections import defaultdict as _dd
    _atoms = {}
    for _gf in _glob.glob(str(REPO / "annotations/gen/patient_*.generated.json")):
        _gd = json.loads(Path(_gf).read_text())
        _atoms[_gd["patient_id"]] = {a["id"]: a for a in _gd["atoms"]}

    def _conc(a):
        m = _re.search(r"—\s*([^:]+?)\s*:", a["text"])
        return (m.group(1).strip().lower() if m else a["text"][:40].lower())

    def _cat3(m):
        """cross-specialty takes precedence; cross-time = >=2 values of one concept at different times."""
        if m.get("cross_specialty"):
            return "cross_spec"
        A = _atoms.get(m["patient_id"], {}); byc = _dd(set)
        for aid in m.get("supporting_atom_ids", []):
            a = A.get(aid)
            if a:
                byc[_conc(a)].add(a.get("time"))
        return "cross_time" if any(len(t) >= 2 for t in byc.values()) else "retrieval"

    QS, retr = [], []
    for sid in P_by:
        for m in by_pt[sid]:
            rs = [s for s in m.get("required_specialties", []) if s in SM.SPECIALTIES] or ["nephrology"]
            q = {"stem": m["question"], "options": m["options"], "gold_idx": m["gold_index"],
                 "kind": "cross" if m.get("cross_specialty") else "local", "specialty": rs[0],
                 "cat3": _cat3(m)}
            q["needs"] = rs if q["kind"] == "cross" else [rs[0]]   # path-head training target (other folds only)
            if q["kind"] == "local":
                if m.get("owner") in SM.SPECIALTIES:      # clean routing_bench item: explicit annotation-free owner label
                    q["primary"] = m["owner"]; retr.append((sid, q))
                else:                                      # legacy benchmark format: infer owner from supporting atoms
                    opa = [o for a in m.get("supporting_atom_ids", []) for o in atom_owners(atom_text.get(sid, {}).get(a, ""))]
                    if opa:
                        q["primary"] = Counter(opa).most_common(1)[0][0]; retr.append((sid, q))
                if "primary" in q:
                    q["needs"] = [q["primary"]]
            QS.append((sid, q))
    return be, ntok, P_by, QS, retr


def fit_gate(QS, retr, seed, model_id):
    """Out-of-fold gate outputs for every question: owner (local path) and path (local vs cross)."""
    from _model import Qwen3
    from router import Embed, cross_validated_gate, patient_folds
    if not hasattr(fit_gate, "emb"):
        fit_gate.emb = Embed(Qwen3(model_id, gpu=int(os.environ.get("EMBED_GPU", "2"))))
        fit_gate.X = fit_gate.emb.batch_embed([q["stem"] for _, q in QS]).float()
    X = fit_gate.X
    SPEC = SM.SPECIALTIES; sidx = {s: i for i, s in enumerate(SPEC)}
    in_retr = {id(q) for _, q in retr}
    owner_labels = [sidx[q["primary"]] if id(q) in in_retr else None for _, q in QS]
    targets = torch.zeros(len(QS), len(SPEC))
    for i, (_, q) in enumerate(QS):
        for spec in q["needs"]:
            targets[i, sidx[spec]] = 1.0
    folds = patient_folds([sid for sid, _ in retr], [sid for sid, _ in QS], seed=seed)
    G = cross_validated_gate(X, [sid for sid, _ in QS], owner_labels, targets, folds, PATH_TAU)
    for i, (_, q) in enumerate(QS):
        if G["owner"][i] is not None:
            q["gate_owner"] = SPEC[G["owner"][i]]
        q["path"] = G["path"][i] if PATH_SELECT == "gate" else q["kind"]
    agree = sum(int(q["kind"] == G["path"][i]) for i, (_, q) in enumerate(QS))
    print(f"[gate] seed {seed}: path selector (tau={PATH_TAU}) agrees with the task label on {agree}/{len(QS)} "
          f"questions; paths used: {PATH_SELECT}", flush=True)


def run_system(be_factory, P_by, QS, abl, workers):
    _tls = threading.local()
    def be_t():
        if not hasattr(_tls, "b"):
            _tls.b = be_factory()
        return _tls.b
    rec = {"overall": [0, 0], "retr": [0, 0], "cross": [0, 0]}; items = []
    def run(t):
        sid, q = t; pred, _c = answer_abl(be_t(), abl, P_by[sid], q, be_t().ntok)
        return sid, q, int(pred == q["gold_idx"])
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(run, t) for t in QS]):
            sid, q, ok = fut.result()
            for b in ("overall", "cross" if q["kind"] == "cross" else "retr"):
                rec[b][0] += 1; rec[b][1] += ok
            items.append({"pid": sid, "kind": q["kind"], "cat3": q["cat3"], "ok": ok})
    a = lambda b: rec[b][1] / rec[b][0] if rec[b][0] else float("nan")
    return {"overall": round(a("overall"), 3), "retr": round(a("retr"), 3), "cross": round(a("cross"), 3)}, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--benchmark", default="annotations/benchmark.json")
    ap.add_argument("--pool", type=int, default=160); ap.add_argument("--min-visits", type=int, default=8)
    ap.add_argument("--workers", type=int, default=10); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--mode", default="both", choices=["both", "ablation", "multiseed"])
    ap.add_argument("--out-suffix", default="")
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text())
    embed_model = os.environ.get("MEDCACHE_EMBED_MODEL", cfg["model"]["id"])
    be, ntok, P_by, QS, retr = build_cohort(cfg, args)
    def be_factory():
        b = make_backend(cfg); return b
    seeds = [int(s) for s in args.seeds.split(",")]
    OUT = {"ablation": {}, "multiseed": {}}
    ALL_ITEMS = {}

    if args.mode in ("both", "ablation"):
        fit_gate(QS, retr, seeds[0], embed_model)
        print(f"=== ablation @ seed {seeds[0]} ===", flush=True)
        for abl in ABLATIONS:
            t0 = time.perf_counter()
            res, items = run_system(be_factory, P_by, QS, abl, args.workers)
            OUT["ablation"][abl] = res; ALL_ITEMS[f"{abl}@{seeds[0]}"] = items
            print("%-14s overall %.3f  retr %.3f  cross %.3f  (%ds)" % (abl, res["overall"], res["retr"], res["cross"], time.perf_counter()-t0), flush=True)

    if args.mode in ("both", "multiseed"):
        print("\n=== multi-seed (Full) ===", flush=True)
        OUT["multiseed"]["Full"] = {}
        for sd in seeds:
            fit_gate(QS, retr, sd, embed_model)
            res, items = run_system(be_factory, P_by, QS, "Full", args.workers)
            OUT["multiseed"]["Full"][f"seed{sd}"] = res; ALL_ITEMS[f"Full@{sd}"] = items
            print("seed %d: overall %.3f  retr %.3f  cross %.3f" % (sd, res["overall"], res["retr"], res["cross"]), flush=True)
        import statistics as st
        ov = [OUT["multiseed"]["Full"][f"seed{s}"]["overall"] for s in seeds]
        OUT["multiseed"]["Full"]["mean"] = round(st.mean(ov), 3)
        OUT["multiseed"]["Full"]["sd"] = round(st.pstdev(ov), 4)
        print("Full overall: mean %.3f  sd %.4f  (seeds %s)" % (st.mean(ov), st.pstdev(ov), ov))

    sfx = args.out_suffix
    ensure_runtime_dirs()
    (GENERATED_RESULTS_DIR / f"ablation_multiseed_results{sfx}.json").write_text(json.dumps(OUT, indent=1))
    (GENERATED_RESULTS_DIR / f"ablation_multiseed_items{sfx}.json").write_text(json.dumps(ALL_ITEMS))
    print(f"\nsaved -> {GENERATED_RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
