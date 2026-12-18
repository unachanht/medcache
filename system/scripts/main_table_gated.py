"""THE MAIN TABLE with the learned gate as a first-class system, run on the SAME 188 MCQs as every baseline
with ONE shared ledger (accuracy / tokens / calls / latency / GPU-seconds). Fixes the "final system isn't in the
main table" blocker: previously the 0.938 gate lived only in a 128-Q retrieval selector ablation, and the main
table's Ours row was Active-Union-Routed with cross stitched as a constant.

Ours (the frozen method):
  path       -> the gate scores every specialty from the question text; more than one score >= tau sends the
               question to the multi-specialist path, otherwise to the single-reader path. The benchmark's
               cross_specialty label is NOT read at test time (it is a training label for the other folds and
               the key for per-type reporting). MEDCACHE_PATH_SELECT=label restores label-given paths.
  local      -> learned gate predicts owner -> lean {requesting + gate_owner} memory union -> ONE reader
  cross      -> active-set routing -> specialist assessments -> coordinator  (== Ours-Union-Routed cross;
               the cross path is selector-independent, but here it is ACTUALLY RUN per system, not a constant)

All EXP2 baselines run through the identical answer() ledger. Reports overall / retrieval / cross / same-owner /
cross-owner accuracy + input(computed-prefill) tokens + calls; a single-threaded --latency-n probe adds
p50/p95 total latency + GPU-seconds. Per-item output for cluster-bootstrap CI.

Run:  MEDCACHE_EXPAND_K=1 EMBED_GPU=<free> python scripts/main_table_gated.py \
        --config configs/unified_qwen36_vllm.yaml --workers 8 --latency-n 20
"""
from __future__ import annotations
import argparse, glob, json, os, sys, threading, time, statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments"))
from repro_paths import GENERATED_RESULTS_DIR, ensure_runtime_dirs
from pipeline.expert_executor import make_backend
from pipeline.guideline_registry import GuidelineRegistry
from pipeline import specialist_memory as SM
from pipeline.real_notes import load_notes
from annotate_prepare import load_prescriptions
from scripts.mas_factorial_e2e import answer, SYSTEMS, _zero, _add, _call, _ctx, _mcq, _parse
from scripts.exp2_run import full_record
from build_mcq import FULL

EXP2_SYS = ["Central-RAG-G", "Central-KnowledgeUnion", "MAS-Shared-All", "MAS-Shared-Routed",
            "MAS-Distributed-All", "Ours-Distributed-Routed", "Hybrid-Distributed-Routed",
            "Ours-Union-Routed", "MAS-Distributed-All-Union"]
A1_SYS = ["Central-MemGPT", "Central-Mem0", "Central-Zep"]                   # A1: named-memory competitors
MAIN_SYS = ["Central-Full", "Central-Curated"] + A1_SYS + EXP2_SYS + ["Ours"]
_ONLY = os.environ.get("MEDCACHE_ONLY_SYS", "Ours").strip()
if _ONLY.lower() != "all":
    selected = {s.strip() for s in _ONLY.split(",") if s.strip()}
    unknown = selected - set(MAIN_SYS)
    if not selected or unknown:
        raise ValueError(f"MEDCACHE_ONLY_SYS must be all or known system names; got {_ONLY!r}")
    MAIN_SYS = [s for s in MAIN_SYS if s in selected]
TAU = 0.5
PATH_SELECT = os.environ.get("MEDCACHE_PATH_SELECT", "gate").strip().lower()   # gate: inferred | label: given
if PATH_SELECT not in ("gate", "label"):
    raise ValueError(f"MEDCACHE_PATH_SELECT must be gate or label; got {PATH_SELECT!r}")
PATH_TAU = float(os.environ.get("MEDCACHE_PATH_TAU", TAU))


def atom_owners(text):
    t = (text or "").lower(); s = set()
    for keys, sp in SM.OWNERSHIP:
        if any(k in t for k in keys):
            s.update(sp)
    return s


def gated_local(be, P, q, ntok):
    """Frozen retrieval path: lean {requesting + gate_owner} memory union -> one 8-token reader."""
    req = q["specialty"]; keep = {req, q.get("gate_owner", req)}
    seen, pool = set(), []
    for s in sorted(keep):
        for f in P["mems"].get(s, []):
            if id(f) not in seen:
                seen.add(id(f)); pool.append(f)
    from scripts.mas_factorial_e2e import DIRECT_BUDGET
    text, c = _call(be, P["mod"].get(req, ""), _mcq(_ctx(pool, q, "natural", ntok), q), DIRECT_BUDGET, ntok)
    return _parse(text), c


def answer_sys(be, sname, P, q, ntok):
    if sname == "Ours":
        if q.get("path", q["kind"]) == "local":      # path: decided by the gate; kind: benchmark label (reporting)
            return gated_local(be, P, q, ntok)
        # cross: active-set coordinator; answer() branches on q["kind"], so hand it the gate's decision
        return answer(be, SYSTEMS["Ours-Union-Routed"], P, dict(q, kind="cross"), "natural", ntok)
    return answer(be, SYSTEMS[sname], P, q, "natural", ntok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--benchmark", default="annotations/benchmark.json")
    ap.add_argument("--pool", type=int, default=160); ap.add_argument("--min-visits", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--latency-n", type=int, default=0)
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text())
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
    want = set(by_pt)

    import mimic_loader as M
    from mimic_longhorizon import subject_facts
    from pipeline.cohort_cache import get_cohort
    items = M.labitems(); ids, lab, fa = get_cohort(args.pool, args.min_visits)
    cohort = [(sid, subject_facts(sid, lab, items, fa)) for sid in ids if sid in want]
    presc = load_prescriptions([s for s, _ in cohort], fa); notes = load_notes([s for s, _ in cohort])
    P_by = {}
    for sid, lf in cohort:
        if not lf:
            continue
        tq = max(f.arrival_time for f in lf) + 1.0
        ext = full_record(sid, lf, presc, notes, pd.Timestamp(fa[sid]), tq)
        P_by[sid] = {"ext": ext, "curated": SM.central_curated(ext, tq), "mems": SM.build_specialist_memories(ext, tq),
                     "active": SM.route(ext, tq), "mod": modtext, "union_text": union_text}
    npat = len(P_by)

    # ---- build MCQ list; attach requesting/owner-category to retrieval Qs (for same/cross-owner + gate labels) ----
    retr_items = []
    QS = []                                    # (sid, q) with q carrying kind/specialty/cat/(gate_owner later)
    for sid in P_by:
        for m in by_pt[sid]:
            rs = [s for s in m.get("required_specialties", []) if s in SM.SPECIALTIES] or ["nephrology"]
            q = {"stem": m["question"], "options": m["options"], "gold_idx": m["gold_index"],
                 "kind": "cross" if m.get("cross_specialty") else "local", "specialty": rs[0], "cat": "crossq"}
            q["needs"] = rs if q["kind"] == "cross" else [rs[0]]   # path-head training target (other folds only)
            if q["kind"] == "local":
                if m.get("owner") in SM.SPECIALTIES:      # clean routing_bench item: explicit annotation-free owner label
                    q["primary"] = m["owner"]
                    q["cat"] = "cross_owner" if m.get("cross_owner") else "same"
                    q["concept"] = m.get("concept")
                    retr_items.append((sid, q))
                else:                                      # legacy benchmark format: infer owner from supporting atoms
                    opa = [o for a in m.get("supporting_atom_ids", []) for o in atom_owners(atom_text.get(sid, {}).get(a, ""))]
                    owners = set(opa)
                    if owners:
                        q["cat"] = "same" if rs[0] in owners else ("cross_owner" if owners <= P_by[sid]["active"] else "missed")
                        q["primary"] = Counter(opa).most_common(1)[0][0]
                        retr_items.append((sid, q))
                if "primary" in q:
                    q["needs"] = [q["primary"]]
            QS.append((sid, q))

    # ---- learned gate: frozen configured-backbone embeddings + 5-fold CV BY PATIENT over labelled retrieval Qs ----
    if "Ours" in MAIN_SYS:
        import torch
        from _model import Qwen3
        from router import Embed, cross_validated_gate, patient_folds
        gpu = int(os.environ.get("EMBED_GPU", "0"))
        embed_model = os.environ.get("MEDCACHE_EMBED_MODEL", cfg["model"]["id"])
        embed = Embed(Qwen3(embed_model, gpu=gpu))
        X = embed.batch_embed([q["stem"] for _, q in QS]).float()
        SPEC = SM.SPECIALTIES; sidx = {s: i for i, s in enumerate(SPEC)}
        in_retr = {id(q) for _, q in retr_items}
        owner_labels = [sidx[q["primary"]] if id(q) in in_retr else None for _, q in QS]
        targets = torch.zeros(len(QS), len(SPEC))
        for i, (_, q) in enumerate(QS):
            for spec in q["needs"]:
                targets[i, sidx[spec]] = 1.0
        folds = patient_folds([sid for sid, _ in retr_items], [sid for sid, _ in QS], seed=0)
        G = cross_validated_gate(X, [sid for sid, _ in QS], owner_labels, targets, folds, PATH_TAU)
        for i, (_, q) in enumerate(QS):
            if G["owner"][i] is not None:
                q["gate_owner"] = SPEC[G["owner"][i]]; q["gate_conf"] = G["owner_conf"][i]
            q["path"] = G["path"][i] if PATH_SELECT == "gate" else q["kind"]
        owner_ok = sum(int(q["gate_owner"] == q["primary"]) for _, q in retr_items)
        print(f"[gate] owner top-1 acc {owner_ok/len(retr_items):.3f} over {len(retr_items)} retrieval Qs "
              f"(same/cross_owner/missed = {Counter(q['cat'] for _, q in retr_items)})", flush=True)
        agree = Counter((q["kind"], G["path"][i]) for i, (_, q) in enumerate(QS))
        n_ok = agree[("local", "local")] + agree[("cross", "cross")]
        PATH_REPORT = {"mode": PATH_SELECT, "tau": PATH_TAU, "n": len(QS), "agree_with_task_label": n_ok,
                       "label_local_pred_local": agree[("local", "local")], "label_local_pred_cross": agree[("local", "cross")],
                       "label_cross_pred_cross": agree[("cross", "cross")], "label_cross_pred_local": agree[("cross", "local")]}
        print(f"[gate] path selector (tau={PATH_TAU}): agrees with the task label on {n_ok}/{len(QS)} questions; "
              f"label local -> cross {agree[('local', 'cross')]}, label cross -> local {agree[('cross', 'local')]}; "
              f"paths used for Ours: {PATH_SELECT}", flush=True)
    else:
        PATH_REPORT = None

    # ---- parallel accuracy + token/call ledger over all systems x 188 MCQs ----
    _tls = threading.local()
    def be_t():
        if not hasattr(_tls, "b"):
            _tls.b = make_backend(cfg)
        return _tls.b
    tasks = [(sid, q, s) for (sid, q) in QS for s in MAIN_SYS]
    REC = {s: {k: [0, 0] for k in ("overall", "retr", "cross", "same", "cross_owner")} | {"cost": _zero()} for s in MAIN_SYS}
    items = []
    def run(t):
        sid, q, s = t
        try:
            pred, cost = answer_sys(be_t(), s, P_by[sid], q, ntok)
            return sid, q, s, int(pred == q["gold_idx"]), cost
        except Exception as e:                       # one bad item must not kill a multi-hour run -> score 0
            print(f"[warn] {s} pid={sid} kind={q.get('kind')}: {type(e).__name__}: {e}", flush=True)
            return sid, q, s, 0, _zero()
    done = 0; t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(run, t) for t in tasks]):
            sid, q, s, ok, cost = fut.result(); r = REC[s]
            for b in ("overall", ("cross" if q["kind"] == "cross" else "retr")):
                r[b][0] += 1; r[b][1] += ok
            if q["cat"] in ("same", "cross_owner"):
                r[q["cat"]][0] += 1; r[q["cat"]][1] += ok
            _add(r["cost"], cost)
            items.append({"pid": sid, "system": s, "kind": q["kind"], "cat": q["cat"], "ok": ok,
                          "path": q.get("path", q["kind"]) if s == "Ours" else None})
            done += 1
            if done % 400 == 0:
                print(f"  {done}/{len(tasks)} ({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"accuracy pass: {len(tasks)} tasks in {time.perf_counter()-t0:.0f}s\n", flush=True)

    def a(r, b):
        return r[b][1] / r[b][0] if r[b][0] else float("nan")
    print("================ MAIN TABLE (n=188; gate is a first-class system; parse-fixed; PER-MCQ cost) ================")
    print("%-26s%8s%8s%8s%10s%11s%9s%9s%7s%8s" % ("system", "overall", "retr", "cross", "same-own", "cross-own",
                                                   "in/mcq", "out/mcq", "calls", "gpu_s"))
    TAB = {}
    for s in MAIN_SYS:
        r = REC[s]; c = r["cost"]; n = max(r["overall"][0], 1)   # per-MCQ denominator = #MCQs this system answered
        row = {"overall": round(a(r, "overall"), 3), "retr": round(a(r, "retr"), 3), "cross": round(a(r, "cross"), 3),
               "same_owner": round(a(r, "same"), 3), "cross_owner": round(a(r, "cross_owner"), 3),
               "in_tok_mcq": round(c["in"] / n), "out_tok_mcq": round(c["dec"] / n),
               "calls_mcq": round(c["calls"] / n, 2), "gpu_s_mcq": round(c["s"] / n, 2), "n_mcq": n}
        TAB[s] = row
        print("%-26s%8.3f%8.3f%8.3f%10.3f%11.3f%9d%9d%7.2f%8.2f" % (
            s, row["overall"], row["retr"], row["cross"], row["same_owner"], row["cross_owner"],
            row["in_tok_mcq"], row["out_tok_mcq"], row["calls_mcq"], row["gpu_s_mcq"]))
    sfx = os.environ.get("MEDCACHE_OUT_SUFFIX", "")
    ensure_runtime_dirs()
    (GENERATED_RESULTS_DIR / f"main_table_gated_items{sfx}.json").write_text(json.dumps(items))
    (GENERATED_RESULTS_DIR / f"main_table_unified{sfx}.json").write_text(json.dumps(TAB, indent=1))
    if PATH_REPORT:
        (GENERATED_RESULTS_DIR / f"main_table_path_selector{sfx}.json").write_text(json.dumps(PATH_REPORT, indent=1))

    # ---- single-threaded latency probe: p50/p95 total latency + GPU-seconds, balanced subset ----
    if args.latency_n:
        lb = make_backend(cfg)
        retrQ = [(sid, q) for sid, q in QS if q["kind"] == "local"][:args.latency_n]
        crossQ = [(sid, q) for sid, q in QS if q["kind"] == "cross"][:args.latency_n]
        probe_sys = ["Central-Full", "Central-Curated", "Central-KnowledgeUnion", "MAS-Shared-Routed",
                     "Ours-Union-Routed", "Ours"]
        print(f"\n===== LATENCY PROBE (single-threaded, {len(retrQ)} retr + {len(crossQ)} cross) =====")
        print("%-26s%12s%12s%12s%12s" % ("system", "p50_retr_s", "p95_all_s", "gpu_s/q", "calls/q"))
        LAT = {}
        for s in (s for s in probe_sys if s in MAIN_SYS):
            per, gpu_s, calls = [], [], []
            for sid, q in retrQ + crossQ:
                t1 = time.perf_counter(); pred, cost = answer_sys(lb, s, P_by[sid], q, ntok)
                per.append((q["kind"], time.perf_counter() - t1)); gpu_s.append(cost["s"]); calls.append(cost["calls"])
            allr = sorted(x for _, x in per); rr = sorted(x for k, x in per if k == "local")
            p50r = statistics.median(rr) if rr else float("nan")
            p95 = allr[max(0, int(0.95 * len(allr)) - 1)] if allr else float("nan")
            LAT[s] = {"p50_retr_s": round(p50r, 3), "p95_all_s": round(p95, 2),
                      "gpu_s_q": round(sum(gpu_s) / len(gpu_s), 2), "calls_q": round(sum(calls) / len(calls), 1)}
            print("%-26s%12.3f%12.2f%12.2f%12.1f" % (s, p50r, p95, LAT[s]["gpu_s_q"], LAT[s]["calls_q"]), flush=True)
        (GENERATED_RESULTS_DIR / "main_table_gated_latency.json").write_text(json.dumps(LAT, indent=1))
    print(f"\nsaved -> {GENERATED_RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
