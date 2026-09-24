"""UNIFIED Stage-2 selector ablation (run with MEDCACHE_EXPAND_K=1 -> K=10). Fix EVERYTHING (memory partitions,
guideline module, prompt, answer budget); swap ONLY the query-time selector. Single-threaded on a quiet server
for clean latency. All 8 conditions + all metrics in one pass. Embedder (gate) on a free GPU; answering via vLLM.

owner recall/precision/exact-set; same-owner/cross-covered acc; retrieval acc; e2e-overall (adds the shared cross
acc, identical across selectors); selected memory fraction; context (=computed-prefill) tokens; routing latency;
total latency; fallback rate (cascade).
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments"))
from repro_paths import GENERATED_RESULTS_DIR, ensure_runtime_dirs  # noqa: E402
from pipeline.expert_executor import make_backend  # noqa: E402
from pipeline.guideline_registry import GuidelineRegistry  # noqa: E402
from pipeline import specialist_memory as SM  # noqa: E402
from pipeline.real_notes import load_notes  # noqa: E402
from annotate_prepare import load_prescriptions  # noqa: E402
from scripts.mas_factorial_e2e import _mcq, _ctx, _parse  # noqa: E402
from scripts.exp2_run import full_record  # noqa: E402
from build_mcq import FULL  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402
from router import Embed, fit_softmax  # noqa: E402
from _model import Qwen3  # noqa: E402

TAU = 0.5
CROSS_SHARED = 0.900   # cross acc is identical across selectors (cross path doesn't use the selector); K=10 value
CONDS = ["requesting_only", "bm25_owner", "bm25_patient", "dense_query", "llm_owner", "learned_gate",
         "gate_cascade", "active_union", "oracle_owner", "central_full"]


def atom_owners(text):
    t = text.lower(); s = set()
    for keys, sp in SM.OWNERSHIP:
        if any(k in t for k in keys):
            s.update(sp)
    return s


def main():
    import yaml, argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/reproduction_qwen.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load((REPO / args.config).read_text())
    be = make_backend(cfg); ntok = be.ntok
    reg = GuidelineRegistry(sorted(set(FULL.values())))
    modtext = {s: reg.module_text(FULL[s]) for s in SM.SPECIALTIES}

    atom_text = {}
    for f in glob.glob(str(REPO / "annotations/gen/patient_*.generated.json")):
        d = json.loads(Path(f).read_text()); atom_text[d["patient_id"]] = {a["id"]: a["text"] for a in d["atoms"]}
    bench = json.loads((REPO / "annotations/benchmark_100.json").read_text())["benchmark"]
    retr = [m for m in bench if not m.get("cross_specialty")]
    want = {m["patient_id"] for m in retr}

    import mimic_loader as M
    from mimic_longhorizon import subject_facts
    from pipeline.cohort_cache import get_cohort
    items = M.labitems(); ids, lab, first_admit = get_cohort(160, 8)
    cohort = {sid: subject_facts(sid, lab, items, first_admit) for sid in ids if sid in want}
    presc = load_prescriptions(list(cohort), first_admit); notes = load_notes(list(cohort))
    P_by = {}
    for sid, lf in cohort.items():
        if not lf:
            continue
        tq = max(f.arrival_time for f in lf) + 1.0
        t0 = pd.Timestamp(first_admit[sid])
        ext = full_record(sid, lf, presc, notes, t0, tq)
        P_by[sid] = {"mems": SM.build_specialist_memories(ext, tq), "active": SM.route(ext, tq),
                     "curated": SM.central_curated(ext, tq)}

    data = []
    for m in retr:
        sid = m["patient_id"]
        if sid not in P_by:
            continue
        requesting = ([s for s in m.get("required_specialties", []) if s in SM.SPECIALTIES] or ["nephrology"])[0]
        opa = [o for a in m.get("supporting_atom_ids", []) for o in atom_owners(atom_text.get(sid, {}).get(a, ""))]
        owners = set(opa)
        if not owners:
            continue
        cat = "same" if requesting in owners else ("cross" if owners <= P_by[sid]["active"] else "missed")
        data.append({"sid": sid, "stem": m["question"], "requesting": requesting, "owners": owners,
                     "primary": Counter(opa).most_common(1)[0][0], "cat": cat,
                     "q": {"stem": m["question"], "options": m["options"], "gold_idx": m["gold_index"]}})

    # learned gate (frozen configured-backbone embeddings + 5-fold CV by patient)
    gpu = int(os.environ.get("EMBED_GPU", "3"))
    embed_model = os.environ.get("MEDCACHE_EMBED_MODEL", cfg["model"]["id"])
    model = Qwen3(embed_model, gpu=gpu); embed = Embed(model)
    X = embed.batch_embed([d["stem"] for d in data]); dim = X.shape[1]
    embed_s = embed.fwd_s / len(data)
    SPEC = SM.SPECIALTIES; sidx = {s: i for i, s in enumerate(SPEC)}
    y = torch.tensor([sidx[d["primary"]] for d in data])
    pts = sorted({d["sid"] for d in data})
    import random
    random.Random(0).shuffle(pts)
    gate = [None] * len(data)
    for fold in [set(pts[i::5]) for i in range(5)]:
        tr = [i for i, d in enumerate(data) if d["sid"] not in fold]
        te = [i for i, d in enumerate(data) if d["sid"] in fold]
        head = fit_softmax(X[tr], y[tr], dim, len(SPEC))
        with torch.no_grad():
            pr = torch.softmax(head(X[te]), -1)
        for j, i in enumerate(te):
            c, k = pr[j].max(0); gate[i] = (SPEC[k.item()], c.item())
    print(f"[gate] owner top-1 acc {sum(gate[i][0]==data[i]['primary'] for i in range(len(data)))/len(data):.3f} "
          f"| embed {embed_s*1000:.0f}ms/q", flush=True)

    def bm25_top(P, query):
        specs = [s for s in sorted(P["active"]) if P["mems"].get(s)]
        if len(specs) <= 1:
            return set(specs)
        sc = BM25Okapi([SM.render(P["mems"][s]).lower().split() or ["_"] for s in specs]).get_scores(query.lower().split())
        return {specs[max(range(len(specs)), key=lambda i: sc[i])]}

    # dense selector support: per-patient normalized embeddings of each active specialty's memory render;
    # patient-conditioned BM25 support: a truncated patient-summary appended to the question stem.
    Xn = torch.nn.functional.normalize(X.float(), dim=-1)
    mem_emb = {}
    for sid, P in P_by.items():
        specs = [s for s in sorted(P["active"]) if P["mems"].get(s)]
        if specs:
            E = embed.batch_embed([SM.render(P["mems"][s]) for s in specs]).float()
            mem_emb[sid] = (specs, torch.nn.functional.normalize(E, dim=-1))
    patient_summary = {sid: SM.render(P["curated"])[:1500] for sid, P in P_by.items()}

    def dense_top(sid, i):
        if sid not in mem_emb:
            return set()
        specs, E = mem_emb[sid]
        q = Xn[i].to(E.device)
        return {specs[int((E @ q).argmax())]}

    def select(cond, d, i):
        P = P_by[d["sid"]]; req = d["requesting"]; rt = 0.0
        if cond == "requesting_only":
            keep = {req}
        elif cond == "active_union":
            keep = set(P["active"])
        elif cond == "central_full":
            keep = {"__ALL__"}
        elif cond == "oracle_owner":
            keep = {req} | (d["owners"] & set(P["active"]))
        elif cond == "bm25_owner":
            keep = {req} | bm25_top(P, d["stem"])
        elif cond == "bm25_patient":
            keep = {req} | bm25_top(P, d["stem"] + " " + patient_summary.get(d["sid"], ""))
        elif cond == "dense_query":
            keep = {req} | dense_top(d["sid"], i); rt = embed_s
        elif cond == "llm_owner":
            active = sorted(P["active"])
            t0 = time.perf_counter()
            text, _ = be.client.chat("", f"Question about a patient: {d['stem']}\n\nWhich ONE specialty owns the "
                                     f"fact needed to answer it? Choose from: {', '.join(active)}. Reply only "
                                     f"'OWNER: <specialty>'.", max_tokens=24)
            rt = time.perf_counter() - t0
            pick = (text or "").split("OWNER:")[-1].strip().lower()
            keep = {req} | {s for s in active if s in pick or pick in s}
        elif cond == "learned_gate":
            keep = {req, gate[i][0]}; rt = embed_s
        elif cond == "gate_cascade":
            keep = ({req, gate[i][0]} if gate[i][1] >= TAU else set(P["active"])); rt = embed_s
        return keep, rt

    def pool_of(P, keep):
        if "__ALL__" in keep:
            return P["curated"]
        seen, out = set(), []
        for s in sorted(keep):
            for f in P["mems"].get(s, []):
                if id(f) not in seen:
                    seen.add(id(f)); out.append(f)
        return out

    A = {c: {k: 0 for k in ("n", "ok", "so_n", "so_ok", "cc_n", "cc_ok", "orec", "exact", "nspec", "ctx", "fb")}
         | {k: 0.0 for k in ("oprec", "frac", "rt", "tt")} for c in CONDS}
    ITEMS = []
    for i, d in enumerate(data):
        P = P_by[d["sid"]]; full = max(len(P["curated"]), 1); req = d["requesting"]; owA = d["owners"] & set(P["active"])
        for c in CONDS:
            keep, rt = select(c, d, i)
            specs = set(P["active"]) if "__ALL__" in keep else keep
            pool = pool_of(P, keep); ctx = _ctx(pool, d["q"], "natural", ntok)
            t0 = time.perf_counter()
            text, _ = be.client.chat(modtext.get(req, ""), _mcq(ctx, d["q"]), max_tokens=8)
            tt = rt + (time.perf_counter() - t0)
            ok = int(_parse(text) == d["q"]["gold_idx"])
            ITEMS.append({"pid": d["sid"], "cond": c, "sub": d["cat"], "ok": ok,
                          "sel": sorted(specs), "true": sorted(d["owners"] & set(P["active"]))})
            a = A[c]; a["n"] += 1; a["ok"] += ok
            if d["cat"] == "same":
                a["so_n"] += 1; a["so_ok"] += ok
            elif d["cat"] == "cross":
                a["cc_n"] += 1; a["cc_ok"] += ok
            a["orec"] += int(bool(d["owners"] & specs)); a["oprec"] += len(d["owners"] & specs) / max(len(specs), 1)
            a["exact"] += int(specs == ({req} | owA)); a["nspec"] += len(specs); a["frac"] += len(pool) / full
            a["ctx"] += ntok(ctx); a["rt"] += rt; a["tt"] += tt
            a["fb"] += int(c == "gate_cascade" and gate[i][1] < TAU)

    n = A["active_union"]["n"]
    print(f"\nUNIFIED Stage-2 selector ablation (K={len(SPEC)}) | retrieval Qs={n} | cross(shared)={CROSS_SHARED} "
          f"| e2e over 188 MCQs")
    hdr = ("condition", "retr", "e2e", "same", "cross", "o_rec", "o_prec", "exact", "n_sp", "mem_fr", "pfx_tok",
           "rt_ms", "tot_ms", "fb")
    print("%-15s%6s%6s%6s%6s%6s%7s%6s%5s%7s%8s%6s%7s%5s" % hdr)
    for c in CONDS:
        a = A[c]; retr_acc = a["ok"] / n; e2e = (a["ok"] + CROSS_SHARED * 60) / 188
        print("%-15s%6.3f%6.3f%6.3f%6.3f%6.2f%7.2f%6.2f%5.1f%7.2f%8d%6.0f%7.0f%5.2f" % (
            c, retr_acc, e2e, a["so_ok"] / max(a["so_n"], 1), a["cc_ok"] / max(a["cc_n"], 1), a["orec"] / n,
            a["oprec"] / n, a["exact"] / n, a["nspec"] / n, a["frac"] / n, a["ctx"] // n, a["rt"] / n * 1000,
            a["tt"] / n * 1000, a["fb"] / n))
    out = {c: {"retr": A[c]["ok"] / n, "same": A[c]["so_ok"] / max(A[c]["so_n"], 1),
               "cross": A[c]["cc_ok"] / max(A[c]["cc_n"], 1), "ctx_tok": A[c]["ctx"] // n,
               "mem_frac": round(A[c]["frac"] / n, 3), "route_ms": round(A[c]["rt"] / n * 1000),
               "total_ms": round(A[c]["tt"] / n * 1000), "own_recall": round(A[c]["orec"] / n, 3),
               "own_precision": round(A[c]["oprec"] / n, 3), "own_exact_set": round(A[c]["exact"] / n, 3),
               "mean_specialists": round(A[c]["nspec"] / n, 2)} for c in CONDS}
    ensure_runtime_dirs()
    (GENERATED_RESULTS_DIR / "router_ablation_results.json").write_text(json.dumps(out, indent=1))
    # per-item now includes the selected-owner set vs true owners, so precision/exact-set are reproducible + CI-able
    (GENERATED_RESULTS_DIR / "router_ablation_items.json").write_text(json.dumps(ITEMS))


if __name__ == "__main__":
    raise SystemExit(main())
