"""External replication of the ownership-routing result on eICU-CRD 2.0 (a different hospital network and
schema from MIMIC-IV).

Mirrors scripts/build_routing_bench.py + scripts/router_ablation.py, with the data source swapped:
  * Questions are built programmatically, so gold is deterministic and no LLM generation or human audit is
    involved: gold = the stay's CURRENT validity-curated value of the asked concept.
  * ANCHOR-FREE phrasing names the clinical function, never the lab name or the specialty, so lexical
    selectors have no string to match and only ownership routing can find the owner.
  * Distractor options are the SAME stay's current values of other concepts, so answering requires being
    routed to the owning specialty's memory.
  * ~50% of questions are cross-owner (requesting specialty != owner).

Concept coverage differs from MIMIC because eICU is ICU-only: HbA1c is absent entirely and TSH appears in
about 20% of stays, so endocrinology never activates and the replication covers the three specialties eICU
supports (nephrology, cardiology, hematology). Owners are balanced so no specialty dominates.

Run: HF_HOME=/data/hf_home MEDCACHE_EXPAND_K=1 EMBED_GPU=<free> \
       .venv/bin/python scripts/eicu_routing_bench.py --config configs/qwen36_8013.yaml --stays 120
"""
from __future__ import annotations
import argparse, json, os, random, re, sys, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments")); sys.path.insert(0, str(REPO / "scripts"))
from repro_paths import GENERATED_RESULTS_DIR, ensure_runtime_dirs
import eicu_loader as E
from pipeline import specialist_memory as SM
from pipeline.expert_executor import make_backend

# concept -> owning specialty, restricted to concepts eICU actually records densely
# Endocrinology is deliberately absent: its activation concepts are HbA1c and TSH, and eICU is ICU-only, so
# HbA1c never appears and TSH appears in ~20% of stays. Glucose alone does not activate the specialty. The
# replication therefore covers the three specialties eICU actually supports, which is reported as a dataset
# difference rather than patched by adding a trigger that MIMIC does not use.
CONCEPT_SPEC = {
    "creatinine": "nephrology", "bicarbonate": "nephrology", "urea nitrogen": "nephrology",
    "troponin": "cardiology", "bnp": "cardiology",
    "hemoglobin": "hematology", "platelet": "hematology", "inr": "hematology",
}
# anchor-free: names the clinical function, never the analyte or the specialty
DESC = {
    "creatinine": "the serum marker used to estimate glomerular filtration",
    "bicarbonate": "the serum marker reflecting metabolic acid-base buffer status",
    "urea nitrogen": "the nitrogenous waste marker cleared by the kidneys",
    "troponin": "the serum marker released during acute myocardial injury",
    "bnp": "the peptide marker that rises with ventricular wall stress and volume overload",
    "hemoglobin": "the marker of oxygen-carrying red-cell mass",
    "platelet": "the count of the cell fragments responsible for primary hemostasis",
    "inr": "the standardized ratio reflecting extrinsic-pathway coagulation status",
    "glucose": "the current blood sugar concentration",
}
TEMPLATES = ["What is this patient's most recent value of {desc}?",
             "According to the record, what is the current level of {desc}?",
             "Report the patient's latest measurement of {desc}."]
SPECS = ["nephrology", "cardiology", "hematology"]
_NUM = re.compile(r"-?\d+\.?\d*")
_ANS = re.compile(r"ANSWER\s*:\s*[\(\*\s]*([A-D])", re.I)


def fval(f):
    m = _NUM.search(str(getattr(f, "text", "")).split(":")[-1])
    return float(m.group()) if m else None


EXCLUDE = ("urinary", "urine", "fluid", "csf", "other")


def latest(cur, concept):
    """Most recent SERUM value of the concept. eICU records urinary analytes under names that contain the
    same concept string (e.g. 'urinary creatinine'), so those are excluded rather than conflated."""
    best = None
    for f in cur:
        kw = (f.keyword or "").lower()
        if any(x in kw for x in EXCLUDE):
            continue
        if getattr(f, "category", None) == "lab" and concept in kw:
            v = fval(f)
            if v is not None and (best is None or f.arrival_time >= best[0]):
                best = (f.arrival_time, v)
    return best[1] if best else None


def build(stays, tables, rng, cross_frac=0.5):
    """One question per (stay, concept) with a current value and >=3 distractor concepts."""
    items = []
    for sid in stays:
        facts = E.stay_facts(sid, tables)
        if not facts:
            continue
        tq = max(f.arrival_time for f in facts) + 1.0
        cur = SM.central_curated(facts, tq)
        mems = SM.build_specialist_memories(facts, tq)
        active = SM.route(facts, tq)
        vals = {c: latest(cur, c) for c in CONCEPT_SPEC}
        vals = {c: v for c, v in vals.items() if v is not None}
        if len(vals) < 4:
            continue
        for c, v in vals.items():
            owner = CONCEPT_SPEC[c]
            if owner not in active:
                continue                                   # owner must hold evidence for this stay
            others = [x for x in vals if x != c]
            if len(others) < 3:
                continue
            distract = rng.sample(others, 3)
            opts = [f"{v:g}"] + [f"{vals[d]:g}" for d in distract]
            if len({o for o in opts}) < 4:
                continue                                   # need 4 distinguishable options
            order = list(range(4)); rng.shuffle(order)
            options = [opts[i] for i in order]; gold = order.index(0)
            cands = [s for s in active if s != owner] or [s for s in SPECS if s != owner]
            cross = rng.random() < cross_frac
            req = rng.choice(cands) if cross else owner
            items.append({"sid": sid, "concept": c, "owner": owner, "requesting": req,
                          "cat": "cross_owner" if req != owner else "same",
                          "stem": rng.choice(TEMPLATES).format(desc=DESC[c]),
                          "options": options, "gold_idx": gold,
                          "active": sorted(active),
                          "mems": {s: render_t(mems.get(s, [])) for s in SM.SPECIALTIES},
                          "curated": render_t(cur)})
    return items


def render_t(facts):
    """Chronological rendering that carries each value's time, so recency is readable from the evidence."""
    return "\n".join(f"[{getattr(f, 'event_date', '') or ''}] {f.text}".strip()
                     for f in sorted(facts, key=lambda f: f.arrival_time))


def opts_txt(it):
    return "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(it["options"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stays", type=int, default=120)
    ap.add_argument("--max-q", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    print(f"[eicu] registry = {len(SM.SPECIALTIES)} specialties", flush=True)
    ids = E.cohort(n=args.stays, min_los_hours=24, min_labs=40)
    tables = E.load_tables(ids)
    items = build(ids, tables, rng)
    # balance owners so no single specialty dominates (nephrology has the densest concepts in eICU)
    rng.shuffle(items)
    per = defaultdict(list)
    for i in items:
        per[i["owner"]].append(i)
    cap = min(args.max_q // max(len(per), 1), min(len(v) for v in per.values()) if per else 0)
    items = [i for v in per.values() for i in v[:cap]]
    rng.shuffle(items)
    print(f"[eicu] stays={len(ids)} questions={len(items)} "
          f"| cat={dict(Counter(i['cat'] for i in items))} "
          f"| owners={dict(Counter(i['owner'] for i in items))}", flush=True)
    ensure_runtime_dirs()
    (GENERATED_RESULTS_DIR / "eicu_routing_bench.json").write_text(
        json.dumps([{k: v for k, v in i.items() if k not in ("mems", "curated")} for i in items], indent=1))
    if args.build_only:
        print(f"wrote {GENERATED_RESULTS_DIR / 'eicu_routing_bench.json'} (build-only)"); return 0

    cfg = __import__("yaml").safe_load(Path(args.config).read_text())
    make_backend(cfg)
    _tls = threading.local()
    def be():
        if not hasattr(_tls, "b"):
            _tls.b = make_backend(cfg)
        return _tls.b

    # ---- learned owner gate: frozen embeddings + 5-fold CV grouped by stay ----
    import torch
    from _model import Qwen3
    from router import Embed, fit_softmax
    gpu = int(os.environ.get("EMBED_GPU", "0"))
    embed_model = os.environ.get("MEDCACHE_EMBED_MODEL", cfg["model"]["id"])
    emb = Embed(Qwen3(embed_model, gpu=gpu))
    X = emb.batch_embed([i["stem"] for i in items]); dim = X.shape[1]
    sidx = {s: k for k, s in enumerate(SPECS)}
    y = torch.tensor([sidx[i["owner"]] for i in items])
    stays = sorted({i["sid"] for i in items}); random.Random(0).shuffle(stays)
    gate = [None] * len(items)
    for fold in [set(stays[k::5]) for k in range(5)]:
        tr = [k for k, i in enumerate(items) if i["sid"] not in fold]
        te = [k for k, i in enumerate(items) if i["sid"] in fold]
        head = fit_softmax(X[tr], y[tr], dim, len(SPECS))
        with torch.no_grad():
            pr = torch.softmax(head(X[te]), -1)
        for j, k in enumerate(te):
            gate[k] = SPECS[int(pr[j].argmax())]
    print(f"[gate] owner top-1 acc {sum(gate[k]==items[k]['owner'] for k in range(len(items)))/len(items):.3f}",
          flush=True)

    from pipeline.rag import BM25Retriever  # noqa: F401  (bm25 selector uses the shared implementation)

    CONDS = ["requesting_only", "bm25_owner", "learned_gate", "active_union", "oracle_owner", "central_full"]

    def select(cond, it, k):
        req = it["requesting"]
        if cond == "requesting_only":
            return {req}
        if cond == "bm25_owner":                                  # rank specialties by lexical overlap with the stem
            q = set(it["stem"].lower().split())
            sc = {s: len(q & set(it["mems"].get(s, "").lower().split())) for s in it["active"]}
            top = max(sc, key=sc.get) if sc else req
            return {req, top}
        if cond == "learned_gate":
            return {req, gate[k]}
        if cond == "active_union":
            return set(it["active"])
        if cond == "oracle_owner":
            return {req, it["owner"]}
        return set(SM.SPECIALTIES)                                # central_full

    def ctx_for(cond, it, sel):
        if cond == "central_full":
            return it["curated"]
        seen, parts = set(), []
        for s in sorted(sel):
            t = it["mems"].get(s, "")
            if t and t not in seen:
                seen.add(t); parts.append(t)
        return "\n".join(parts)

    ntok = make_backend(cfg).ntok
    full_tok = {k: max(ntok(it["curated"]), 1) for k, it in enumerate(items)}
    A = {c: defaultdict(float) for c in CONDS}
    LOG = []

    def run(k):
        it = items[k]; out = []
        for c in CONDS:
            sel = select(c, it, k)
            ctx = ctx_for(c, it, sel)
            p = (f"{ctx}\nQuestion: {it['stem']}\n{opts_txt(it)}\n"
                 "The evidence is listed chronologically with each value's time. "
                 "Answer briefly, then end with 'ANSWER: <A|B|C|D>'.")
            t, _ = be().client.chat("", p, max_tokens=512)
            m = _ANS.search(t or "")
            if not m:                       # long answer without a commit -> ask only for the letter
                t2, _ = be().client.chat("", p + "\n\n" + (t or "")[-1200:] +
                                         "\n\nBased on the above, respond with ONLY 'ANSWER: <A|B|C|D>'.",
                                         max_tokens=16)
                m = _ANS.search(t2 or "")
            ok = int(bool(m) and (ord(m.group(1).upper()) - 65) == it["gold_idx"])
            out.append((c, ok, sel, ntok(ctx)))
        return k, out

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        done = 0
        for fut in as_completed([ex.submit(run, k) for k in range(len(items))]):
            k, out = fut.result(); it = items[k]
            for c, ok, sel, tok in out:
                a = A[c]; a["n"] += 1; a["ok"] += ok
                a["orec"] += int(it["owner"] in sel)
                a["oprec"] += (1.0 if it["owner"] in sel else 0.0) / max(len(sel), 1)
                a["exact"] += int(sel == {it["requesting"], it["owner"]})
                a["nspec"] += len(sel); a["frac"] += tok / full_tok[k]
                a[f"ok_{it['cat']}"] += ok; a[f"n_{it['cat']}"] += 1
                LOG.append({"sid": it["sid"], "cond": c, "cat": it["cat"], "concept": it["concept"],
                            "owner": it["owner"], "requesting": it["requesting"],
                            "sel": sorted(sel), "ok": ok})
            done += 1
            if done % 40 == 0:
                print(f"  {done}/{len(items)}  ({(time.perf_counter()-t0)/60:.1f}m)", flush=True)

    print("\n===== eICU external replication: ownership selection =====")
    hdr = ("selector", "acc", "same", "cross", "own_R", "own_P", "exact", "spec", "mem")
    print("%-18s%7s%7s%7s%7s%7s%7s%6s%7s" % hdr)
    res = {}
    for c in CONDS:
        a = A[c]; n = a["n"]
        row = {"acc": a["ok"] / n,
               "same": a["ok_same"] / max(a["n_same"], 1), "cross": a["ok_cross_owner"] / max(a["n_cross_owner"], 1),
               "own_recall": a["orec"] / n, "own_precision": a["oprec"] / n, "own_exact_set": a["exact"] / n,
               "mean_specialists": a["nspec"] / n, "mem_frac": a["frac"] / n}
        res[c] = {k: round(v, 3) for k, v in row.items()}
        print("%-18s%7.3f%7.3f%7.3f%7.3f%7.3f%7.3f%6.2f%7.3f" %
              (c, row["acc"], row["same"], row["cross"], row["own_recall"], row["own_precision"],
               row["own_exact_set"], row["mean_specialists"], row["mem_frac"]))

    out = {"dataset": "eICU-CRD 2.0", "registry": len(SM.SPECIALTIES), "stays": len(ids),
           "n_questions": len(items), "by_selector": res,
           "concepts": {c: CONCEPT_SPEC[c] for c in CONCEPT_SPEC},
           "cat": dict(Counter(i["cat"] for i in items))}
    (GENERATED_RESULTS_DIR / "eicu_routing_results.json").write_text(json.dumps(out, indent=1))
    (GENERATED_RESULTS_DIR / "eicu_routing_items.json").write_text(json.dumps(LOG))
    print(f"\nwrote {GENERATED_RESULTS_DIR / 'eicu_routing_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
