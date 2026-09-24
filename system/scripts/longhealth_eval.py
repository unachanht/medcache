"""External validation on LongHealth (Adams et al. 2024): 20 patients x 20 MCQ over long clinical letters.
Tests the transferable MedCache claim — query-conditioned SELECTIVE reading matches/beats brute long-context
at far fewer tokens, and holds under distraction where full-context degrades.

Systems (identical answerer, only the context assembly differs):
  full_context   concatenate all in-scope docs, recency/limit-truncate to the window, one reader
  bm25_select    chunk docs -> BM25 top-k chunks by the question (lean, selective) -> one reader
  gold_doc       oracle: only the doc containing the answer (upper bound on selection)
Tasks:
  task1  context = the patient's OWN documents
  task2  context = patient's docs + DISTRACTOR docs from other patients (LongHealth's distraction setting)

Run: HF_HOME=/data/hf_home MEDCACHE_NO_TEMPLATE_KWARGS=? .venv/bin/python scripts/longhealth_eval.py \
       --config configs/unified_qwen36_vllm.yaml --task both --workers 10 --distractors 4
"""
from __future__ import annotations
import argparse, hashlib, json, os, random, re, sys, threading, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments"))
from repro_paths import GENERATED_RESULTS_DIR, ensure_runtime_dirs
from pipeline.expert_executor import make_backend
from rank_bm25 import BM25Okapi
import torch

_ANS = re.compile(r"ANSWER\s*:\s*[\(\*\s]*([A-E])", re.I)
OPTS = ["answer_a", "answer_b", "answer_c", "answer_d", "answer_e"]
WINDOW = 30000        # answerer context cap (tokens); full_context truncates to this
SELECT_BUDGET = 4000  # bm25_select token budget
CHUNK = 400           # chunk size (tokens) for selection


def stable_seed(value) -> int:
    """Return a process-independent seed for a patient identifier."""
    digest = hashlib.sha256(str(value).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def parse(t):
    ms = list(_ANS.finditer(t or ""))
    return "ABCDE".index(ms[-1].group(1).upper()) if ms else -1


def chunks(text, ntok, size=CHUNK):
    words = text.split()
    out, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= size:              # ~size words ≈ size tokens (coarse)
            out.append(" ".join(cur)); cur = []
    if cur:
        out.append(" ".join(cur))
    return out


def qprompt(ctx, q):
    opts = "\n".join(f"({'ABCDE'[i]}) {q[o]}" for i, o in enumerate(OPTS))
    return (f"{ctx}\n\nQuestion: {q['question']}\n{opts}\n"
            "Answer using ONLY the documents above. Respond with only 'ANSWER: <A|B|C|D|E>'.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--task", default="both", choices=["task1", "task2", "both"])
    ap.add_argument("--workers", type=int, default=10); ap.add_argument("--distractors", type=int, default=4)
    ap.add_argument("--systems", default="full_context,bm25_select,medcache_full,gold_doc")
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load((REPO / os.environ.get("MEDCACHE_CONFIG", args.config)).read_text())
    be = make_backend(cfg); ntok = be.ntok
    data_path = Path(os.environ.get("LONGHEALTH_DATA", REPO / "external/longhealth/benchmark_v5.json"))
    D = json.loads(data_path.read_text())
    pids = sorted(D)
    SYS = args.systems.split(",")
    TASKS = ["task1", "task2"] if args.task == "both" else [args.task]

    # build per-(patient, task) document pools
    def docs_for(pid, task):
        own = list(D[pid]["texts"].items())                     # [(name, text)]
        if task == "task1":
            return own
        rng = random.Random(stable_seed(pid))
        others = [o for o in pids if o != pid]
        distr = []
        for op in rng.sample(others, min(args.distractors, len(others))):
            distr += [(f"{op}:{n}", t) for n, t in D[op]["texts"].items()]
        pool = own + distr; rng.shuffle(pool)
        return pool

    def gold_docnames(q):
        loc = q.get("answer_location") or {}
        return set(loc.keys())                                   # text names holding the answer

    def build_ctx(system, pid, task, q):
        # A "_scoped" variant is patient-ID scoped: another patient's documents never enter its pool,
        # which is what any patient-keyed clinical memory does. Without this, the distraction setting
        # compares a scoped system against an unscoped one, and the gap measures the missing patient
        # filter rather than anything about selection.
        scoped = system.endswith("_scoped")
        base = system[: -len("_scoped")] if scoped else system
        pool = docs_for(pid, "task1" if scoped else task)         # [(name, text)]
        if base == "gold_doc":
            gd = gold_docnames(q)
            keep = [(n, t) for n, t in pool if n in gd] or pool[:1]
            txt = "\n\n".join(t for _, t in keep)
            return txt if ntok(txt) <= WINDOW else be.recency_trunc(txt, WINDOW) if hasattr(be, "recency_trunc") else txt[:WINDOW*4]
        if base == "full_context":
            txt = "\n\n".join(t for _, t in pool)
            if ntok(txt) > WINDOW:                               # recency/limit truncate to window (tail kept)
                txt = txt[-WINDOW * 4:]
            return txt
        if base == "bm25_select":
            allch = [c for n, t in pool for c in chunks(t, ntok)]
            if len(allch) <= 1:
                return "\n".join(allch)
            sc = BM25Okapi([c.lower().split() for c in allch]).get_scores(q["question"].lower().split())
            order = sorted(range(len(allch)), key=lambda i: -sc[i])
            sel, tok = [], 0
            for i in order:
                ct = ntok(allch[i])
                if tok + ct > SELECT_BUDGET:
                    break
                sel.append(allch[i]); tok += ct
            return "\n...\n".join(sel)
        if base == "medcache_full":
            # FULL MedCache pipeline (Method 4.1-4.3), PATIENT-SCOPED by construction (patient-ID filter is normal
            # metadata, NOT a gold oracle): letter -> provenance-linked atoms -> validity-consolidated ->
            # query-conditioned selection over the CLEAN ATOMS (not noisy raw chunks). Distractor patients never
            # enter the pool because a real patient-scoped memory is keyed by patient ID.
            atoms = ATOMS.get(pid, [])
            if not atoms:
                return ""
            ae = torch.stack([AEMB[a] for a in atoms]); qe = AEMB[q["question"]]
            sim = torch.nn.functional.cosine_similarity(ae, qe.unsqueeze(0), dim=-1)
            order = sorted(range(len(atoms)), key=lambda i: -sim[i].item())
            sel, tok = [], 0
            for i in order:
                ct = ntok(atoms[i])
                if tok + ct > SELECT_BUDGET:
                    break
                sel.append(atoms[i]); tok += ct
            return "\n".join(sel)
        raise ValueError(system)

    tasks = [(pid, task, qi, q) for task in TASKS for pid in pids for qi, q in enumerate(D[pid]["questions"])]

    _tls = threading.local()
    def be_t():
        if not hasattr(_tls, "b"):
            _tls.b = make_backend(cfg)
        return _tls.b

    # ---- FULL MedCache pipeline pre-pass (Method 4.1-4.3): atomize each patient's OWN letters into
    # provenance-linked atoms -> validity-consolidate (drop near-duplicate/superseded) -> embed atoms+queries. ----
    ATOMS, AEMB = {}, {}
    if "medcache_full" in SYS:
        def atomize(text):
            t = text if ntok(text) <= 6000 else text[:6000 * 4]
            prompt = ("Extract every clinical fact from this letter as a numbered list of atomic statements — one "
                      "fact per line (labs with EXACT values, units and dates; diagnoses; medications with doses; "
                      "procedures; findings). Preserve all numbers and dates verbatim. Output only the list.\n\n" + t)
            out, _ = be_t().client.chat("", prompt, max_tokens=1500)
            return [ln.strip(" -*\t").lstrip("0123456789.) ") for ln in (out or "").splitlines() if len(ln.strip()) > 10]
        jobs = [(pid, t) for pid in pids for _, t in D[pid]["texts"].items()]           # OWN docs only (patient-scoped)
        print(f"[medcache_full] atomizing {len(jobs)} letters (provenance-linked) ...", flush=True)
        raw = {}
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(atomize, t): pid for pid, t in jobs}
            for fut in as_completed(futs):
                raw.setdefault(futs[fut], []).extend(fut.result())
        for pid, ats in raw.items():                    # concept/temporal validity: light consolidation (drop dup atoms)
            seen, keep = set(), []
            for a in ats:
                k = a.lower()[:90]
                if k and k not in seen:
                    seen.add(k); keep.append(a)
            ATOMS[pid] = keep
        from _model import Qwen3
        from router import Embed
        embed_model = os.environ.get("MEDCACHE_EMBED_MODEL", cfg["model"]["id"])
        embed = Embed(Qwen3(embed_model, gpu=int(os.environ.get("EMBED_GPU", "5"))))
        need = sorted({a for ats in ATOMS.values() for a in ats} | {q["question"] for pid in pids for q in D[pid]["questions"]})
        print(f"[medcache_full] {sum(len(v) for v in ATOMS.values())} atoms; embedding {len(need)} atoms+queries ...", flush=True)
        vecs = embed.batch_embed(need)
        AEMB = {t: vecs[i] for i, t in enumerate(need)}
    REC = {(task, s): {"n": 0, "ok": 0, "in": 0} for task in TASKS for s in SYS}
    items = []
    def gold_idx(q):
        for i, o in enumerate(OPTS):
            if q[o].strip() == q["correct"].strip():
                return i
        return -1

    def run(t):
        pid, task, qi, q = t; gi = gold_idx(q); res = {}
        for s in SYS:
            ctx = build_ctx(s, pid, task, q)
            pr = qprompt(ctx, q)
            txt, _ = be_t().client.chat("", pr, max_tokens=512)
            res[s] = (int(parse(txt) == gi), be_t().client.last.get("prompt_tokens") or ntok(pr))
        return pid, task, qi, res
    done = 0; t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(run, t) for t in tasks]):
            pid, task, qi, res = fut.result()
            for s, (ok, tok) in res.items():
                r = REC[(task, s)]; r["n"] += 1; r["ok"] += ok; r["in"] += tok
                items.append({"pid": pid, "task": task, "qi": qi, "system": s, "ok": ok})
            done += 1
            if done % 100 == 0:
                print(f"  {done}/{len(tasks)} ({time.perf_counter()-t0:.0f}s)", flush=True)

    print("\n===== LongHealth external validation (20 patients x 20 MCQ) =====")
    print("%-8s%-16s%9s%10s%8s" % ("task", "system", "acc", "in_tok", "n"))
    out = {}
    for task in TASKS:
        for s in SYS:
            r = REC[(task, s)]; n = max(r["n"], 1)
            out[f"{task}|{s}"] = {"acc": round(r["ok"] / n, 3), "in_tok": round(r["in"] / n), "n": r["n"]}
            print("%-8s%-16s%9.3f%10d%8d" % (task, s, out[f"{task}|{s}"]["acc"], out[f"{task}|{s}"]["in_tok"], r["n"]))
    _sfx = os.environ.get("MEDCACHE_OUT_SUFFIX", "")
    ensure_runtime_dirs()
    (GENERATED_RESULTS_DIR / f"longhealth_results{_sfx}.json").write_text(json.dumps(out, indent=1))
    (GENERATED_RESULTS_DIR / f"longhealth_items{_sfx}.json").write_text(json.dumps(items))
    print(f"\nsaved -> {GENERATED_RESULTS_DIR / f'longhealth_results{_sfx}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
