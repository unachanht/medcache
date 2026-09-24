"""External + physician-authored-gold validation on EHRNoteQA (Kweon et al. 2024): 962 clinician-written
MCQ over MIMIC-IV-Note discharge summaries. Tests the transferable MedCache claim on REAL clinician gold —
selective reading matches full-note at fewer tokens, and holds under distraction.

Notes join: patient_id == MIMIC subject_id; context = the num_notes most-recent discharge summaries.
Systems (identical answerer, only context assembly differs):
  full_context   concat the patient's notes, window-truncate, one reader
  bm25_select    chunk -> BM25 top-k by the question (lean), one reader
Tasks:
  task1  the patient's own notes
  task2  own notes + DISTRACTOR notes from other patients (routing/distraction stress)

Run: HF_HOME=/data/hf_home .venv/bin/python scripts/ehrnoteqa_eval.py \
       --config configs/unified_qwen36_vllm.yaml --task both --workers 10 --distractors 3
"""
from __future__ import annotations
import argparse, json, os, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments"))
from repro_paths import GENERATED_RESULTS_DIR, ensure_runtime_dirs
from pipeline.expert_executor import make_backend
from rank_bm25 import BM25Okapi
import torch

EHRQA = os.environ.get("EHRNOTEQA_DATA", "/path/to/EHRNoteQA.jsonl")
DISCH = os.environ.get("EHRNOTEQA_DISCHARGE", os.path.join(os.environ.get("MIMIC_NOTE_DATA", "/path/to/mimic-iv-note"), "discharge.csv.gz"))
_ANS = re.compile(r"ANSWER\s*:\s*[\(\*\s]*([A-E])", re.I)
LETTERS = "ABCDE"
WINDOW = 30000
SELECT_BUDGET = 4000
CHUNK = 400


def parse(t):
    ms = list(_ANS.finditer(t or ""))
    return ms[-1].group(1).upper() if ms else "?"


def chunks(text, size=CHUNK):
    w = text.split(); out = []
    for i in range(0, len(w), size):
        out.append(" ".join(w[i:i + size]))
    return out or [""]


def qprompt(ctx, r):
    opts = "\n".join(f"({L}) {r['choice_'+L]}" for L in LETTERS)
    return (f"{ctx}\n\nQuestion: {r['question']}\n{opts}\n"
            "Answer using ONLY the discharge note(s) above. Reason briefly, then end with "
            "'ANSWER: <A|B|C|D|E>'.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--task", default="both", choices=["task1", "task2", "both"])
    ap.add_argument("--workers", type=int, default=10); ap.add_argument("--distractors", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--systems", default="full_context,bm25_select,medcache_route")
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load((REPO / os.environ.get("MEDCACHE_CONFIG", args.config)).read_text())
    be = make_backend(cfg); ntok = be.ntok
    recs = [json.loads(l) for l in open(EHRQA)]
    if args.limit:
        recs = recs[:args.limit]
    pids = sorted({r["patient_id"] for r in recs})

    # load only the notes for EHRNoteQA patients; keep num_notes most-recent per patient
    df = pd.read_csv(DISCH, usecols=["subject_id", "charttime", "text"], dtype={"subject_id": int})
    df = df[df.subject_id.isin(set(pids))].sort_values("charttime")
    notes_by = {int(s): list(g.text) for s, g in df.groupby("subject_id")}   # oldest->newest
    print(f"loaded notes for {len(notes_by)} patients; {len(recs)} questions", flush=True)

    SYS = args.systems.split(","); TASKS = ["task1", "task2"] if args.task == "both" else [args.task]
    allpids = list(notes_by)

    def own_notes(r):
        n = notes_by.get(r["patient_id"], [])
        return n[-r["num_notes"]:] if n else [""]              # num_notes most-recent

    def pool_for(r, task):
        own = own_notes(r)
        if task == "task1":
            return list(own)
        rng = random.Random(r["patient_id"] & 0xffff)
        distr = []
        for op in rng.sample([p for p in allpids if p != r["patient_id"]], min(args.distractors, len(allpids) - 1)):
            distr += notes_by.get(op, [])[-1:]
        pool = own + distr; rng.shuffle(pool)
        return pool

    def build_ctx(system, r, task):
        # A "_scoped" variant is patient-ID scoped: another patient's notes never enter its pool,
        # which is what any patient-keyed clinical memory does. Without this, the distractor setting
        # compares a scoped system against an unscoped one, and the gap measures the missing patient
        # filter rather than anything about selection.
        scoped = system.endswith("_scoped")
        base = system[: -len("_scoped")] if scoped else system
        pool = pool_for(r, "task1" if scoped else task)
        if base == "full_context":
            txt = "\n\n---\n\n".join(pool)
            return txt if ntok(txt) <= WINDOW else txt[-WINDOW * 4:]
        if base == "bm25_select":
            allch = [c for t in pool for c in chunks(t)]
            if len(allch) <= 1:
                return "\n".join(allch)
            sc = BM25Okapi([c.lower().split() for c in allch]).get_scores(r["question"].lower().split())
            order = sorted(range(len(allch)), key=lambda i: -sc[i])
            sel, tok = [], 0
            for i in order:
                ct = ntok(allch[i])
                if tok + ct > SELECT_BUDGET:
                    break
                sel.append(allch[i]); tok += ct
            return "\n...\n".join(sel)
        if base == "medcache_route":
            # PATIENT-ID SCOPED (Method: patient-ID -> patient memory -> selection). A real patient-scoped memory
            # is keyed by patient ID, so distractor patients NEVER enter the pool (normal metadata, NOT a gold
            # oracle). Selection = frozen-embedding cosine over THIS patient's own notes, top-k to budget.
            allch = [c for t in own_notes(r) for c in chunks(t)]      # own notes only -> task2 == task1 by construction
            if len(allch) <= 1:
                return "\n".join(allch)
            ce = torch.stack([CEMB[c] for c in allch]); qe = CEMB[r["question"]]
            sim = torch.nn.functional.cosine_similarity(ce, qe.unsqueeze(0), dim=-1)
            order = sorted(range(len(allch)), key=lambda i: -sim[i].item())
            sel, tok = [], 0
            for i in order:
                ct = ntok(allch[i])
                if tok + ct > SELECT_BUDGET:
                    break
                sel.append(allch[i]); tok += ct
            return "\n...\n".join(sel)
        raise ValueError(system)

    # ---- precompute frozen-Qwen3 embeddings for every chunk + every question (single-threaded; GPU-clean) ----
    CEMB = {}
    if "medcache_route" in SYS:
        from _model import Qwen3
        from router import Embed
        gpu = int(os.environ.get("EMBED_GPU", "5"))
        embed_model = os.environ.get("MEDCACHE_EMBED_MODEL", cfg["model"]["id"])
        embed = Embed(Qwen3(embed_model, gpu=gpu))
        need = set()
        for task in TASKS:
            for r in recs:
                for t in pool_for(r, task):
                    need.update(chunks(t))
                need.add(r["question"])
        need = sorted(need)
        print(f"[medcache_route] embedding {len(need)} unique chunks+queries on gpu{gpu}...", flush=True)
        vecs = embed.batch_embed(need)
        CEMB = {t: vecs[i] for i, t in enumerate(need)}
        print(f"[medcache_route] embedded ({embed.fwd_s:.0f}s fwd)", flush=True)

    tasks = [(r, task) for task in TASKS for r in recs]
    _tls = threading.local()
    def be_t():
        if not hasattr(_tls, "b"):
            _tls.b = make_backend(cfg)
        return _tls.b
    REC = {(task, s): {"n": 0, "ok": 0, "in": 0} for task in TASKS for s in SYS}
    items = []
    def run(t):
        r, task = t; res = {}
        for s in SYS:
            ctx = build_ctx(s, r, task); pr = qprompt(ctx, r)
            txt, _ = be_t().client.chat("", pr, max_tokens=400)
            res[s] = (int(parse(txt) == r["answer"].strip().upper()), be_t().client.last.get("prompt_tokens") or ntok(pr))
        return r, task, res
    done = 0; t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(run, t) for t in tasks]):
            r, task, res = fut.result()
            for s, (ok, tok) in res.items():
                rr = REC[(task, s)]; rr["n"] += 1; rr["ok"] += ok; rr["in"] += tok
                items.append({"pid": r["patient_id"], "task": task, "cat": r["category"], "system": s, "ok": ok})
            done += 1
            if done % 200 == 0:
                print(f"  {done}/{len(tasks)} ({time.perf_counter()-t0:.0f}s)", flush=True)

    print("\n===== EHRNoteQA external validation (962 physician-authored MCQ) =====")
    print("%-8s%-16s%9s%10s%8s" % ("task", "system", "acc", "in_tok", "n"))
    out = {}
    for task in TASKS:
        for s in SYS:
            rr = REC[(task, s)]; n = max(rr["n"], 1)
            out[f"{task}|{s}"] = {"acc": round(rr["ok"] / n, 3), "in_tok": round(rr["in"] / n), "n": rr["n"]}
            print("%-8s%-16s%9.3f%10d%8d" % (task, s, out[f"{task}|{s}"]["acc"], out[f"{task}|{s}"]["in_tok"], rr["n"]))
    _sfx = os.environ.get("MEDCACHE_OUT_SUFFIX", "")
    ensure_runtime_dirs()
    (GENERATED_RESULTS_DIR / f"ehrnoteqa_results{_sfx}.json").write_text(json.dumps(out, indent=1))
    (GENERATED_RESULTS_DIR / f"ehrnoteqa_items{_sfx}.json").write_text(json.dumps(items))
    print(f"\nsaved -> {GENERATED_RESULTS_DIR / f'ehrnoteqa_results{_sfx}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
