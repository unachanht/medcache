"""9-system factorial: 3 centralized (+ a Decomposed control) + 2x2 MAS + Hybrid. Separates memory topology /
routing / context-size / decomposition-scaffolding, with the five guardrails + module-vs-context cost split.

Systems: Central-Full / Central-RAG / Central-Curated / Central-Curated-Decomposed (one call, curated memory,
DECOMPOSED per-specialty-then-integrate prompt -> rules out "the gain is just decomposition scaffolding");
MAS 2x2 {Shared,Distributed}x{All,Routed}; Hybrid-Distributed-Routed (specialist-private validity memory ->
structured HANDOFF CARD; coordinator reads only cards + cross-specialty BRIDGE facts (concepts owned by >=2
activated specialists), not the full shared memory).

Guardrails: (G1) input(prefill)+decode+GPU-s reported separately, split into MODULE (persistent, APC-amortized)
vs CONTEXT (per-query) tokens; (G2) routing failures counted, no gold fallback; (G3) the 2x2 shares one
coordinator contract (Hybrid intentionally uses the card+bridge workspace = its contribution); (G4)
ingest(deterministic,0 LLM)/per-query/amortized(=context, module cached) reported; (G5) interaction term.

Used by the paper evaluation drivers, including scripts/main_table_gated.py and scripts/exp2_run.py.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments"))
from repro_paths import GENERATED_RESULTS_DIR, ensure_runtime_dirs

from pipeline.expert_executor import make_backend  # noqa: E402
from pipeline.guideline_registry import GuidelineRegistry  # noqa: E402
from pipeline import specialist_memory as SM  # noqa: E402

SYSTEMS = {
    "Central-Full": {"kind": "central", "mem": "full"},
    "Central-RAG": {"kind": "central", "mem": "rag"},
    "Central-RAG-G": {"kind": "central", "mem": "rag", "union": True, "rag_budget": 4000},  # fair budget + guidelines
    "Central-Curated": {"kind": "central", "mem": "curated"},
    "Central-MemGPT": {"kind": "central", "mem": "memgpt", "budget": 4000},   # A1: named memory competitor (recency)
    "Central-Mem0": {"kind": "central", "mem": "mem0"},                       # A1: named memory competitor (LLM-extract)
    "Central-Zep": {"kind": "central", "mem": "zep", "budget": 4000},         # A1: named memory competitor (temporal)
    "Central-Curated-Decomposed": {"kind": "central", "mem": "curated", "decomp": True},
    "Central-KnowledgeUnion": {"kind": "central", "mem": "curated", "union": True},
    "Central-Full-G": {"kind": "central", "mem": "full", "union": True},        # raw record + guideline union (fair long-ctx)
    "Central-Curated-G": {"kind": "central", "mem": "curated", "union": True},  # curated + guidelines (== KnowledgeUnion)
    "MAS-Shared-All": {"kind": "mas", "mem": "shared", "exec": "all"},
    "MAS-Shared-Routed": {"kind": "mas", "mem": "shared", "exec": "routed"},
    "MAS-Distributed-All": {"kind": "mas", "mem": "distributed", "exec": "all"},
    "Ours-Distributed-Routed": {"kind": "mas", "mem": "distributed", "exec": "routed"},
    "Hybrid-Distributed-Routed": {"kind": "mas", "mem": "distributed", "exec": "routed", "hybrid": True},
    # over-inclusive routing fix for the retrieval gap: local Qs union the owned partitions (orphans excluded)
    "Ours-Union-Routed": {"kind": "mas", "mem": "distributed", "exec": "routed", "union_pool": True},
    "MAS-Distributed-All-Union": {"kind": "mas", "mem": "distributed", "exec": "all", "union_pool": True},
    # --- design-space cells added to complete the factorial (direct collaboration = no coordinator) ---
    "Cell-Shared-All-Direct": {"kind": "mas", "mem": "shared", "exec": "all", "nocoord": True},
    "Cell-Shared-Routed-Direct": {"kind": "mas", "mem": "shared", "exec": "routed", "nocoord": True},
    "Cell-Excl-Single-Reader": {"kind": "mas", "mem": "distributed", "exec": "single"},
    "Cell-Excl-All-Direct": {"kind": "mas", "mem": "distributed", "exec": "all", "nocoord": True},
    "Cell-Nonexcl-All-Direct": {"kind": "mas", "mem": "distributed", "exec": "all",
                                "union_pool": True, "nocoord": True},
    "Cell-Nonexcl-Routed-Direct": {"kind": "mas", "mem": "distributed", "exec": "routed",
                                   "union_pool": True, "nocoord": True},
    "Cell-Excl-Routed-Direct": {"kind": "mas", "mem": "distributed", "exec": "routed", "nocoord": True},
    "Cell-Nonexcl-Single-Reader": {"kind": "mas", "mem": "distributed", "exec": "single", "union_pool": True},
    # answer-integration ablation, cross-specialty questions, evidence held fixed:
    #   A1 = Cell-Nonexcl-Single-Reader (one reader over the pooled routed evidence)
    #   A2 = Ours-Union-Routed          (specialists -> evidence-blind coordinator)
    #   A4 = below                      (specialists -> coordinator that also sees the pooled evidence)
    "A4-Coord-Evidence": {"kind": "mas", "mem": "distributed", "exec": "routed",
                          "union_pool": True, "coord_evidence": "full"},
}
ORDER = list(SYSTEMS)
EQ_B, NAT_FULL_CAP = 700, int(os.environ.get("MEDCACHE_NAT_FULL_CAP", "20000"))  # raise for a TRUE long-ctx central
# The MAS coordinator must REASON to integrate specialist assessments on cross questions; at 8 tokens it
# truncates before emitting ANSWER (parse-rate 0.00). Budget sweep: 512->0.46, 1500->0.88 parse-rate. The
# direct-answer central/local paths stay at 8 (verified fine). See scripts/diag_coord.py.
COORD_BUDGET = 2000
# Reasoning backbones (Qwen3.6) PREAMBLE before emitting ANSWER on harder MCQs; an 8-token budget truncates
# before "ANSWER:" -> parse=-1 -> spurious 0.000 (central rows). Give every direct-MCQ reader room to conclude
# (the coordinator already gets COORD_BUDGET). Uniform across systems = fair. Env-tunable.
DIRECT_BUDGET = int(os.environ.get("MEDCACHE_DIRECT_BUDGET", "512"))
_ANS = re.compile(r"ANSWER\s*:\s*[\(\*\s]*([ABCD])", re.I)   # tolerate ANSWER: (B) / **B** / (D)


def _zero():
    return {"in": 0, "dec": 0, "mod_in": 0, "s": 0.0, "calls": 0}


def _add(a, b):
    for k in a:
        a[k] += b[k]
    return a


def _call(be, system, user, max_new, ntok):
    t0 = time.perf_counter()
    text, _ = be.client.chat(system, user, max_tokens=max_new)
    u = be.client.last
    return text, {"in": u.get("prompt_tokens") or 0, "dec": u.get("completion_tokens") or 0,
                  "mod_in": ntok(system) if system else 0, "s": time.perf_counter() - t0, "calls": 1}


def _opts(q):
    return "\n".join(f"({'ABCD'[i]}) {o}" for i, o in enumerate(q["options"]))


def _mcq(ctx, q):
    return f"{ctx}\nQuestion: {q['stem']}\n{_opts(q)}\nRespond with only 'ANSWER: <A|B|C|D>'."


def _decomp(ctx, q):
    return (f"{ctx}\nWork through this decision one specialty at a time (renal, cardiac, endocrine/pharmacy as "
            f"relevant), then integrate.\nQuestion: {q['stem']}\n{_opts(q)}\nReason briefly, then end with "
            "'ANSWER: <A|B|C|D>'.")


def _parse(t):
    ms = list(_ANS.finditer(t or ""))
    return "ABCD".index(ms[0].group(1).upper()) if ms else -1   # first committed ANSWER (never tail-scan)


# G3 coordinator contract (2x2): free-text specialist assessments -> coordinator.
def _assess(ctx, q, spec):
    return f"{ctx}\nYou are the {spec} specialist. One-line assessment relevant to: {q['stem']}\nFormat: 'ASSESSMENT: <view>'."


def _coord(assessments, q):
    a = "\n".join(f"- {s}: {t}" for s, t in assessments)
    return ("You are the coordinating physician. Integrate the specialist assessments and choose the best option.\n"
            f"Specialist assessments:\n{a}\nQuestion: {q['stem']}\n{_opts(q)}\nRespond with only 'ANSWER: <A|B|C|D>'.")


def _coord_ev(assessments, ev_txt, q):
    """Coordinator that also sees the routed patient evidence, so the only thing separating it from a
    single reader is the execution topology rather than what evidence is visible."""
    a = "\n".join(f"- {s}: {t}" for s, t in assessments)
    return ("You are the coordinating physician. Using the patient evidence and the specialist assessments, "
            f"choose the best option.\nPatient evidence:\n{ev_txt}\nSpecialist assessments:\n{a}\n"
            f"Question: {q['stem']}\n{_opts(q)}\nRespond with only 'ANSWER: <A|B|C|D>'.")


# Hybrid workspace: structured handoff card + bridge facts.
def _card(ctx, q, spec):
    return (f"{ctx}\nYou are the {spec} specialist. Produce a concise HANDOFF CARD for: {q['stem']}\nFormat:\n"
            "DECISION: <your specialty recommendation>\nEVIDENCE: <key values with timestamps>\n"
            "CONFLICTS: <contraindications/conflicts>\nUNCERTAINTY: <what is uncertain>\n"
            "NEEDS: <info needed from other specialties>")


def _coord_hybrid(cards, bridge_txt, q):
    a = "\n".join(f"[{s} handoff]\n{t}" for s, t in cards)
    return ("You are the coordinating physician. Using the specialist handoff cards and the shared cross-specialty "
            f"bridge facts, choose the best option.\nHandoff cards:\n{a}\nBridge facts:\n{bridge_txt}\n"
            f"Question: {q['stem']}\n{_opts(q)}\nRespond with only 'ANSWER: <A|B|C|D>'.")


def _bridge(curated, active):
    return SM.render([f for f in curated if len(SM.owners(f) & active) >= 2])


def _ctx(pool, q, setting, ntok, cap=None):
    if setting == "equal":
        txt, _ = SM.relevance_rank(pool, q["stem"], EQ_B, ntok)
        return txt
    txt = SM.render(pool)
    if cap and ntok(txt) > cap:
        txt, _ = SM.relevance_rank(pool, q["stem"], cap, ntok)
    return txt


# ---- A1: faithful named-memory competitor policies (central, no specialty routing / no coordination) ----
_MEM0_CACHE = {}
_MEM0_LOCK = threading.Lock()


def _recency(facts, ntok, budget):
    """MemGPT-style main context: the most-recent facts filled to a fixed token budget (query-blind recency
    eviction / paging). Has no temporal validity and no specialty ownership."""
    out, tot = [], 0
    for f in sorted(facts, key=lambda f: f.arrival_time, reverse=True):
        t = ntok(f.text) + 1
        if tot + t > budget:
            break
        out.append(f); tot += t
    return SM.render(out)


def _mem0_store(be, P, ntok):
    """Mem0-style: an LLM consolidates the record into a structured fact memory (ONE extraction per patient,
    cached), PRESERVING every value verbatim (faithful — no lossy summarization). It still lacks explicit
    temporal-validity supersession and specialty ownership; that is the C1/C2 contrast we test, not fidelity."""
    key = id(P)
    with _MEM0_LOCK:
        if key in _MEM0_CACHE:
            return _MEM0_CACHE[key]
    raw = SM.render(P["curated"])                 # extract from the validity-curated pool (current values present)
    if ntok(raw) > 12000:
        raw = raw[-12000 * 4:]
    prompt = ("Extract this patient's clinical memory as a structured fact list. PRESERVE EVERY lab value with its "
              "EXACT number, unit, and date; list every active medication with dose and every active diagnosis. Do "
              "NOT omit, round, or summarize away any numeric value.\n\n" + raw)
    text, _ = _call(be, "", prompt, 1500, ntok)
    with _MEM0_LOCK:
        _MEM0_CACHE[key] = text
    return text


def answer(be, cfg, P, q, setting, ntok):
    cost = _zero()
    if cfg["kind"] == "central":
        if cfg["mem"] == "full":
            ctx = _ctx(P["ext"], q, setting, ntok, cap=NAT_FULL_CAP)
        elif cfg["mem"] == "rag":
            ctx, _ = SM.relevance_rank(P["ext"], q["stem"], cfg.get("rag_budget", EQ_B), ntok)
        elif cfg["mem"] == "memgpt":                                   # A1: recency main-context (no validity/routing)
            ctx = _recency(P["ext"], ntok, cfg.get("budget", 4000))
        elif cfg["mem"] == "mem0":                                     # A1: LLM-extracted salient store (no routing)
            ctx = _mem0_store(be, P, ntok)
        elif cfg["mem"] == "zep":                                      # A1: temporal-validity memory (current values, no routing)
            ctx = _recency(P["curated"], ntok, cfg.get("budget", 8000))   # bi-temporal current values kept (validity), budgeted
        else:
            ctx = _ctx(P["curated"], q, setting, ntok)
        sysprompt = P.get("union_text", "") if cfg.get("union") else ""   # Central-KnowledgeUnion carries all modules
        if cfg.get("decomp") and q["kind"] == "cross":
            text, c = _call(be, sysprompt, _decomp(ctx, q), 220, ntok)
        else:
            text, c = _call(be, sysprompt, _mcq(ctx, q), DIRECT_BUDGET, ntok)
        _add(cost, c); return _parse(text), cost
    shared, routed, hybrid = cfg["mem"] == "shared", cfg["exec"] == "routed", cfg.get("hybrid", False)
    if q["kind"] == "local":                                    # local: owning specialist from its memory
        S = q["specialty"]
        union_pool = cfg.get("union_pool", False)
        if routed and S not in P["active"] and not union_pool:
            return -1, cost
        if shared:
            pool = P["curated"]
        elif union_pool:                                        # over-inclusive routing: UNION the owned partitions
            specs = sorted(P["active"]) if routed else SM.SPECIALTIES  # (orphans excluded -> drops note/lab noise)
            seen, pool = set(), []
            for s2 in specs:
                for f in P["mems"].get(s2, []):
                    if id(f) not in seen:
                        seen.add(id(f)); pool.append(f)
        else:
            pool = P["mems"].get(S, [])
        text, c = _call(be, P["mod"].get(S, ""), _mcq(_ctx(pool, q, setting, ntok), q), DIRECT_BUDGET, ntok)
        _add(cost, c); return _parse(text), cost
    if cfg.get("exec") == "single":            # one agent reads one memory organization, no aggregation
        S = q["specialty"]
        if shared:
            pool = P["curated"]
        elif cfg.get("union_pool"):             # non-exclusive: one reader over the union of active partitions
            seen, pool = set(), []
            for s2 in sorted(P["active"]):
                for f in P["mems"].get(s2, []):
                    if id(f) not in seen:
                        seen.add(id(f)); pool.append(f)
        else:                                   # exclusive: only the requesting specialty's own partition
            pool = P["mems"].get(S, [])
        if not pool:
            return -1, cost
        text, c = _call(be, P["mod"].get(S, ""), _mcq(_ctx(pool, q, setting, ntok), q), DIRECT_BUDGET, ntok)
        _add(cost, c); return _parse(text), cost

    contributors = sorted(P["active"]) if routed else SM.SPECIALTIES

    if cfg.get("nocoord"):                     # specialists answer directly, majority vote, NO coordinator
        votes = []
        for S in contributors:
            pool = P["curated"] if shared else P["mems"].get(S, [])
            if not pool:
                continue
            text, c = _call(be, P["mod"].get(S, ""), _mcq(_ctx(pool, q, setting, ntok), q), DIRECT_BUDGET, ntok)
            _add(cost, c)
            v = _parse(text)
            if v >= 0:
                votes.append(v)
        if not votes:
            return -1, cost
        return Counter(votes).most_common(1)[0][0], cost

    cards = []
    for S in contributors:
        pool = P["curated"] if shared else P["mems"].get(S, [])
        if not pool:
            continue
        ctx = _ctx(pool, q, setting, ntok)
        if hybrid:
            text, c = _call(be, P["mod"].get(S, ""), _card(ctx, q, S), 96, ntok)
        else:
            text, c = _call(be, P["mod"].get(S, ""), _assess(ctx, q, S), 40, ntok)
        _add(cost, c); cards.append((S, (text or "").strip()[:280]))
    if not cards:
        return -1, cost
    if hybrid:
        bridge = _bridge(P["curated"], P["active"])
        text, c = _call(be, "", _coord_hybrid(cards, bridge, q), COORD_BUDGET, ntok)
    elif cfg.get("coord_evidence") == "full":       # A4: same evidence as a single reader would see
        seen, pool = set(), []
        for s2 in contributors:
            for f in P["mems"].get(s2, []):
                if id(f) not in seen:
                    seen.add(id(f)); pool.append(f)
        text, c = _call(be, "", _coord_ev(cards, _ctx(pool, q, setting, ntok), q), COORD_BUDGET, ntok)
    else:
        text, c = _call(be, "", _coord(cards, q), COORD_BUDGET, ntok)
    _add(cost, c); return _parse(text), cost




def summarize(rec, rr, npat):
    out = {"n_patients": npat, "routing_recall": round(rr["num"] / max(rr["den"], 1), 3), "settings": {}}
    for st in ("natural", "equal"):
        tbl = {}
        for s, d in rec[st].items():
            c = d["cost"]
            tbl[s] = {"local_acc": round(d["local_c"] / max(d["local_n"], 1), 3),
                      "cross_acc": round(d["cross_c"] / max(d["cross_n"], 1), 3),
                      "overall_acc": round((d["local_c"] + d["cross_c"]) / max(d["local_n"] + d["cross_n"], 1), 3),
                      "in_tok_pt": round(c["in"] / npat), "module_tok_pt": round(c["mod_in"] / npat),
                      "context_tok_pt_amortized": round((c["in"] - c["mod_in"]) / npat),
                      "dec_tok_pt": round(c["dec"] / npat), "calls_pt": round(c["calls"] / npat, 1),
                      "gpu_s_pt": round(c["s"] / npat, 2)}
        g = lambda s, k: tbl[s][k]
        contr = {
            "distributed_memory_effect(DistAll-SharedAll)_cross": round(g("MAS-Distributed-All", "cross_acc") - g("MAS-Shared-All", "cross_acc"), 3),
            "routing_effect_alone(SharedRouted-SharedAll)_cross": round(g("MAS-Shared-Routed", "cross_acc") - g("MAS-Shared-All", "cross_acc"), 3),
            "INTERACTION_routing_x_distributed_cross": round((g("Ours-Distributed-Routed", "cross_acc") - g("MAS-Distributed-All", "cross_acc")) - (g("MAS-Shared-Routed", "cross_acc") - g("MAS-Shared-All", "cross_acc")), 3),
            "decomposition_scaffolding(CuratedDecomp-Curated)_overall": round(g("Central-Curated-Decomposed", "overall_acc") - g("Central-Curated", "overall_acc"), 3),
            "hybrid_recovers_cross(Hybrid-Ours)": round(g("Hybrid-Distributed-Routed", "cross_acc") - g("Ours-Distributed-Routed", "cross_acc"), 3),
            "hybrid_vs_best_shared_cross(Hybrid-SharedRouted)": round(g("Hybrid-Distributed-Routed", "cross_acc") - g("MAS-Shared-Routed", "cross_acc"), 3),
            "hybrid_context_vs_sharedrouted_amortized": round(g("Hybrid-Distributed-Routed", "context_tok_pt_amortized") - g("MAS-Shared-Routed", "context_tok_pt_amortized"))}
        out["settings"][st] = {"table": tbl, "contrasts": contr}
    ensure_runtime_dirs()
    (GENERATED_RESULTS_DIR / "mas_factorial_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["settings"]["natural"]["contrasts"], indent=2))
    for st in ("natural", "equal"):
        print(f"\n=== {st} ===  overall|local|cross | in_tok | module | ctx(amort) | calls")
        for s in ORDER:
            t = out["settings"][st]["table"][s]
            print(f"  {s:28s} {t['overall_acc']:.3f}|{t['local_acc']:.3f}|{t['cross_acc']:.3f} | {t['in_tok_pt']:6d} | {t['module_tok_pt']:6d} | {t['context_tok_pt_amortized']:5d} | {t['calls_pt']}")
    print(f"\nrouting_recall={out['routing_recall']}")
