"""MDAgents (Kim et al.) adaptation on our benchmark/backbone. Faithful to the official algorithm
(github.com/mitmedialab/MDAgents): complexity-adaptive routing (determine_difficulty -> basic/intermediate/
advanced), LLM RECRUITMENT of experts/teams, and a MODERATOR/synthesis step — the three ingredients our
MAS-Shared-Routed lacks. Ported to Qwen3.6 (vLLM) with the same patient atoms + guideline knowledge + MCQ
contract as every other system (uses the official prompts, adapted for patient-specific queries).

  basic        -> 1 solo agent
  intermediate -> recruit 3 experts -> independent opinions -> synthesizer moderator
  advanced     -> recruit 2 MDTs -> team assessments -> final review team
Reports accuracy by category + cost (calls/tokens/latency). Run with MEDCACHE_EXPAND_K=1 for K=10.
"""
from __future__ import annotations

import glob
import json
import re
import sys
import time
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


class Agent:
    def __init__(self, be, system):
        self.be, self.system = be, system

    def chat(self, msg, max_new=700):
        text, _ = self.be.client.chat(self.system, msg, max_tokens=max_new)
        return text or ""


def main():
    import yaml, threading, os as _osc
    cfg = yaml.safe_load((REPO / _osc.environ.get("MEDCACHE_CONFIG", "configs/reproduction_qwen.yaml")).read_text())
    make_backend(cfg)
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
    WM = {}
    for sid, lf in cohort.items():
        if not lf:
            continue
        tq = max(f.arrival_time for f in lf) + 1.0
        t0 = pd.Timestamp(first_admit[sid])
        WM[sid] = SM.central_curated(full_record(sid, lf, presc, notes, t0, tq), tq)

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
        gl = "\n\n".join(modtext[s] for s in reqs if s in modtext)
        Q = f"PATIENT RECORD:\n{wm}\n\nGUIDELINE KNOWLEDGE:\n{gl}\n\nQUESTION: {m['question']}\n{_opts({'options': m['options']})}"
        calls = tin = tout = 0; t0 = time.perf_counter()

        def ask(system, msg, mx=700):
            nonlocal calls, tin, tout
            a = Agent(b, system); r = a.chat(msg, mx); calls += 1
            u = b.client.last; tin += u.get("prompt_tokens") or 0; tout += u.get("completion_tokens") or 0
            return r

        # STEP 0 — determine difficulty (official prompt)
        diff = ask("You are a medical expert who conducts initial assessment and decides the difficulty of a "
                   "medical query.", f"Decide the difficulty/complexity of this medical query:\n{m['question']}\n\n"
                   "1) basic: a single medical agent can answer.\n2) intermediate: several experts with different "
                   "expertise should discuss.\n3) advanced: multiple teams from different departments must "
                   "collaborate.\nAnswer with only 'basic', 'intermediate', or 'advanced'.", 20).lower()
        mode = "advanced" if "advanced" in diff or "3)" in diff else ("intermediate" if "intermediate" in diff or "2)" in diff else "basic")

        if mode == "basic":
            r = ask("You are a helpful medical assistant answering multiple-choice questions.",
                    Q + "\nThink step by step, then end with 'ANSWER: <A|B|C|D>'.", 1500)
            pred = _parse(r)
        elif mode == "intermediate":
            rec = ask("You are an experienced medical expert who recruits a group of experts with diverse "
                      "expertise to discuss a query.", f"{m['question']}\nRecruit exactly 3 experts (roles) best "
                      "suited to answer. Reply as '1. <role>\\n2. <role>\\n3. <role>' only.", 80)
            roles = [re.sub(r"^\d+[.)]\s*", "", ln).split(" - ")[0].strip() for ln in rec.splitlines() if ln.strip()][:3] or ["Internist"]
            opinions = []
            for role in roles:
                op = ask(f"You are a {role}. Give your expert opinion.",
                         Q + f"\nAs a {role}, give your opinion and pick the best option; end with 'ANSWER: <A|B|C|D>'.", 900)
                opinions.append(f"[{role}] {op[-500:]}")
            r = ask("You are a medical assistant who synthesizes multiple expert opinions into a final decision.",
                    "Expert opinions:\n" + "\n".join(opinions) + f"\n\n{Q}\nSynthesize the opinions and choose the "
                    "best option; end with 'ANSWER: <A|B|C|D>'.", 1500)
            pred = _parse(r)
        else:  # advanced — MDTs
            rec = ask("You are an experienced medical expert who organizes Multidisciplinary Teams (MDTs).",
                      f"{m['question']}\nOrganize exactly 2 MDTs (an Initial Assessment Team and a Final Review "
                      "Team). For each, name its lead specialty. Reply as 'Team 1 lead: <specialty>\\nTeam 2 lead: "
                      "<specialty>' only.", 60)
            leads = [ln.split(":")[-1].strip() for ln in rec.splitlines() if ":" in ln][:2] or ["Internist", "Senior Consultant"]
            assess = []
            for lead in leads[:1]:                                   # IAT initial assessment
                a1 = ask(f"You are the lead {lead} of the Initial Assessment Team.",
                         Q + f"\nAs the {lead}, give the team's initial assessment relevant to the question.", 800)
                assess.append(f"[Initial Assessment Team / {lead}] {a1[-500:]}")
            r = ask("You are the Final Review and Decision Team lead integrating the MDT assessments.",
                    "MDT assessments:\n" + "\n".join(assess) + f"\n\n{Q}\nAs the final review team, make the "
                    "decision; end with 'ANSWER: <A|B|C|D>'.", 1500)
            pred = _parse(r)

        lat = time.perf_counter() - t0
        opa = [o for a in m.get("supporting_atom_ids", []) for o in atom_owners(atom_text.get(sid, {}).get(a, ""))]
        req0 = reqs[0]; owners = set(opa)
        kind = "cross" if m.get("cross_specialty") else "retr"
        sub = "same" if (kind == "retr" and req0 in owners) else \
              ("cross_cov" if (kind == "retr" and owners and req0 not in owners) else kind)
        return {"pid": sid, "kind": kind, "sub": sub, "mode": mode, "ok": int(pred == m["gold_index"]),
                "calls": calls, "tin": tin, "tout": tout, "lat": lat}

    rows = []
    with ThreadPoolExecutor(max_workers=int(_os.environ.get("MEDCACHE_WORKERS", "6"))) as ex:
        for fut in as_completed([ex.submit(run, m) for m in bench]):
            r = fut.result()
            if r:
                rows.append(r)
    n = len(rows)
    from collections import Counter

    def acc(sel):
        xs = [r for r in rows if sel(r)]
        return (sum(x["ok"] for x in xs) / len(xs), len(xs)) if xs else (0.0, 0)
    ov = sum(r["ok"] for r in rows) / n
    print(f"\nMDAgents (adaptation) | n={n} MCQs (K={len(SM.SPECIALTIES)})")
    print(f"  difficulty mix: {dict(Counter(r['mode'] for r in rows))}")
    print(f"  overall      {ov:.3f}")
    print(f"  retrieval    {acc(lambda r: r['kind']=='retr')[0]:.3f}   cross {acc(lambda r: r['kind']=='cross')[0]:.3f}")
    print(f"  same-owner   {acc(lambda r: r['sub']=='same')[0]:.3f}   cross-covered {acc(lambda r: r['sub']=='cross_cov')[0]:.3f}")
    print(f"  cost: {sum(r['calls'] for r in rows)/n:.1f} calls | in {sum(r['tin'] for r in rows)//n} tok | "
          f"out {sum(r['tout'] for r in rows)//n} tok | {sum(r['lat'] for r in rows)/n:.1f}s/MCQ")
    out = {"n": n, "overall": ov, "retrieval": acc(lambda r: r["kind"]=="retr")[0],
           "cross": acc(lambda r: r["kind"]=="cross")[0], "same_owner": acc(lambda r: r["sub"]=="same")[0],
           "cross_covered": acc(lambda r: r["sub"]=="cross_cov")[0], "difficulty_mix": dict(Counter(r["mode"] for r in rows)),
           "calls_per_mcq": sum(r["calls"] for r in rows)/n, "in_tok_per_mcq": sum(r["tin"] for r in rows)//n,
           "out_tok_per_mcq": sum(r["tout"] for r in rows)//n, "s_per_mcq": sum(r["lat"] for r in rows)/n}
    _sfx = _os.environ.get("MEDCACHE_OUT_SUFFIX", "")
    ensure_runtime_dirs()
    (GENERATED_RESULTS_DIR / f"mdagents_style_results{_sfx}.json").write_text(json.dumps(out, indent=1))
    (GENERATED_RESULTS_DIR / f"mdagents_style_items{_sfx}.json").write_text(
        json.dumps([{"pid": r["pid"], "kind": r["kind"], "sub": r["sub"], "ok": r["ok"]} for r in rows]))


if __name__ == "__main__":
    raise SystemExit(main())
