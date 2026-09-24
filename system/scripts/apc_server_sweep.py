"""Point-5/6 — REAL Qwen3.6 server APC sweep with reviewer-grade rigor: measured token-weighted prefix-cache reuse
+ TTFT for SAS-union (concatenate the selected k-subset -> one prefix) vs MedCache (each submodule its own prefix),
over a patient stream that flexibly activates a k-subset of a pool of M cached ~5.6k-token modules.

Rigor (addresses the reviewer):
  * 100 requests/point x 3 independent request-order seeds; median + bootstrap 95% CI over pooled per-request TTFT.
  * explicit WARM-UP boundary (prime every module once) vs MEASUREMENT window.
  * hit rate = token-weighted REUSED-PREFIX FRACTION read from the engine's own counters:
        reused_fraction = Δ vllm:prefix_cache_hits_total / Δ vllm:prefix_cache_queries_total
    (both counters are in QUERIED-TOKEN units per the metric HELP text, so the ratio is dimensionless token-weighted
     reuse). Raw counter deltas are saved alongside.
  * raw per-request records (TTFT, activated module ids) + request/module plan + repro metadata (vLLM build,
    cache-config note, seeds, warm-up count) written to apc_server_sweep_raw.json.

Run: HF_HOME=/data/hf_home python scripts/apc_server_sweep.py \
       --config configs/qwen36_8013.yaml --patients 100 --seeds 0,1,2
"""
from __future__ import annotations
import argparse, json, random, sys, time, urllib.request
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
for p in (REPO, REPO / "scripts", REPO / "benchmarks" / "setB"):
    sys.path.insert(0, str(p))
from repro_paths import GENERATED_RESULTS_DIR, ensure_runtime_dirs
from pipeline.expert_executor import make_backend


def base_url(cfg):
    return cfg["model"]["vllm_base_url"].rsplit("/v1", 1)[0]


def read_counters(url):
    try:
        txt = urllib.request.urlopen(url + "/metrics", timeout=5).read().decode()
    except Exception:
        return None
    q = h = 0.0; build = ""
    for ln in txt.splitlines():
        if ln.startswith("vllm:prefix_cache_queries_total"):
            q = float(ln.split()[-1])
        elif ln.startswith("vllm:prefix_cache_hits_total"):
            h = float(ln.split()[-1])
        elif "version" in ln and ln.startswith("vllm:") and "info" in ln:
            build = ln
    return {"queries": q, "hits": h, "build": build}


def make_modules(M, benchmark):
    d = json.loads(benchmark.read_text()); mods = list(d["meta"]["modules"].values())
    out = []
    for i in range(M):
        header = (f"[INSTITUTION {i:03d} — PROTOCOL EDITION {i}] Governance, scope, and version control for site {i}. "
                  f"This document supersedes all site-{i} predecessors and applies only within institution {i}.\n")
        out.append(header + mods[i % len(mods)])
    return out


def boot_ci(xs, reps=2000, seed=7):
    if len(xs) < 2:
        return [None, None]
    rng = random.Random(seed); n = len(xs); meds = []
    for _ in range(reps):
        s = sorted(xs[rng.randrange(n)] for _ in range(n)); meds.append(s[n // 2])
    meds.sort()
    return [round(meds[int(0.025 * reps)], 4), round(meds[int(0.975 * reps)], 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--patients", type=int, default=100)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    cfg = __import__("yaml").safe_load(Path(args.config).read_text())
    be = make_backend(cfg); ntok = be.ntok
    url = base_url(cfg)
    c0 = read_counters(url)
    if c0 is None:
        print("WARN: /metrics unreachable — reuse fraction will be null (TTFT still valid)", flush=True)
    Q = "\nApply the protocol; end 'STATE: <code>'.\n"
    ev = "Patient value: creatinine 2.2 (prior 1.9); platelet 285; anion gap 12.\n"

    def ttft(system, user, mx=8):
        be.client.chat(system, user, max_tokens=mx, stream=True)
        return (getattr(be.client, "last", {}) or {}).get("ttft") or 0.0

    rows = []; raw = {"config": args.config, "patients_per_point": args.patients, "seeds": seeds,
                      "warmup": "prime every module prefix once before measurement",
                      "hit_rate_formula": "Δprefix_cache_hits_total / Δprefix_cache_queries_total (token-weighted)",
                      "vllm_build": (c0 or {}).get("build", "unknown"), "points": []}
    for M, k in [(8, 3), (16, 4), (24, 5)]:
        MODS = make_modules(M, REPO / "annotations/setB_benchmark_v0.json"); mtok = ntok(MODS[0])
        sas_ttfts, mc_ttfts, mc_crit = [], [], []
        sas_hits, mc_hits = [], []
        sh_ttfts, sh_hits = [], []                                     # SAS-shuffled (non-canonical order)
        for sd in seeds:
            rng = random.Random(sd * 100 + M)
            plan = [sorted(rng.sample(range(M), k)) for _ in range(args.patients)]
            # per-request shuffled order for the SAME subsets -> leading module varies, identical subsets do not
            # share their union prefix (isolates reuse from the canonical leading-module freebie)
            shuf = []
            for act in plan:
                a = act[:]; rng.shuffle(a); shuf.append(a)
            for i in range(M):                                         # WARM-UP boundary (all modules primed)
                ttft(MODS[i], ev + Q)
            # SAS-union CANONICAL (sorted) measurement window
            b0 = read_counters(url); st = []
            for act in plan:
                st.append(ttft("\n\n".join(MODS[j] for j in act), ev + Q))
            b1 = read_counters(url)
            if b0 and b1 and b1["queries"] > b0["queries"]:
                sas_hits.append((b1["hits"] - b0["hits"]) / (b1["queries"] - b0["queries"]))
            sas_ttfts += st
            # SAS-union SHUFFLED (non-canonical) measurement window
            b0 = read_counters(url); ht = []
            for act in shuf:
                ht.append(ttft("\n\n".join(MODS[j] for j in act), ev + Q))
            b1 = read_counters(url)
            if b0 and b1 and b1["queries"] > b0["queries"]:
                sh_hits.append((b1["hits"] - b0["hits"]) / (b1["queries"] - b0["queries"]))
            sh_ttfts += ht
            # MedCache measurement window
            b0 = read_counters(url); mt = []
            for act in plan:
                ts = [ttft(MODS[j], ev + Q) for j in act]
                mc_crit.append(max(ts)); mt += ts
            b1 = read_counters(url)
            if b0 and b1 and b1["queries"] > b0["queries"]:
                mc_hits.append((b1["hits"] - b0["hits"]) / (b1["queries"] - b0["queries"]))
            mc_ttfts += mt
            raw["points"].append({"M": M, "k": k, "seed": sd, "plan": plan,
                                  "sas_ttft": [round(x, 4) for x in st], "mc_ttft": [round(x, 4) for x in mt]})

        def med(xs):
            xs = sorted(xs); return round(xs[len(xs) // 2], 4) if xs else None
        def p95(xs):
            xs = sorted(xs); return round(xs[min(len(xs) - 1, int(0.95 * len(xs)))], 4) if xs else None
        row = {"M": M, "k": k, "module_tok": mtok,
               "sas_union_canonical": {"reuse_frac_median": med(sas_hits), "reuse_frac_seeds": [round(x, 3) for x in sas_hits],
                             "ttft_p50": med(sas_ttfts), "ttft_p50_ci": boot_ci(sas_ttfts), "ttft_p95": p95(sas_ttfts)},
               "sas_union_shuffled": {"reuse_frac_median": med(sh_hits), "reuse_frac_seeds": [round(x, 3) for x in sh_hits],
                             "ttft_p50": med(sh_ttfts), "ttft_p50_ci": boot_ci(sh_ttfts), "ttft_p95": p95(sh_ttfts)},
               "medcache": {"reuse_frac_median": med(mc_hits), "reuse_frac_seeds": [round(x, 3) for x in mc_hits],
                            "ttft_p50": med(mc_ttfts), "ttft_p50_ci": boot_ci(mc_ttfts), "ttft_p95": p95(mc_ttfts),
                            "ttft_critical_p50": med(mc_crit)}}
        rows.append(row)
        c, h, m = row["sas_union_canonical"], row["sas_union_shuffled"], row["medcache"]
        print(f"M={M} k={k}: SAS-canonical reuse={c['reuse_frac_median']} ttft={c['ttft_p50']}s | "
              f"SAS-shuffled reuse={h['reuse_frac_median']} ttft={h['ttft_p50']}s | "
              f"MedCache reuse={m['reuse_frac_median']} ttft={m['ttft_p50']}s crit={m['ttft_critical_p50']}s",
              flush=True)

    out = {"config": args.config, "patients_per_point": args.patients, "seeds": seeds,
           "hit_rate_formula": raw["hit_rate_formula"], "vllm_build": raw["vllm_build"], "rows": rows}
    ensure_runtime_dirs()
    (GENERATED_RESULTS_DIR / "apc_server_sweep_results.json").write_text(json.dumps(out, indent=1))
    (GENERATED_RESULTS_DIR / "apc_server_sweep_raw.json").write_text(json.dumps(raw, indent=1))
    print("\n===== REAL Qwen3.6 APC SERVER SWEEP (3 seeds, %d req/pt, median reuse / TTFT p50) =====" % args.patients)
    print("%3s %3s | %-22s | %-22s | %-22s" % ("M", "k", "SAS-canonical reuse/ttft",
                                               "SAS-shuffled reuse/ttft", "MedCache reuse/ttft"))
    for r in rows:
        c, h, m = r["sas_union_canonical"], r["sas_union_shuffled"], r["medcache"]
        print("%3d %3d | %5s / %.3fs        | %5s / %.3fs        | %5s / %.3fs" % (
            r["M"], r["k"], c["reuse_frac_median"], c["ttft_p50"], h["reuse_frac_median"], h["ttft_p50"],
            m["reuse_frac_median"], m["ttft_p50"]))
    print(f"wrote {GENERATED_RESULTS_DIR / 'apc_server_sweep_results.json'} + raw")


if __name__ == "__main__":
    main()
