"""EVAL | mm20 benchmark runner for the consolidated package.

  python -m pipeline.medcache.eval.mm20 --preset OURS3 --workers 16 --tag _pkg
Writes experiments/mm20_answer_pkg<tag>.json + a trace jsonl; prints the per-axis report.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from pipeline.medcache import MedCache, PRESETS  # noqa: E402
from pipeline.medcache.eval.judge import score  # noqa: E402
from pipeline.medcache.eval.report import print_report  # noqa: E402
from pipeline.medcache.trace import TraceWriter  # noqa: E402
from pipeline.medcache import llm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="OURS3", choices=list(PRESETS))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tag", default="")
    ap.add_argument("--patients", default="", help="comma-separated subset")
    a = ap.parse_args()
    cfg = PRESETS[a.preset]
    mc = MedCache(cfg)

    pids = [int(x) for x in a.patients.split(",") if x.strip()] or None
    from pipeline.medcache.memory import ingest
    pids = pids or ingest.mm20_patients()
    jobs = []
    for pid in pids:
        mem = mc.build_mm20(pid)
        for q in mc.mm20_questions(pid):
            jobs.append((mem, q))
    print(f"[run] preset={a.preset} questions={len(jobs)}", flush=True)

    tw = TraceWriter(REPO / "experiments" / f"mm20_pkg_trace{a.tag}.jsonl")

    def one(job):
        mem, q = job
        ans = mc.answer(mem, q)
        ok = score(cfg, q, ans)
        tw.write(qid=q["qid"], lane=ans.lane, **{k: v for k, v in ans.trace.items() if k != "packet_text"})
        return {"qid": q["qid"], "axis": q["axis"], "lane": ans.lane, "correct": bool(ok),
                "pred_letter": ans.pred_letter, "answer": (ans.text or "")[:300],
                "ctx_tok": ans.trace.get("ctx_tok", 0)}

    res, t0 = [], time.perf_counter()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            try:
                res.append(f.result())
            except Exception as e:  # noqa: BLE001
                res.append({"qid": "?", "axis": "?", "correct": False, "error": repr(e)[:150]})
            if n % 200 == 0:
                print(f"  {n}/{len(jobs)} acc {sum(r['correct'] for r in res)/len(res):.3f} "
                      f"({time.perf_counter()-t0:.0f}s)", flush=True)
    out = REPO / "experiments" / f"mm20_answer_pkg{a.tag}.json"
    out.write_text(json.dumps({"preset": a.preset, "n": len(res), "usage": dict(llm.USAGE),
                               "rows": res}, indent=1))
    print_report(res, f"[{a.preset}]")
    print(f"usage: {dict(llm.USAGE)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
