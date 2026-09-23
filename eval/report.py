"""EVAL | per-axis report: pooled (micro) + macro over the 8 merged capability axes."""
from __future__ import annotations

import collections

AXES8 = "12345678"


def axis8(axis):
    return "6" if str(axis).startswith("6_") else str(axis).split("_")[0]


def summarize(rows):
    g = collections.defaultdict(list)
    for r in rows:
        a = r.get("axis", "?")
        if a != "?":
            g[axis8(a)].append(bool(r.get("correct")))
    per = {k: sum(v) / len(v) for k, v in g.items() if k in AXES8}
    n = sum(len(g[k]) for k in per)
    micro = sum(sum(g[k]) for k in per) / n
    macro = sum(per.values()) / len(per)
    return {"n": n, "micro": micro, "macro8": macro, "per_axis": per}


def print_report(rows, label=""):
    s = summarize(rows)
    print(f"{label} n={s['n']}  micro {s['micro']:.3f}  macro8 {s['macro8']:.3f}")
    for k in sorted(s["per_axis"]):
        print(f"  axis{k}: {s['per_axis'][k]:.3f}")
    return s
