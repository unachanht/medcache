"""Prefix-topology metrics for the cache-fragmentation study.

The load-bearing claim of the multi-specialty line is a CACHE-TOPOLOGY claim, not an accuracy claim: MedCache's
distinct cache prefixes == number of specialties S (a specialist module is one stable prefix serving many
tasks/patients), while a task+patient-conditioned RAG's distinct prefixes grow with the diversity of retrieved
chunk combinations. These metrics quantify exactly that from the sequence of prefix hashes each system issues
over a patient/need stream — an APC hit is a prefix hash seen earlier in the stream (a would-be resident block),
so hit rate and unique-prefix growth are computable WITHOUT the model.
"""
from __future__ import annotations

import hashlib


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def topology(prefix_hashes, prefix_tokens=None):
    """From an ordered stream of prefix hashes (and optional per-request prefix token counts), compute the
    cache topology. hit = hash seen earlier (infinite-capacity APC); reuse ignores capacity/eviction (a
    separate capacity sweep models that)."""
    seen = set(); cum = []; hits = 0
    tok_seen = set(); tok_forwarded = 0; tok_total = 0
    for i, h in enumerate(prefix_hashes):
        if h in seen:
            hits += 1
        else:
            seen.add(h)
            if prefix_tokens is not None:
                tok_forwarded += prefix_tokens[i]               # cold prefixes are forwarded (prefilled) once
        if prefix_tokens is not None:
            tok_total += prefix_tokens[i]
        cum.append(len(seen))
    n = len(prefix_hashes)
    out = {"requests": n, "unique_prefixes": len(seen),
           "hit_rate": round(hits / n, 3) if n else 0.0,
           "unique_per_request": round(len(seen) / n, 3) if n else 0.0,
           "cumulative_unique": cum}
    if prefix_tokens is not None and tok_total:
        # token-weighted reuse: fraction of prefix tokens served from cache (not re-forwarded)
        out["prefix_tokens_forwarded"] = tok_forwarded
        out["prefix_tokens_total_if_uncached"] = tok_total
        out["token_weighted_reuse_rate"] = round(1 - tok_forwarded / tok_total, 3)
    return out
