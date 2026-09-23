# reasoning/ — the MedCache reasoning part (paper §4.3.5–4.3.7)

Reasoning is deliberately SMALL: given correctly routed memory, one reader suffices (paper Finding 3;
coordination ablation +0.009 ns). What lives here is the answer CHAIN — mostly deterministic computation,
with the LLM reserved for the non-rule tail, and the paper's conditional coupled path.

Chain order (`chain.py`), each station config-gated:

1. `dispatch.py`   — classify the question by SURFACE PATTERNS (extremum / trend / referral-followup /
                     due-check / none). No benchmark axis labels anywhere (de-benchmarked trigger;
                     validated ≥99% against axis dispatch on mm20 — diff report in tests).
2. `deterministic.py` — rule-decidable → COMPUTE from the series index: extremum+date, delta-sign trend
                     (with the benchmark-matched noise semantics), referral date-window JOIN packet,
                     due-date arithmetic scaffold. Model-independent (measured flat 0.78–0.83 across
                     0.8B→35B readers).
3. `coordination.py` — §4.3.6 coupled path (DEFAULT ON, conditional): decisions whose routed set spans
                     ≥2 owners → per-owner specialist assessment cards → coordinating reader integrates.
4. `reader.py`     — single reader over the focused packet or routed union; attribution-first prompting
                     (answer Yes/No + WHO owns the fact first; abstain only when nothing relevant exists).

Failure modes to watch (measured): compound-panel value binding feeds station 2 — garbage in, confidently
wrong out; join-window caps (400d) are parameters, not architecture; long uncompressed unions push the
reader into lost-in-the-middle (utilization ceiling ~0.5) — prefer packets.
