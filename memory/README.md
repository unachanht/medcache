# memory/ — the MedCache memory part (paper Phase A + B2–B4)

The paper's central claim lives here: multi-agent STRUCTURE pays off at the memory level — curate, own,
route — not the reasoning level. Everything in this package is query-independent (LOCK 1), gold-blind
(LOCK 2), and CPU-cheap (~0.2s/patient from structured input).

| module | paper § | what it does |
|---|---|---|
| `ingest.py` | 4.2.1 | source adapters -> Fact stream (mm20 event_chain; MIMIC structured) |
| `ownership.py` | 4.2.3 C2a | overlap ownership: a concept is co-owned by every service that recorded it (the potassium rule, derived from the record); registries load here |
| `validity.py` | 4.2.2 C1 | supersession (K=1 current-value) + trajectory carve-out (generalized: any numeric concept recurring ≥3×) + min/max/latest tags |
| `series.py` | — | dated value series (compound lines exploded, ROC dates) — the det tier's input |
| `store.py` | 4.2.4/4.2.6 | `PatientMemory`: partitions_at(tq), active set, render (prefix-cache ready) |
| `gate.py` + `assets/` | 4.3.2 C2b | learned owner gate — SHIPPED trained (seeded, with fold split + standardization); `assets/retrain_gate.py` for new datasets |
| `routing.py` | 4.3.3–4.3.4 | τ-cascade, lean union, grounded expansion, always-broaden |
| `registries/` | — | services / stem aliases / concept aliases / specialty map as DATA (edit these for a new hospital — not code) |

Measured character (mm20): the partition layer never loses evidence (active-miss 0%); validity is a
query-mix-dependent controller (stale-carry NEGATIVE only at K=1; history delivery needs the trajectory
rule); routing's lean bet requires globally-determined ownership — patient-specific ownership needs
grounded expansion or broaden (gate conf AUROC 0.62 there).
