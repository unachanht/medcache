"""Retrain the owner-gate for a new dataset (or new seed) and refresh assets/gate_mm20.pt.

  .venv/bin/python pipeline/medcache/memory/assets/retrain_gate.py [--seed 0] [--emb-cache PATH]
Embeddings: if the cache is absent, build it first (GPU) with scripts/mm20_gate.py's embed path.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from pipeline.medcache.memory.gate import train_and_save  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--emb-cache", default=None)
a = ap.parse_args()
print("saved:", train_and_save(seed=a.seed, emb_cache=a.emb_cache))
