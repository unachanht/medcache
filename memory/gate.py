"""MEMORY | C2b learned owner-gate — seeded, shipped, reloadable (paper 4.3.2).

Assets (`assets/gate_mm20.pt`) hold everything needed to reproduce routing bit-for-bit: service list,
per-fold {test_pids, mu, sd, head state_dict}, seed. Embeddings are frozen mean-pooled Qwen3 states,
per-dim standardized with TRAIN-fold statistics (raw pooled states are anisotropic, cos≈0.96 — unusable).
`assets/retrain_gate.py` rebuilds the file for a new dataset.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments")); sys.path.insert(0, str(REPO / "scripts"))
ASSETS = Path(__file__).parent / "assets"


class MLPHead(torch.nn.Module):
    def __init__(self, dim, nout, hidden=256):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(dim, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, nout))

    def forward(self, x):
        return self.net(torch.nn.functional.normalize(x, dim=-1))


def train_and_save(out=ASSETS / "gate_mm20.pt", seed=0, epochs=1200, emb_cache=None):
    """Seeded 5-fold-by-patient training on the mm20 stems; saves the full reproduction bundle."""
    from scripts.mm20_gate import build_dataset, folds
    import collections
    rows, inv = build_dataset()
    emb = torch.load(emb_cache or (REPO / "experiments" / "mm20_gate_emb.pt"))
    assert emb["keys"] == [r["qid"] for r in rows]
    X = emb["X"]
    services = sorted({s for v in inv.values() for s in v}); sidx = {s: i for i, s in enumerate(services)}
    y = torch.tensor([sidx[collections.Counter(r["gold"]).most_common(1)[0][0]] for r in rows])
    bundle = {"services": services, "seed": seed, "epochs": epochs, "folds": []}
    for fi, test_pids in enumerate(folds(inv, 5)):
        te = [i for i, r in enumerate(rows) if r["pid"] in set(test_pids)]
        tr = [i for i, r in enumerate(rows) if r["pid"] not in set(test_pids)]
        mu, sd = X[tr].mean(0), X[tr].std(0).clamp(min=1e-6)
        Xs = (X - mu) / sd
        torch.manual_seed(seed * 100 + fi)                       # SEEDED init (the old runs were not)
        head = MLPHead(Xs.shape[1], len(services))
        opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = torch.nn.CrossEntropyLoss()
        for _ in range(epochs):
            opt.zero_grad(); lossf(head(Xs[tr]), y[tr]).backward(); opt.step()
        bundle["folds"].append({"test_pids": sorted(test_pids), "mu": mu, "sd": sd,
                                "state": head.state_dict()})
    torch.save(bundle, out)
    return out


class GatePredictor:
    """Loads the shipped bundle; predicts (service, confidence) from a stem embedding.
    A patient in some fold's test set uses THAT fold's head (leak-free, reproduces eval);
    an unseen patient uses the fold-ensemble mean."""

    def __init__(self, asset="gate_mm20.pt"):
        self.b = torch.load(ASSETS / asset)
        self.services = self.b["services"]
        self._heads = []
        for f in self.b["folds"]:
            h = MLPHead(f["mu"].shape[0], len(self.services))
            h.load_state_dict(f["state"]); h.eval()
            self._heads.append((set(f["test_pids"]), f["mu"], f["sd"], h))

    @torch.inference_mode()
    def predict(self, x, pid=None):
        probs = []
        for test_pids, mu, sd, h in self._heads:
            if pid is not None and pid in test_pids:
                p = torch.softmax(h(((x - mu) / sd).unsqueeze(0)), -1)[0]
                return self.services[int(p.argmax())], float(p.max())
            probs.append(torch.softmax(h(((x - mu) / sd).unsqueeze(0)), -1)[0])
        p = torch.stack(probs).mean(0)
        return self.services[int(p.argmax())], float(p.max())
