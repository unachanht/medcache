"""Orchestrator — MedCache: build a PatientMemory once, answer queries through the chain. No file-chaining:
every answer is produced in-process from (memory, question)."""
from __future__ import annotations

from .config import MedCacheConfig, PRESETS  # noqa: F401
from .memory import PatientMemory, ServiceRegistry
from .memory.routing import route
from .reasoning.chain import answer as _chain_answer


class MedCache:
    def __init__(self, cfg):
        self.cfg = cfg
        self.registry = ServiceRegistry()
        self._gate = None
        self._emb = None

    # ---- Phase A -------------------------------------------------------------------------------
    def build_mm20(self, pid):
        from .memory import ingest
        return PatientMemory(ingest.mm20_facts(pid), ingest.mm20_visit_owner(pid), self.cfg)

    def mm20_questions(self, pid):
        from .memory import ingest
        return ingest.mm20_questions(pid)

    # ---- gate ----------------------------------------------------------------------------------
    def _gate_pred(self, q):
        if self.cfg.always_broaden:
            return None
        if self._gate is None:
            from .memory.gate import GatePredictor
            self._gate = GatePredictor(self.cfg.gate_assets)
        x = self._embed(q)
        return self._gate.predict(x, pid=q.get("patient_id"))

    def _embed(self, q):
        """Stem embedding: mm20 questions resolve from the precomputed cache; anything else embeds live."""
        import torch
        if self._emb is None:
            from pathlib import Path
            p = Path(__file__).resolve().parents[2] / "experiments" / "mm20_gate_emb.pt"
            self._emb = torch.load(p) if p.exists() else {"keys": [], "X": torch.zeros(0, 0)}
            self._emb_idx = {k: i for i, k in enumerate(self._emb["keys"])}
        i = self._emb_idx.get(q.get("qid"))
        if i is not None:
            return self._emb["X"][i]
        from mimic_mas_router import Embed
        from _model import Qwen3, INSTRUCT_ID
        if not hasattr(self, "_live_embedder"):
            self._live_embedder = Embed(Qwen3(INSTRUCT_ID))
        return self._live_embedder.batch_embed([q["question"]])[0]

    # ---- Phase B -------------------------------------------------------------------------------
    def answer(self, mem, q):
        tq = float(q["checkpoint_visit"])
        mem._route_tq = tq
        requesting = mem.visit_owner.get(q["checkpoint_visit"], "other")
        keep, broadened = route(q["question"], mem, requesting, self._gate_pred(q), self.cfg, self.registry)
        return _chain_answer(self.cfg, mem, q, requesting, keep, broadened, self.registry)
