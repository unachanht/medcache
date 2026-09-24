"""Local sentence embedder for the FAITHFUL baseline ports (Mem0 / Zep) — offline, no OpenAI.

The published Mem0 and Zep/Graphiti both retrieve memories by SEMANTIC embedding (OpenAI text-embedding-3
by default). To run them faithfully offline we swap in a local embedding model: BAAI/bge-small-en-v1.5
(33M params, strong on MTEB retrieval), loaded via plain transformers (no sentence-transformers dep).

BGE recipe: CLS-token pooling + L2 normalize; QUERIES (not documents) get the retrieval instruction prefix.
Cosine similarity = dot product of normalized vectors. Embeddings are cached by text to avoid recompute
across the many retrievals a memory store performs.

Self-test:  HF_HOME=/data/hf_home python embed.py
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

_MODEL_ID = "BAAI/bge-small-en-v1.5"
_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, device: str | None = None, model_id: str = _MODEL_ID):
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.mdl = AutoModel.from_pretrained(model_id)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.mdl.to(self.device).eval()
        self.dim = self.mdl.config.hidden_size
        self._cache: dict[tuple[str, bool], torch.Tensor] = {}

    @torch.inference_mode()
    def _encode(self, texts: list[str], is_query: bool, batch_size: int) -> torch.Tensor:
        prepped = [(_QUERY_PREFIX + t) if is_query else t for t in texts]
        out = []
        for i in range(0, len(prepped), batch_size):
            enc = self.tok(prepped[i:i + batch_size], padding=True, truncation=True,
                           max_length=512, return_tensors="pt").to(self.device)
            cls = self.mdl(**enc).last_hidden_state[:, 0]      # BGE pools the [CLS] token
            out.append(F.normalize(cls, p=2, dim=1).cpu())
        return torch.cat(out, 0)

    def embed(self, texts, is_query: bool = False, batch_size: int = 64) -> torch.Tensor:
        """Return an [n, d] tensor of L2-normalized embeddings (cached per (text, is_query))."""
        if isinstance(texts, str):
            texts = [texts]
        miss = [t for t in texts if (t, is_query) not in self._cache]
        if miss:
            uniq = list(dict.fromkeys(miss))                   # de-dup, preserve order
            vecs = self._encode(uniq, is_query, batch_size)
            for t, v in zip(uniq, vecs):
                self._cache[(t, is_query)] = v
        return torch.stack([self._cache[(t, is_query)] for t in texts])

    def cosine(self, queries, docs, is_query: bool = True) -> torch.Tensor:
        """[nq, nd] cosine matrix. `queries` embedded with the query prefix, `docs` as passages."""
        q = self.embed(queries, is_query=is_query)
        d = self.embed(docs, is_query=False)
        return q @ d.T

    def top_k(self, query: str, docs: list[str], k: int) -> list[int]:
        """Indices of the top-k docs by cosine to `query` (descending)."""
        if not docs:
            return []
        sims = self.cosine([query], docs)[0]
        return torch.topk(sims, min(k, len(docs))).indices.tolist()


_SINGLETON: Embedder | None = None


def get_embedder(device: str | None = None) -> Embedder:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = Embedder(device=device)
    return _SINGLETON


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    emb = Embedder()
    print(f"[embed] loaded {_MODEL_ID} (dim={emb.dim}) on {emb.device} in {time.perf_counter()-t0:.1f}s")
    docs = [
        "The patient's most recent serum potassium is 6.2 mmol/L (hyperkalemia).",
        "Sodium 140, chloride 104, bicarbonate 24 mEq/L on admission.",
        "The patient enjoys hiking and lives in Oregon.",
    ]
    q = "What is the patient's current potassium level?"
    sims = emb.cosine([q], docs)[0]
    print(f"[embed] query: {q!r}")
    for i, d in enumerate(docs):
        print(f"   {sims[i].item():+.3f}  {d}")
    order = emb.top_k(q, docs, 3)
    ok = order[0] == 0
    print(f"[embed] top-1 = doc {order[0]} ({'OK: potassium doc ranks first' if ok else 'UNEXPECTED'})")
    raise SystemExit(0 if ok else 1)
