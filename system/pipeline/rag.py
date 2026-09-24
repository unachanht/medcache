"""Factorized-RAG baseline for the cache-vs-RAG comparison (fairness-controlled, two layers).

Each expert RETRIEVES its guideline context at runtime (no cached prefix) instead of holding a fixed compiled
module. The comparison MUST be split so a reviewer cannot attribute a MedCache win to hand-compression:

  Factorized-RAG-Compact  — corpus = the SAME hand-authored modules, POOLED. Retrieval must find the right
                            criterion's chunks among all of them. INFORMATION-MATCHED control: isolates pure
                            retrieval/runtime-assembly overhead. Corpus is tiny -> expect a near-null
                            efficiency gap; that negative is HONEST.
  Factorized-RAG-Full     — corpus = the real, full guideline (per criterion). Natural-system comparison vs a
                            MedCache module COMPILED FROM THE SAME guideline. Report retrieval recall,
                            retrieved tokens, TTFT, prefill, accuracy. (Do NOT use the 172k synthetic tiling
                            as the 'full corpus'; this layer waits on a real >page guideline.)

Attribution the systems enable:
  RAG-Compact -> MedCache-Fresh : retrieval/runtime-assembly difference
  MedCache-Fresh -> MedCache-Warm: pure APC benefit
  RAG-Full -> MedCache-Fresh    : knowledge compilation/selection benefit
  RAG-Full -> MedCache-Warm     : full-system benefit

Retrievers: BM25 now (reuses archs._BM25); dense / hybrid / cross-encoder rerank are the sweep (add via the
Retriever protocol). Retrieval is on the fixed criterion QUESTION (patient-independent), so a real RAG system
would still re-assemble+re-prefill per query -> the harness calls it FRESH (no APC) to model that honestly.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from archs import _BM25, _tokenize  # noqa: E402


def chunk_corpus(modules, chunk_tokens=48, ntok=None):
    """Split each module into ~chunk_tokens chunks (line-grouped). Returns [(chunk_text, source_criterion)].
    `ntok` is a token counter; defaults to a whitespace proxy for offline tests."""
    ntok = ntok or (lambda s: len(s.split()))
    chunks = []
    for crit, text in modules.items():
        lines = [ln for ln in re.split(r"\n+", text) if ln.strip()]
        cur, cur_tok = [], 0
        for ln in lines:
            lt = ntok(ln)
            if cur and cur_tok + lt > chunk_tokens:
                chunks.append((" ".join(cur), crit)); cur, cur_tok = [], 0
            cur.append(ln.strip()); cur_tok += lt
        if cur:
            chunks.append((" ".join(cur), crit))
    return chunks


class BM25Retriever:
    def __init__(self, chunks):
        self.chunks = chunks                                  # [(text, source)]
        self._bm = _BM25([_tokenize(t) for t, _ in chunks])

    def retrieve(self, query, token_budget, ntok):
        """Top chunks by BM25 for `query`, greedily filled to token_budget. Returns
        (context_text, retrieved_sources, retrieved_tokens, retrieval_latency_s)."""
        t0 = time.perf_counter()
        order = self._bm.top_k(query, len(self.chunks))       # all chunks, ranked
        picked, sources, tok = [], [], 0
        for i in order:
            text, src = self.chunks[i]
            nt = ntok(text)
            if picked and tok + nt > token_budget:
                break
            picked.append(text); sources.append(src); tok += nt
        return "\n".join(picked), sources, tok, time.perf_counter() - t0


def retrieval_recall(sources, gold_criterion):
    """Did retrieval surface at least one chunk from the correct criterion's guideline?"""
    return 1.0 if gold_criterion in sources else 0.0


def need_query(task, cues=""):
    """Task + patient-conditioned retrieval query. Uses guideline vocabulary (task.clause_query) + auto-extracted
    patient CUES only — never a gold label, required-clause id, or a finished applicability conclusion (that
    would make the retrieval variation oracle-manufactured)."""
    q = f"Clinical task: {task.question}\nGuideline focus: {task.clause_query}"
    return q + (f"\nRelevant patient cues: {cues}" if cues else "")


def retrieve_for_need(retriever, task, cues, token_budget, ntok, canonical=True):
    """Retrieve guideline clauses for one clinical need. Returns (prefix_text, chunk_ids, tokens, latency_s).

    canonical=True re-sorts the retrieved chunks into a stable document order and concatenates their bytes, so
    the SAME retrieved set always yields the SAME prefix bytes -> maximal exact-prefix APC reuse. This is
    deliberately the STRONGEST cache setup for RAG: identical need -> identical prefix -> APC hit. Prefix
    cardinality then grows ONLY because the retrieved SET genuinely varies with task/patient — which is exactly
    the question. (score-order is offered too, for RAG-ScoreOrder vs RAG-CanonicalOrder.)"""
    ctx, ids, tok, lat = retriever.retrieve(need_query(task, cues), token_budget, ntok)
    if not canonical:
        return ctx, tuple(ids), tok, lat
    id2text = {cid: t for t, cid in retriever.chunks}
    uid = sorted(set(ids))                                      # canonical (document) order, de-duplicated
    text = "\n".join(id2text[c] for c in uid)
    return text, tuple(uid), ntok(text), lat


def retrieve_query(retriever, query, token_budget, ntok, canonical=True):
    """Retrieve for an arbitrary query string (canonical-order = strongest APC reuse). Used for CUE-PRIMARY
    patient-conditioned RAG, where the query is led by the patient's findings so retrieval genuinely tracks the
    patient (the fair strong form; a fixed-task query that merely appends cues under-weights them)."""
    ctx, ids, tok, lat = retriever.retrieve(query, token_budget, ntok)
    if not canonical:
        return ctx, tuple(ids), tok, lat
    id2text = {cid: t for t, cid in retriever.chunks}
    uid = sorted(set(ids))
    text = "\n".join(id2text[c] for c in uid)
    return text, tuple(uid), ntok(text), lat


def make_retriever(kind, chunks):
    if kind == "bm25":
        return BM25Retriever(chunks)
    raise NotImplementedError(f"retriever '{kind}' not wired yet (sweep: dense / hybrid / rerank)")


# --- RAG-Full corpus (real guideline; gitignored local artifact) ------------------------------------------
CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "guideline_sources" / "kdigo_2012"


def load_corpus_jsonl(path=None):
    """Load the RAG-Full corpus. Returns (chunks[(text,chunk_id)], meta{chunk_id:{page,heading}}), or
    (None, None) if the corpus is ABSENT -> the harness must mark Factorized-RAG-Full NOT_RUN and must NOT
    silently fall back to the compact corpus."""
    p = Path(path or (CORPUS_DIR / "rag_full_chunks.jsonl"))
    if not p.is_file():
        return None, None
    rows = [__import__("json").loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    chunks = [(r["text"], r["chunk_id"]) for r in rows]
    meta = {r["chunk_id"]: {"page": r["page"], "heading": r.get("heading")} for r in rows}
    return chunks, meta


# --- clause-level retrieval metrics (SCORER-ONLY; the runtime retriever must NEVER read required clauses) --
# Keyword matchers that identify the corpus chunks carrying each REQUIRED clause for creatinine staging.
KDIGO_CR_REQUIRED_CLAUSES = {
    "def_48h": r"0\.3\s*mg|26\.5|48[\s-]*h(our|r)?",
    "def_7d": r"1\.5[\s-]*(times|fold|x)|1\.5-fold|baseline",
    "staging": r"stage\s*[123]|threefold|3\.0[\s-]*(times|fold)|two[\s-]*fold",
}


def required_clause_ids(chunks, clause_patterns=None):
    """SCORER-ONLY. {clause_name: set(chunk_ids whose text matches)}. Defines the gold 'required clauses'."""
    clause_patterns = clause_patterns or KDIGO_CR_REQUIRED_CLAUSES
    out = {}
    for name, pat in clause_patterns.items():
        rx = re.compile(pat, re.I)
        out[name] = {cid for text, cid in chunks if rx.search(text)}
    return out


def clause_metrics(retrieved_ids, required_by_clause, tok_by_id):
    """SCORER-ONLY. clause_recall / all_required / retrieved_tokens / irrelevant_token_ratio for one retrieval."""
    retrieved = set(retrieved_ids)
    present = {n: ids for n, ids in required_by_clause.items() if ids}
    hit = {n: bool(retrieved & ids) for n, ids in present.items()}
    required_any = set().union(*present.values()) if present else set()
    r_tok = sum(tok_by_id.get(c, 0) for c in retrieved)
    rel_tok = sum(tok_by_id.get(c, 0) for c in (retrieved & required_any))
    return {"clause_recall": round(sum(hit.values()) / max(len(hit), 1), 3),
            "all_required_recall": 1.0 if hit and all(hit.values()) else 0.0,
            "retrieved_tokens": r_tok,
            "irrelevant_token_ratio": round(1 - rel_tok / r_tok, 3) if r_tok else 0.0}


def retrieval_miss_clinical_error(prediction_correct, all_required_recall):
    """SCORER-ONLY. A retrieval-miss clinical error = wrong prediction AND a required clause was missing.
    (The caller also tracks 'retrieval miss but still correct' so not every error is blamed on retrieval.)"""
    return 1.0 if (not prediction_correct and all_required_recall < 1.0) else 0.0
