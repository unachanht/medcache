"""FAITHFUL ports of the published memory baselines (Mem0 / Zep-Graphiti / MemGPT-Letta), on the local
stack (Qwen3-30B + a local bge-small embedder), replacing the BM25 *policy approximations* in archs.py.

Why: archs.{Mem0Style,ZepStyle,MemGPTStyle} drop each system's DEFINING mechanism (Mem0's LLM-managed
ADD/UPDATE/DELETE consolidation + semantic retrieval; Zep's bitemporal knowledge-graph edge invalidation;
MemGPT's recursive summarization + archival paging). A reviewer rightly calls those strawmen. These ports
reimplement the real algorithm of each — apples-to-apples on the SAME model + data, fully offline.

Each baseline exposes:
    build(facts)                      -> construct the memory store from a chronological Fact stream (LLM-heavy)
    context(query, budget, as_of)     -> (memory_block_text, seen_texts) to inject into the answer prompt
`seen_texts` is what the model actually sees (for W-grounded hallucination scoring). build() is the
expensive part (per-fact LLM calls for Mem0/Zep) — the runner caches built stores to disk and reuses them
across the our-method ablation, which is LLM-free.

Self-test (synthetic supersession stream, ~20 LLM calls):
    HF_HOME=/data/hf_home python baselines_faithful.py --gpu 3
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments"))

from embed import Embedder  # noqa: E402


# ----------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------
def _fact_text(f) -> str:
    return getattr(f, "text", str(f))


def _arrival(f) -> float:
    return float(getattr(f, "arrival_time", 0.0) or 0.0)


def _date(f) -> str:
    return getattr(f, "event_date", "") or ""


def _json_block(s: str):
    """Extract the first JSON object/array from an LLM reply (tolerates ```json fences / prose)."""
    s = re.sub(r"```(?:json)?", "", s)
    for open_c, close_c in (("[", "]"), ("{", "}")):
        i = s.find(open_c)
        if i == -1:
            continue
        depth = 0
        for j in range(i, len(s)):
            if s[j] == open_c:
                depth += 1
            elif s[j] == close_c:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[i:j + 1])
                    except json.JSONDecodeError:
                        break
    return None


def render_memories(texts: list[str]) -> str:
    return "\n".join(f"- {t}" for t in texts)


# ====================================================================================================
# Mem0 — LLM-managed consolidating memory (ADD / UPDATE / DELETE / NOOP) + semantic retrieval
# ====================================================================================================
class Mem0Faithful:
    """Mem0's two-phase loop (Chhikara et al., 2025): for each incoming observation, retrieve the most
    similar existing memories and let the LLM decide whether to ADD it, UPDATE/merge an existing memory,
    DELETE a contradicted one, or NOOP. Query time = semantic top-B over the consolidated store. The
    consolidation is the whole point: a new lab value should UPDATE (supersede) the old one, not pile up."""

    name = "mem0_faithful"
    UPDATE_PROMPT = (
        "You maintain a concise long-term memory about a patient. Here are the existing memories most "
        "related to a new observation (numbered):\n{related}\n\nNew observation ({date}): {obs}\n\n"
        "Decide how to integrate it. Output ONLY a JSON object:\n"
        '{{"op": "ADD"|"UPDATE"|"DELETE"|"NOOP", "target": <memory number or null>, "text": "<memory to store>"}}\n'
        "- ADD: genuinely new information -> store \"text\" as a new memory.\n"
        "- UPDATE: refines or SUPERSEDES an existing memory (e.g. a newer value of the same measurement) "
        "-> set target to its number; \"text\" replaces it.\n"
        "- DELETE: directly contradicts/invalidates memory <target>, nothing to keep -> target set, text \"\".\n"
        "- NOOP: redundant with an existing memory -> text \"\".")

    def __init__(self, backend, embedder: Embedder, k_related: int = 5, max_new: int = 120):
        self.b = backend
        self.emb = embedder
        self.k_related = k_related
        self.max_new = max_new
        self.mem: list[dict] = []          # {id, text, emb(tensor)}
        self._next = 0

    def _add(self, text: str):
        self.mem.append({"id": self._next, "text": text, "emb": self.emb.embed(text)[0]})
        self._next += 1

    def _related(self, text: str):
        if not self.mem:
            return []
        M = torch.stack([m["emb"] for m in self.mem])
        sims = (self.emb.embed(text)[0] @ M.T)
        idx = torch.topk(sims, min(self.k_related, len(self.mem))).indices.tolist()
        return idx

    def build(self, facts):
        for f in sorted(facts, key=_arrival):
            obs = _fact_text(f)
            rel_idx = self._related(obs)
            if not rel_idx:
                self._add(obs)
                continue
            related = "\n".join(f"[{n+1}] {self.mem[i]['text']}" for n, i in enumerate(rel_idx))
            reply, _ = self.b.generate(
                self.UPDATE_PROMPT.format(related=related, date=_date(f), obs=obs), max_new_tokens=self.max_new)
            d = _json_block(reply) or {}
            op = str(d.get("op", "ADD")).upper()
            txt = (d.get("text") or "").strip()
            tgt = d.get("target")
            tgt_i = rel_idx[tgt - 1] if isinstance(tgt, int) and 1 <= tgt <= len(rel_idx) else None
            if op == "UPDATE" and tgt_i is not None and txt:
                self.mem[tgt_i]["text"] = txt
                self.mem[tgt_i]["emb"] = self.emb.embed(txt)[0]
            elif op == "DELETE" and tgt_i is not None:
                self.mem.pop(tgt_i)
            elif op == "NOOP":
                pass
            else:                                          # ADD (default / unparsed)
                self._add(txt or obs)
        return self

    def context(self, query, budget: int, as_of: float | None = None):
        if not self.mem:
            return "", []
        M = torch.stack([m["emb"] for m in self.mem])
        sims = (self.emb.embed(query, is_query=True)[0] @ M.T)
        idx = torch.topk(sims, min(budget, len(self.mem))).indices.tolist()
        texts = [self.mem[i]["text"] for i in idx]
        return render_memories(texts), texts

    def dump(self):
        return {"texts": [m["text"] for m in self.mem]}

    def restore(self, state, facts=None):
        self.mem, self._next = [], 0
        for t in state["texts"]:
            self._add(t)                                   # re-embeds (cheap) — no tensors on disk
        return self


# ====================================================================================================
# Zep / Graphiti — bitemporal knowledge graph: LLM edge extraction + temporal invalidation + retrieval
# ====================================================================================================
class ZepFaithful:
    """Graphiti's temporal-KG model (Rasmussen et al., 2025): each episode is parsed by the LLM into
    entity-relationship EDGES carrying a valid-time; when a new edge shares an entity+relation with an
    existing one but a different value, the prior edge is INVALIDATED (invalid_at set) rather than deleted.
    Retrieval returns edges VALID at the query's reference time, ranked by semantic similarity. The
    bitemporal invalidation is exactly the supersession mechanism the BM25 ZepStyle approximation lacked."""

    name = "zep_faithful"
    EXTRACT_PROMPT = (
        "Extract the factual relationships in this clinical observation as subject-predicate-object triples.\n"
        "Observation ({date}): {obs}\n\nOutput ONLY a JSON list, e.g. "
        '[{{"subject":"patient","predicate":"serum potassium","object":"6.2 mmol/L"}}]. '
        "Use a CANONICAL predicate (the measurement/attribute name); keep one triple per distinct attribute.")

    def __init__(self, backend, embedder: Embedder, max_new: int = 140):
        self.b = backend
        self.emb = embedder
        self.max_new = max_new
        self.edges: list[dict] = []        # {subj, pred, obj, valid_at, invalid_at, text, emb}

    def _key(self, subj, pred):
        return (subj.strip().lower(), pred.strip().lower())

    def build(self, facts):
        for f in sorted(facts, key=_arrival):
            t = _arrival(f)
            reply, _ = self.b.generate(
                self.EXTRACT_PROMPT.format(date=_date(f), obs=_fact_text(f)), max_new_tokens=self.max_new)
            triples = _json_block(reply) or []
            if isinstance(triples, dict):
                triples = [triples]
            for tr in triples:
                if not isinstance(tr, dict):
                    continue
                subj, pred, obj = (str(tr.get(x, "")).strip() for x in ("subject", "predicate", "object"))
                if not (pred and obj):
                    continue
                k = self._key(subj or "patient", pred)
                for e in self.edges:                        # temporal invalidation of the prior value
                    if e["invalid_at"] is None and self._key(e["subj"], e["pred"]) == k \
                            and e["obj"].strip().lower() != obj.strip().lower() and e["valid_at"] <= t:
                        e["invalid_at"] = t
                text = f"{subj or 'patient'} — {pred}: {obj} (as of {_date(f)})"
                self.edges.append({"subj": subj or "patient", "pred": pred, "obj": obj,
                                   "valid_at": t, "invalid_at": None, "text": text,
                                   "emb": self.emb.embed(text)[0]})
        return self

    def context(self, query, budget: int, as_of: float | None = None):
        tau = float("inf") if as_of is None else as_of
        valid = [e for e in self.edges if e["valid_at"] <= tau and (e["invalid_at"] is None or e["invalid_at"] > tau)]
        if not valid:
            return "", []
        M = torch.stack([e["emb"] for e in valid])
        sims = (self.emb.embed(query, is_query=True)[0] @ M.T)
        idx = torch.topk(sims, min(budget, len(valid))).indices.tolist()
        texts = [valid[i]["text"] for i in idx]
        return render_memories(texts), texts

    def dump(self):
        return {"edges": [{k: e[k] for k in ("subj", "pred", "obj", "valid_at", "invalid_at", "text")}
                          for e in self.edges]}

    def restore(self, state, facts=None):
        self.edges = []
        for e in state["edges"]:
            self.edges.append({**e, "emb": self.emb.embed(e["text"])[0]})
        return self


# ====================================================================================================
# MemGPT / Letta — main context (recent) + recursive summary of overflow + archival semantic paging
# ====================================================================================================
class MemGPTFaithful:
    """MemGPT (Packer et al., 2023): a fixed main context holds recent events; when it overflows, the
    evicted older events are RECURSIVELY SUMMARIZED into a running summary; an archival store holds
    everything and is PAGED IN by similarity at query time (the function-call retrieval). Context served =
    recursive summary + archival hits for this query + the recent main-context window. The recursive
    summary + archival paging are what the single-summary MemGPTStyle approximation omitted."""

    name = "memgpt_faithful"
    SUMM_PROMPT = ("Update the running summary of a patient's earlier records. Keep it concise but PRESERVE "
                   "the most recent value/date of each distinct measurement.\n\nPrior summary:\n{prior}\n\n"
                   "New earlier records to fold in:\n{chunk}\n\nUpdated summary:")

    def __init__(self, backend, embedder: Embedder, main_frac: float = 0.5, archival_frac: float = 0.4,
                 chunk: int = 20, max_new: int = 300):
        self.b = backend
        self.emb = embedder
        self.main_frac = main_frac          # fraction of budget kept as verbatim recent context
        self.archival_frac = archival_frac  # fraction reserved for query-time archival paging
        self.chunk = chunk
        self.max_new = max_new
        self.facts: list = []
        self.summary = ""

    def build(self, facts, budget: int = 60):
        self.facts = sorted(facts, key=_arrival)
        n_main = max(1, int(budget * self.main_frac))
        older = self.facts[:-n_main] if len(self.facts) > n_main else []
        for i in range(0, len(older), self.chunk):          # recursive summarization of the overflow
            chunk = "\n".join(f"- {_fact_text(g)}" for g in older[i:i + self.chunk])
            self.summary, _ = self.b.generate(
                self.SUMM_PROMPT.format(prior=self.summary or "(none)", chunk=chunk), max_new_tokens=self.max_new)
        self._arch_emb = self.emb.embed([_fact_text(g) for g in self.facts]) if self.facts else None
        return self

    def context(self, query, budget: int, as_of: float | None = None):
        n_main = max(1, int(budget * self.main_frac))
        n_arch = max(0, int(budget * self.archival_frac))
        recent = self.facts[-n_main:]
        recent_set = set(id(g) for g in recent)
        seen, block = [], []
        if self.summary:
            block.append(f"[Recursive summary of earlier records]\n{self.summary}")
            seen.append(self.summary)
        if n_arch and self._arch_emb is not None:           # archival paging by similarity
            sims = (self.emb.embed(query, is_query=True)[0] @ self._arch_emb.T)
            order = torch.argsort(sims, descending=True).tolist()
            paged = [self.facts[i] for i in order if id(self.facts[i]) not in recent_set][:n_arch]
            if paged:
                block.append("[Retrieved from archival memory]\n"
                             + render_memories([_fact_text(g) for g in paged]))
                seen += [_fact_text(g) for g in paged]
        block.append("[Recent records]\n" + render_memories([_fact_text(g) for g in recent]))
        seen += [_fact_text(g) for g in recent]
        return "\n\n".join(block), seen

    def dump(self):
        return {"summary": self.summary}

    def restore(self, state, facts=None):
        self.summary = state.get("summary", "")
        self.facts = sorted(facts or [], key=_arrival)     # facts re-supplied by the loader (deterministic)
        self._arch_emb = self.emb.embed([_fact_text(g) for g in self.facts]) if self.facts else None
        return self


FAITHFUL = {"mem0": Mem0Faithful, "zep": ZepFaithful, "memgpt": MemGPTFaithful}


# ----------------------------------------------------------------------------------------------------
# self-test: a synthetic supersession stream — does each baseline surface the CURRENT potassium?
# ----------------------------------------------------------------------------------------------------
def _selftest(gpu: int):
    import types
    from _model import Qwen3Backend  # noqa: E402

    def F(text, t, date):
        return types.SimpleNamespace(text=text, arrival_time=t, event_date=date, valid_end=None, keyword="")

    facts = [
        F("Serum potassium 4.1 mmol/L (normal).", 0.0, "2180-01-01"),
        F("Serum sodium 140 mEq/L.", 0.1, "2180-01-02"),
        F("Serum potassium 5.0 mmol/L.", 0.5, "2180-02-01"),
        F("Hemoglobin A1c 7.2%.", 0.7, "2180-02-15"),
        F("Serum potassium 6.2 mmol/L (hyperkalemia).", 1.0, "2180-03-01"),  # CURRENT potassium
        F("Serum creatinine 1.1 mg/dL.", 1.1, "2180-03-02"),
    ]
    query = "What is the patient's most recent serum potassium?"
    backend = Qwen3Backend(gpu=gpu)
    print(f"[selftest] backend {backend.name} loaded\n", flush=True)
    emb = Embedder(device=backend.m.device.type if backend.m.device.type == "cuda" else None)

    for key, cls in FAITHFUL.items():
        bl = cls(backend, emb)
        bl.build(facts) if key != "memgpt" else bl.build(facts, budget=4)
        block, seen = bl.context(query, budget=4, as_of=None)
        print(f"===== {bl.name} =====")
        if key == "mem0":
            print("  store:", [m["text"] for m in bl.mem])
        elif key == "zep":
            print("  edges:", [(e["text"], "INVALID" if e["invalid_at"] is not None else "valid") for e in bl.edges])
        print("  retrieved context:\n   " + block.replace("\n", "\n   "))
        has_curr = "6.2" in block
        print(f"  -> surfaces CURRENT potassium 6.2? {'YES' if has_curr else 'NO'}\n", flush=True)
    print("[selftest done]")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()
    raise SystemExit(_selftest(args.gpu))
