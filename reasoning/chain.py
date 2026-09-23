"""REASONING | the answer chain — stations in cost order; each falls through when it cannot decide.

  1 dispatch -> 2 deterministic compute -> 3 focused packet + reader
  -> 4 coordination (coupled, conditional) -> 5 routed union + reader
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import deterministic as D
from .coordination import coordinate
from .dispatch import classify
from .reader import read


@dataclass
class Answer:
    text: str
    pred_letter: str = ""
    lane: str = "union"
    trace: dict = field(default_factory=dict)


def answer(cfg, mem, q, requesting, keep, broadened, registry):
    tq = float(q["checkpoint_visit"])
    facts = mem.facts_at(tq)
    kind = classify(q.get("question", ""))
    tr = {"dispatch": kind, "keep": sorted(keep), "requesting": requesting, "broadened": broadened}

    if cfg.det_tier and kind in ("extremum", "trend"):
        det = D.extremum_or_trend(q, facts)
        if det is not None:
            if isinstance(det, tuple):                       # ('MC', letter)
                return Answer(f"ANSWER: {det[1]}", det[1], "det", tr)
            return Answer(det, "", "det", tr)
    if cfg.det_tier and kind == "referral_followup":
        pkt = D.referral_packet(q, facts, mem.visit_owner)
        if pkt is not None:
            tr["packet_visits"] = pkt.count("[v")
            text, letter = read(cfg, q, pkt)
            return Answer(text, letter, "focused", tr)
    if cfg.det_tier and kind == "due_check":
        sc = D.due_scaffold(q, facts, mem.visit_owner)
        if sc is not None:
            text, letter = read(cfg, q, sc)
            return Answer(text, letter, "focused", tr)

    # coupled conditional station: a cross-service question the cheap stations could not settle
    if cfg.coordination and kind == "referral_followup" and len(keep) >= 2:
        parts, _tags = mem.partitions_at(tq)
        text, ncards = coordinate(cfg, q, keep, parts, mem.render)
        tr["ncards"] = ncards
        return Answer(text, "", "coordination", tr)

    pool, tags = mem.union_pool(keep, tq)
    ctx = mem.render(pool, tags)
    if len(ctx) // 4 > cfg.ctx_cap_tok:
        import pipeline.specialist_memory as SM
        ctx, _ = SM.relevance_rank(pool, q["question"], cfg.ctx_cap_tok, lambda t: len(t) // 4)
        tr["capped"] = True
    tr["ctx_tok"] = len(ctx) // 4
    text, letter = read(cfg, q, ctx)
    return Answer(text, letter, "union", tr)
