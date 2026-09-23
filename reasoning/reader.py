"""REASONING | the single reader (paper 4.3.5) — attribution-first by default."""
from __future__ import annotations

import re

from ..llm import chat

_ANS = re.compile(r"ANSWER\s*:\s*[\(\*\s]*([A-D])", re.I)

SYS_NATIVE = ("You are a clinician answering a question about ONE patient. You have the patient's curated "
              "medical memory below as your ONLY source. Each line is one fact (visit number, date, service, "
              "content). Find the relevant facts and answer. If the memory does not contain the answer, say "
              "'not documented'.")
SYS_ATTR = ("You are a clinician answering a question about ONE patient. You have the patient's curated medical "
            "memory below as your ONLY source. Each line is one fact (visit number, date, service, content); "
            "lines tagged [highest/lowest/latest ... on record] are precomputed aggregates you can cite directly. "
            "Answer the question FIRST (Yes/No or the value), then the key evidence. If a fact belongs to a "
            "family member and the question asks about the patient, say No and state who it belongs to. Say "
            "'Not documented' ONLY when the memory holds nothing relevant.")


def opts_block(q):
    return "\n".join(f"({o['label']}) {o.get('content') or o.get('text')}" for o in q["options"])


def read(cfg, q, ctx):
    sysm = SYS_ATTR if cfg.attribution_prompt else SYS_NATIVE
    date = f"Today's date: {q['checkpoint_date']}."
    if q.get("options"):
        user = (f"PATIENT MEMORY:\n{ctx}\n\n{date}\n\nQUESTION:\n{q['question']}\n"
                f"{opts_block(q)}\n\nRespond with only 'ANSWER: <letter>'.")
        t = chat(cfg, sysm, user, cfg.mc_budget)
        m = _ANS.search(t)
        return t, (m.group(1).upper() if m else "")
    if cfg.attribution_prompt:
        tail = ("Answer the question first in one or two short sentences (Yes/No or the value, then the key "
                "evidence). If the record attributes the fact to a family member, answer No and say who has "
                "it. Only if nothing relevant is present, state the absence explicitly, e.g. "
                "'Not documented - there is no record of X in this chart.'")
    else:
        tail = "Answer in one or two short sentences. If the memory does not contain the answer, say 'not documented'."
    user = f"PATIENT MEMORY:\n{ctx}\n\n{date}\n\nQUESTION:\n{q['question']}\n\n{tail}"
    return chat(cfg, sysm, user, cfg.open_budget), ""
