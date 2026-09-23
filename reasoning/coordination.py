"""REASONING | §4.3.6 conditional coupled path (default ON): per-owner specialist assessments -> a
coordinating reader integrates. Reserved for coupled decisions the cheaper stations could not settle —
NOT per-query MAS (Finding 3: coordination is a minor conditional component)."""
from __future__ import annotations

from ..llm import chat
from .reader import SYS_ATTR


def coordinate(cfg, q, keep, parts, render):
    cards = []
    for s in sorted(keep):
        pool = parts.get(s) or []
        if not pool:
            continue
        user = (f"PATIENT MEMORY ({s}):\n{render(pool)}\n\nToday's date: {q['checkpoint_date']}.\n"
                f"You are the {s} specialist. Give a 1-2 line assessment relevant to: {q['question']}\n"
                "Quote the exact visit dates and findings from your memory. Format: 'ASSESSMENT: <view>'.")
        cards.append((s, chat(cfg, SYS_ATTR, user, 160)))
    a = "\n".join(f"- {s}: {t}" for s, t in cards)
    user = ("You are the coordinating physician. Integrate the specialist assessments and answer.\n"
            f"Specialist assessments:\n{a}\n\nToday's date: {q['checkpoint_date']}.\nQUESTION:\n"
            f"{q['question']}\n\nAnswer in one or two short sentences. If the assessments do not contain "
            "the answer, state the absence explicitly.")
    return chat(cfg, "", user, cfg.open_budget), len(cards)
