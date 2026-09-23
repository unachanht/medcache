"""EVAL | benchmark scoring: MC by letter, abstain-gold deterministic, else LLM judge — WITH A CANARY.
The canary (a known-match pair) runs at start and every 200 judge calls; a failing canary aborts the run
instead of silently zeroing judged axes (the 2026-09-22 judge-death incident, institutionalized)."""
from __future__ import annotations

import re
import threading

from ..llm import chat

JSYS = ("Judge whether CANDIDATE matches GOLD in meaning for this patient. Ignore wording/format; match "
        "the core clinical fact; same MC option = match. A NON-ANSWER ('unknown', 'no record provided', "
        "'cannot determine') NEVER matches, not even a 'not documented' gold. A 'not documented' gold is "
        "matched ONLY by an explicit assertion of absence. Return ONLY JSON.")
_ABSTAIN = re.compile(r"not documented|no record|not mentioned|never documented|no documentation", re.I)
_N = [0]
_L = threading.Lock()


class JudgeDeadError(RuntimeError):
    pass


def _canary(cfg):
    usr = ("QUESTION: What was the highest value?\nGOLD: The highest was 42 on 2020-01-01.\n"
           "CANDIDATE: The highest value was 42, on 2020-01-01.\n\n{\"match\": true|false}")
    t = chat(cfg, JSYS, usr, 16, kind="judge")
    if not re.search(r'"match"\s*:\s*true', t or "", re.I):
        raise JudgeDeadError(f"judge canary failed (reply {t!r}) — aborting instead of zeroing judged axes")


def judge(cfg, q, cand):
    with _L:
        _N[0] += 1
        n = _N[0]
    if n == 1 or n % 200 == 0:
        _canary(cfg)
    usr = f"QUESTION: {q['question']}\nGOLD: {q['answer']}\nCANDIDATE: {cand}\n\n{{\"match\": true|false}}"
    t = chat(cfg, JSYS, usr, 16, kind="judge")
    return bool(re.search(r'"match"\s*:\s*true', t or "", re.I))


def score(cfg, q, ans):
    """Benchmark-native protocol over an Answer."""
    if q.get("options"):
        gold = next((o["label"] for o in q["options"] if o.get("is_correct")), None)
        return (ans.pred_letter == gold) if gold else False
    cand = (ans.text or "").strip()
    abst = bool(_ABSTAIN.search(cand))
    if q.get("answer_type") == "abstain":
        return True if abst else judge(cfg, q, cand)
    if abst and len(cand) < 80:
        return False
    return judge(cfg, q, cand)
