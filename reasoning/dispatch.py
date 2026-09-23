"""REASONING | question-shape classifier — SURFACE PATTERNS ONLY, no benchmark axis labels.

The det tier and the focused lanes trigger off these classes. Patterns were lifted from the validated
ours3 parsers; tests/test_medcache_reasoning.py reports the dispatch-vs-axis confusion on mm20."""
from __future__ import annotations

import re

_EXTREMUM = re.compile(r"\b(highest|lowest)\b.*\b(charted|value)", re.I)
_TREND = re.compile(r"[Bb]etween (\d{4}-\d{2}-\d{2}) and (\d{4}-\d{2}-\d{2}).*how did .* change", re.I | re.S)
_REFERRAL = re.compile(r"[Oo]n \d{4}-\d{2}-\d{2} my [A-Za-z &]+? doctor said", re.I)
_DUE_VISIT = re.compile(r"[Aa]t my [A-Za-z &]+? visit on \d{4}-\d{2}-\d{2}", re.I)
_DUE_EVENT = re.compile(r"([Oo]n \d{4}-\d{2}-\d{2} my [A-Za-z &]+? (team|doctor) said"
                        r"|[Mm]y [A-Za-z &]+? (team|doctor) told me on \d{4}-\d{2}-\d{2})", re.I)
_DUE_TAIL = re.compile(r"(book|follow.?up|[Cc]an I stop|[Aa]m I clear|is it time)", re.I)


def classify(question):
    q = question or ""
    if _EXTREMUM.search(q):
        return "extremum"
    if _TREND.search(q):
        return "trend"
    if _REFERRAL.search(q):
        return "referral_followup"
    if (_DUE_VISIT.search(q) or _DUE_EVENT.search(q)) and _DUE_TAIL.search(q):
        return "due_check"
    return "none"
