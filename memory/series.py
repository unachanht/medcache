"""MEMORY | value-series index — dated (value, date) readings per concept, compound lines exploded.

The det tier computes over THIS index (extrema, deltas, trends). The two calibration lessons are encoded:
value tokens are bounded on BOTH sides (an unbounded regex ate ROC date prefixes: '1090604' -> 1090 made
every extremum wrong), and series-in-one-line facts ("PVR: 0 ml -->18 ml(111/10/5)-->750 ml(112/1/27)")
are exploded into individually dated readings.
"""
from __future__ import annotations

import datetime as dt
import re

_NUMU = re.compile(r"(?<![\d./-])(\d{1,4}(?:\.\d+)?)(?![\d/])")
_LEADDATE = re.compile(r"^\s*(?:\d{4}-\d{2}-\d{2}|\d{5,7}|\d{2,3}[./]\d{1,2}(?:[./]\d{1,2})?)\s*[::]?\s*")
_SUBREAD = re.compile(r"(\d{1,4}(?:\.\d+)?)\s*[a-zA-Z/%]*\s*\((\d{2,3})[./](\d{1,2})[./](\d{1,2})\)")
_ISO = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")


def _mk(y, m, d):
    try:
        return dt.date(int(y), int(m), int(d))
    except ValueError:
        return None


def roc(y, m, d):
    return _mk(int(y) + 1911, m, d)


def parse_iso(s):
    m = _ISO.search(s or "")
    return _mk(*m.groups()) if m else None


def fval(f):
    """First plausible measurement value in a fact line (date-shaped tokens excluded)."""
    tail = f.text.split(":", 1)[-1]
    stripped = re.sub(r"\([^)]*\)", " ", tail)
    stripped = _LEADDATE.sub("", stripped)
    stripped = re.sub(r"-->.*$", " ", stripped)
    m = _NUMU.search(stripped)
    if not m:
        return None
    v = float(m.group(1))
    return None if 1900 <= v <= 2100 else v


# LEGACY value parser (mm20_ours2.fval): used ONLY for aggregate hi/lo TAG selection, because the
# validated ours2/ours3 partitions were built with it. The det tier computes over readings()/fval — the
# CORRECTED parser. Two parsers is a documented legacy wart: collapse only with a re-benchmark.
_VAL_L = re.compile(r"(?<![\d/.-])(\d{1,4}(?:\.\d+)?)(?!\d*[/])")
_DATE_TOK_L = re.compile(r"^\d{6,}$|^\d{2,4}[-/]\d{1,2}")


def fval_legacy(f):
    tail = f.text.split(":", 1)[-1]
    for m in _VAL_L.finditer(tail):
        tok = m.group(1)
        if not _DATE_TOK_L.match(tok) and len(tok) <= 6:
            return float(tok)
    return None


def readings(facts, keys, tq_date=None):
    """Sorted, deduped (value, date) series for the matched concept keys, exploded from compound lines."""
    out = []
    for f in facts:
        if f.keyword not in keys:
            continue
        base = parse_iso(f.event_date)
        body = f.text.split(":", 1)[-1]
        for m in _SUBREAD.finditer(body):
            d = roc(m.group(2), m.group(3), m.group(4))
            if d:
                out.append((float(m.group(1)), d))
        v = fval(f)
        if v is not None and base:
            out.append((v, base))
    seen, ded = set(), []
    for v, d in sorted(out, key=lambda x: x[1]):
        if tq_date and d > tq_date:
            continue
        if 0 <= v <= 20000 and (v, d) not in seen:
            seen.add((v, d)); ded.append((v, d))
    return ded


def match_keys(phrase, keys, concept_aliases):
    """Question phrase -> the patient's matching concept keys (deterministic; alias registry-backed)."""
    ph = phrase.lower()
    hits = {k for k in keys if (len(k) >= 4 and k in ph)} | {k for k in keys if ph in k}
    for frag, als in concept_aliases.items():
        if frag in ph:
            for a in als:
                hits |= {k for k in keys if k == a or k.startswith(a + " ") or k.startswith(a + ":")
                         or (len(a) >= 4 and a in k)}
    if not hits:
        toks = set(re.findall(r"[a-z]{4,}", ph))
        hits = {k for k in keys if any(t in k for t in toks)}
    return hits
