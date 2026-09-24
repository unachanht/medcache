"""Shared clinical fact schema for the MIMIC and eICU paper experiments.

Time values are hours relative to the patient record origin.
"""
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Fact:
    id: str
    text: str
    keyword: str
    synonyms: list[str]
    category: str
    arrival_time: float
    valid_start: float
    valid_end: float | None
    event_date: str
    derivation: dict | None = None


def make_fact(fid, text, keyword, category, t, valid_end=None, status="active"):
    """Wrap a source medication or note in the shared fact contract."""
    return Fact(id=fid, text=text, keyword=keyword, synonyms=[], category=category,
                arrival_time=t, valid_start=t, valid_end=valid_end, event_date=str(t),
                derivation={"concept": keyword, "status": status})
