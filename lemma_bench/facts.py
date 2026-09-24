"""MIMIC fact contract adapted from the original shared clinical Fact schema."""
from dataclasses import dataclass


@dataclass
class Fact:
    id: str
    text: str
    keyword: str
    synonyms: list[str]
    category: str
    arrival_time: float  # Hours from the patient's first admission.
    valid_start: float
    valid_end: float | None  # Next same-itemid measurement, or None.
    event_date: str
    derivation: dict | None = None
