"""MEMORY | PatientMemory — the query-independent store (paper 4.2, prefix-cacheable).

Built once per patient from the Fact stream: overlap-owned partitions, validity-curated at any tq,
trajectory set, per-concept series index, active set. Query-time code only READS this object.
"""
from __future__ import annotations

import collections

from .ownership import owner_index
from .series import parse_iso
from .validity import curate, trajectory_concepts


class PatientMemory:
    def __init__(self, facts, visit_owner, cfg):
        self.cfg = cfg
        self.facts = facts
        self.visit_owner = visit_owner                      # {visit: service} (requesting-specialty lookup)
        self.key_first = owner_index(facts, overlap=cfg.overlap_ownership)
        self.traj = trajectory_concepts(facts, cfg.min_recur) if cfg.trajectory_rule else set()
        self.vocab = [k for k in self.key_first if len(k) >= 3 and not k[:1].isdigit()]
        self._cache = {}

    # ---- partitions -------------------------------------------------------------------------------
    def partitions_at(self, tq):
        if tq in self._cache:
            return self._cache[tq]
        owned = collections.defaultdict(list)
        for f in self.facts:
            if f.arrival_time > tq:
                continue
            if self.cfg.overlap_ownership:
                for s, t0 in self.key_first[f.keyword].items():
                    if t0 <= tq:
                        owned[s].append(f)
            else:
                owned[f.derivation["owner"]].append(f)
        parts, tags = {}, {}
        for s, fs in owned.items():
            parts[s], tg = curate(fs, tq, self.cfg, self.traj)
            tags.update(tg)
        self._cache[tq] = (parts, tags)
        return self._cache[tq]

    def active_set(self, tq):
        parts, _ = self.partitions_at(tq)
        return {s for s, fs in parts.items() if fs}

    # ---- rendering --------------------------------------------------------------------------------
    def render(self, pool, tags=None):
        tags = tags or {}
        return "\n".join(
            f"[v{int(f.arrival_time)} {f.event_date} {f.derivation['service']}] {f.text}"
            + ((" " + tags[f.id]) if f.id in tags else "")
            for f in sorted(pool, key=lambda f: (f.arrival_time, f.id)))

    def union_pool(self, keep, tq):
        parts, tags = self.partitions_at(tq)
        pool, seen = [], set()
        for s in sorted(keep):
            for f in parts.get(s, []):
                if f.id not in seen:
                    seen.add(f.id); pool.append(f)
        return pool, tags

    def facts_at(self, tq):
        return [f for f in self.facts if f.arrival_time <= tq]

    def checkpoint_date(self, q):
        return parse_iso(q.get("checkpoint_date") or "")
