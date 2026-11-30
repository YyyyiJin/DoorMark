"""Named, reproducible task sets for screening strategies, and sharding them across machines.

quick    8 tasks: 1 per cutoff age, the first of each cutoff's screen tasks (rules out clear losers fast)
screen  24 tasks: the notebook's 10 pilot children (dev split, seed 0), 3 tasks per cutoff age, picked by hash
pilot   77 tasks: every main task of those 10 children (the dev pilot)
dev     all main tasks of the dev split (34 children)
test    all main tasks of the test split (102 children); run each final method on it once

"Main" = not crossing the 24-month WHO/CDC switch, as in the notebook. Nothing here is random at run time, so every
machine builds the same list.
"""
from __future__ import annotations

import hashlib

import numpy as np

from evaluation.tasks import Task, build_tasks

TASK_SETS = ("quick", "screen", "pilot", "dev", "test")
PILOT_CHILDREN = 10
SCREEN_PER_CUTOFF = 3


def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def main_tasks(split: str) -> list[Task]:
    return [t for t in build_tasks(include_crossing=True) if t.split == split and not t.crosses_24m]


def pilot_children() -> list[str]:
    """Same choice as the notebook (section 3): 10 dev children, numpy default_rng(0)."""
    kids = sorted({t.child_id for t in build_tasks(include_crossing=True) if t.split == "dev"})
    return sorted(np.random.default_rng(0).choice(kids, size=min(PILOT_CHILDREN, len(kids)), replace=False))


def task_set(name: str) -> list[Task]:
    if name in ("dev", "test"):
        return main_tasks(name)
    kids = set(pilot_children())
    pilot = [t for t in main_tasks("dev") if t.child_id in kids]
    if name == "pilot":
        return pilot
    if name in ("screen", "quick"):
        per = SCREEN_PER_CUTOFF if name == "screen" else 1
        out = []
        for c in sorted({t.cutoff_months for t in pilot}):
            at = sorted((t for t in pilot if t.cutoff_months == c), key=lambda t: _h(t.task_id))
            out += at[:per]
        return out
    raise ValueError(f"unknown task set {name!r}; choose from {TASK_SETS}")


def shard(tasks: list[Task], index: int, count: int) -> list[Task]:
    """Shard `index` (1-based) of `count`, by child, so one child's tasks stay on one machine."""
    if not 1 <= index <= count:
        raise ValueError("shard index must be between 1 and count")
    return [t for t in tasks if _h(t.child_id) % count == index - 1]
