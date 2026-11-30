"""Named, reproducible task sets for screening strategies, and sharding them across machines.

quick    8 tasks: 1 per cutoff age, the first of each cutoff's screen tasks (rules out clear losers fast)
screen  24 tasks: the notebook's 10 pilot children (dev split, seed 0), 3 tasks per cutoff age, picked by hash
pilot   77 tasks: every main task of those 10 children (the dev pilot)
dev     all main tasks of the dev split (34 children)
test    all main tasks of the test split (102 children); run each final method on it once
crossing  test tasks whose targets cross the 24-month WHO/CDC switch (scored separately)
control   main test tasks of a fixed 30-child subset (seed 4); control_tasks() perturbs this list for the
          noise and shuffled-history controls BEFORE any sharding, so every machine gets identical tasks

"Main" = not crossing the 24-month WHO/CDC switch, as in the notebook. Nothing here is random at run time, so every
machine builds the same list.
"""
from __future__ import annotations

import hashlib

import numpy as np

from evaluation.tasks import Task, add_noise, build_tasks, shuffle_histories

TASK_SETS = ("quick", "screen", "pilot", "dev", "test", "crossing", "control")
PILOT_CHILDREN = 10
SCREEN_PER_CUTOFF = 3
CONTROL_CHILDREN, CONTROL_SEED = 30, 4
NOISE_HEIGHT_SD_CM, NOISE_WEIGHT_SD_KG, NOISE_SEED = 1.0, 0.3, 1   # same settings as the notebook's noise control
SHUFFLE_SEED = 2
CONTROLS = ("noise", "shuffled")


def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def main_tasks(split: str) -> list[Task]:
    return [t for t in build_tasks(include_crossing=True) if t.split == split and not t.crosses_24m]


def pilot_children() -> list[str]:
    """Same choice as the notebook (section 3): 10 dev children, numpy default_rng(0)."""
    kids = sorted({t.child_id for t in build_tasks(include_crossing=True) if t.split == "dev"})
    return sorted(np.random.default_rng(0).choice(kids, size=min(PILOT_CHILDREN, len(kids)), replace=False))


def control_children(split: str = "test") -> list[str]:
    kids = sorted({t.child_id for t in main_tasks(split)})
    return sorted(np.random.default_rng(CONTROL_SEED).choice(kids, size=min(CONTROL_CHILDREN, len(kids)), replace=False))


def control_tasks(kind: str, split: str = "test") -> list[Task]:
    """The perturbed control tasks, built from the whole fixed subset in one deterministic pass. Shard AFTER this."""
    kids = set(control_children(split))
    base = [t for t in main_tasks(split) if t.child_id in kids]
    if kind == "noise":
        return add_noise(base, NOISE_HEIGHT_SD_CM, NOISE_WEIGHT_SD_KG, seed=NOISE_SEED)
    if kind == "shuffled":
        return shuffle_histories(base, seed=SHUFFLE_SEED)
    raise ValueError(f"unknown control {kind!r}; choose from {CONTROLS}")


def task_set(name: str) -> list[Task]:
    if name in ("dev", "test"):
        return main_tasks(name)
    if name == "crossing":
        return [t for t in build_tasks(include_crossing=True) if t.split == "test" and t.crosses_24m]
    if name == "control":
        kids = set(control_children("test"))
        return [t for t in main_tasks("test") if t.child_id in kids]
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
