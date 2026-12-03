"""Build forecasting tasks from the Berkeley Growth Study (sitar::berkeley).

A task = (child, cutoff age). The method sees every measurement up to and including the cutoff,
and must forecast height and weight at the real follow-up visits closest to cutoff + 6 and + 12 months
(a visit counts if it lies within +/- 1.2 months of the target). Anything after the cutoff is hidden.

Main set: cutoff and targets on the same side of 24 months (single reference).
Hard subset: tasks whose targets cross 24 months (WHO -> CDC switch). Reported separately.
"""
from __future__ import annotations

import csv
import hashlib
import random
from dataclasses import dataclass, field, replace
from pathlib import Path

from growth import growth_ref as gr

DATA = Path(__file__).resolve().parents[1] / "data" / "berkeley.csv"
DEFAULT_CUTOFFS_YEARS = (0.75, 1.25, 4, 7, 10, 12, 14, 16)
CROSSING_CUTOFFS_YEARS = (1.5, 1.75)
HORIZONS_MONTHS = (6, 12)
TOLERANCE_MONTHS = 1.2
CUTOFF_TOLERANCE_MONTHS = 0.6   # the last visible visit must be this close to the cutoff
DEV_FRACTION = 0.3


@dataclass
class Task:
    task_id: str
    child_id: str
    sex: str
    cutoff_months: float
    history: list[dict]
    targets: list[dict] = field(default_factory=list)  # {horizon, age_months, height_cm, weight_kg}
    crosses_24m: bool = False
    split: str = "test"

    @property
    def target_ages(self) -> list[float]:
        return [t["age_months"] for t in self.targets]


def load_children(path: Path = DATA) -> dict[str, dict]:
    if not path.exists():
        raise RuntimeError(f"{path.name} not found: the data files are not in the repository; build them once with: "
                           "cd backend && ../.venv/bin/python data_prep.py")
    kids: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            k = kids.setdefault(row["id"], {"id": row["id"], "sex": row["sex"], "records": []})
            h = float(row["height"]) if row["height"] not in ("", "NA") else None
            w = float(row["weight"]) if row["weight"] not in ("", "NA") else None
            if h is None and w is None:
                continue
            k["records"].append({"age_months": round(float(row["age"]) * 12, 2), "height_cm": h, "weight_kg": w})
    for k in kids.values():
        k["records"].sort(key=lambda r: r["age_months"])
    return kids


def split_of(child_id: str) -> str:
    h = int(hashlib.sha256(child_id.encode()).hexdigest(), 16) % 1000
    return "dev" if h < DEV_FRACTION * 1000 else "test"


def _history_at(records: list[dict], cutoff_months: float) -> list[dict] | None:
    """The records up to the cutoff, or None when there is no visit at the cutoff."""
    hist = [r for r in records if r["age_months"] <= cutoff_months + 1e-6]
    if not hist or abs(hist[-1]["age_months"] - cutoff_months) > CUTOFF_TOLERANCE_MONTHS:
        return None
    return hist


def build_tasks(cutoffs_years=DEFAULT_CUTOFFS_YEARS, include_crossing: bool = False) -> list[Task]:
    kids = load_children()
    cutoffs = list(cutoffs_years) + (list(CROSSING_CUTOFFS_YEARS) if include_crossing else [])
    tasks = []
    for cid, kid in kids.items():
        recs = kid["records"]
        for cy in cutoffs:
            cm = cy * 12
            hist = _history_at(recs, cm)
            if not hist or not any(r["height_cm"] for r in hist) or not any(r["weight_kg"] for r in hist):
                continue
            targets = []
            for h in HORIZONS_MONTHS:
                want = cm + h
                if want > gr.MAX_AGE_M:   # the CDC reference ends at 20 years
                    continue
                cands = [r for r in recs if r["age_months"] > cm + 1e-6 and abs(r["age_months"] - want) <= TOLERANCE_MONTHS]
                if not cands:
                    continue
                r = min(cands, key=lambda r: abs(r["age_months"] - want))
                if r["height_cm"] is None and r["weight_kg"] is None:
                    continue
                targets.append({"horizon": h, "age_months": r["age_months"],
                                "height_cm": r["height_cm"], "weight_kg": r["weight_kg"]})
            if not targets:
                continue
            crosses = any((cm < gr.SWITCH_AGE_M) != (t["age_months"] < gr.SWITCH_AGE_M) for t in targets)
            if crosses and not include_crossing:
                continue
            tasks.append(Task(task_id=f"{cid}@{cy:g}y", child_id=cid, sex=kid["sex"], cutoff_months=cm,
                              history=hist, targets=targets, crosses_24m=crosses, split=split_of(cid)))
    return tasks


ADULT_CUTOFFS_YEARS = (2, 4, 6, 8, 10, 12, 14)
ADULT_AGE_MONTHS = 216  # 18 years


def build_adult_tasks(cutoffs_years=ADULT_CUTOFFS_YEARS) -> list[Task]:
    """Supplementary experiment: forecast height at 18 years from the history up to an earlier cutoff.
    `horizon` is the forecast distance in months (e.g. 168 for a cutoff at 4 years)."""
    kids = load_children()
    tasks = []
    for cid, kid in kids.items():
        recs = kid["records"]
        adult = [r for r in recs if abs(r["age_months"] - ADULT_AGE_MONTHS) <= TOLERANCE_MONTHS and r["height_cm"]]
        if not adult:
            continue
        a = adult[0]
        for cy in cutoffs_years:
            cm = cy * 12
            hist = _history_at(recs, cm)
            if not hist or not any(r["height_cm"] for r in hist):
                continue
            tasks.append(Task(task_id=f"{cid}@{cy:g}y->18y", child_id=cid, sex=kid["sex"], cutoff_months=cm,
                              history=hist, targets=[{"horizon": int(round(a["age_months"] - cm)),
                                                      "age_months": a["age_months"], "height_cm": a["height_cm"],
                                                      "weight_kg": a["weight_kg"]}],
                              crosses_24m=False, split=split_of(cid)))
    return tasks


def add_noise(tasks: list[Task], height_sd_cm: float, weight_sd_kg: float, seed: int = 0) -> list[Task]:
    """Robustness experiment: add Gaussian measurement noise to the visible history only."""
    rng = random.Random(seed)
    out = []
    for t in tasks:
        hist = []
        for r in t.history:
            r = dict(r)
            if r["height_cm"] and height_sd_cm:
                r["height_cm"] = round(r["height_cm"] + rng.gauss(0, height_sd_cm), 1)
            if r["weight_kg"] and weight_sd_kg:
                r["weight_kg"] = round(max(0.5, r["weight_kg"] + rng.gauss(0, weight_sd_kg)), 2)
            hist.append(r)
        out.append(replace(t, history=hist))
    return out


def shuffle_histories(tasks: list[Task], seed: int = 0) -> list[Task]:
    """Negative control: give each task the history of another same-sex child at the same cutoff.
    A method that really uses the child's history should get worse."""
    rng = random.Random(seed)
    groups: dict[tuple, list[Task]] = {}
    for t in tasks:
        groups.setdefault((t.sex, t.cutoff_months), []).append(t)
    out = []
    for g in groups.values():
        if len(g) < 2:
            continue  # no other child to borrow from; leave the task out of the control
        order = g[:]
        rng.shuffle(order)
        # one cycle through the shuffled group: every task gets the next child's history, never its own
        for k, t in enumerate(order):
            out.append(replace(t, history=order[(k + 1) % len(order)].history))
    return out


if __name__ == "__main__":
    ts = build_tasks(include_crossing=True)
    n_main = sum(not t.crosses_24m for t in ts)
    print(f"{len(ts)} tasks ({n_main} main, {len(ts) - n_main} crossing 24 m), "
          f"{len({t.child_id for t in ts})} children, "
          f"dev={sum(t.split == 'dev' for t in ts)} test={sum(t.split == 'test' for t in ts)}")
    print(f"targets: {sum(len(t.targets) for t in ts)}")
