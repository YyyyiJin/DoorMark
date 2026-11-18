"""Retrieval of similar growth trajectories (the "R" in RAG for the forecasting agent).

Given one child's measurements, find the k children in a reference pool whose z-score history looks most alike
around the child's current age, and report how those children's z-scores changed over the following months.
The agent gets this as evidence through the `find_similar_children` tool (tier 4); the `knn_z` baseline applies
the neighbours' mean z change directly, so the evaluation can tell whether the LLM adds anything on top of retrieval.

Reference pool: the development split of the Berkeley Growth Study only, so test-split children never act as
neighbours. When a dev child is being forecast, it is excluded from its own neighbours in two ways:
- the evaluation runner wraps each task in `exclude_children([child_id])`;
- any pool child whose recorded values match the query history is skipped as well (a safety net for callers that
  do not set the exclusion).

All z-scores come from growth_ref, like every other method.
"""
from __future__ import annotations

import contextvars
import math
from contextlib import contextmanager
from functools import lru_cache

import growth_ref as gr

MEASURE_KEY = {"height": "height_cm", "weight": "weight_kg"}
OFFSETS_MONTHS = (0.0, -6.0, -12.0)        # where the histories are compared, relative to the child's last visit
OFFSET_WEIGHTS = {0.0: 2.0, -6.0: 1.0, -12.0: 1.0}
MAX_GAP_MONTHS = 13.0                       # interpolate only between visits at most this far apart
DEFAULT_K = 5
POOL_SPLIT = "dev"

_excluded: contextvars.ContextVar[frozenset] = contextvars.ContextVar("retrieval_excluded", default=frozenset())


@contextmanager
def exclude_children(child_ids):
    """Within this block, the given pool children are never returned as neighbours (leave-one-out)."""
    token = _excluded.set(frozenset(str(c) for c in child_ids))
    try:
        yield
    finally:
        _excluded.reset(token)


def _z_series(sex: str, records: list[dict], measure: str) -> list[tuple[float, float]]:
    key = MEASURE_KEY[measure]
    out = []
    for r in sorted(records, key=lambda r: r["age_months"]):
        v = r.get(key)
        if v:
            try:
                out.append((float(r["age_months"]), gr.compute_zscore(sex, float(r["age_months"]), measure, float(v))["z"]))
            except gr.GrowthRefError:
                continue
    return out


def _interp(series: list[tuple[float, float]], age: float) -> float | None:
    """Linear interpolation of z at `age`; None outside the series or across a gap wider than MAX_GAP_MONTHS."""
    for (a0, z0), (a1, z1) in zip(series, series[1:]):
        if a0 <= age <= a1:
            if a1 - a0 > MAX_GAP_MONTHS:
                return None
            return z0 if a1 == a0 else z0 + (z1 - z0) * (age - a0) / (a1 - a0)
    if series and abs(series[-1][0] - age) < 1e-6:
        return series[-1][1]
    return None


@lru_cache(maxsize=1)
def _pool() -> tuple[dict, ...]:
    from evaluation.tasks import load_children, split_of
    out = []
    for cid, kid in load_children().items():
        if split_of(cid) != POOL_SPLIT:
            continue
        out.append({"id": cid, "sex": kid["sex"], "records": kid["records"],
                    "z": {m: _z_series(kid["sex"], kid["records"], m) for m in MEASURE_KEY}})
    return tuple(out)


def pool_size(sex: str | None = None) -> int:
    return sum(1 for c in _pool() if sex is None or c["sex"] == sex)


def _same_child(query: list[dict], cand_records: list[dict]) -> bool:
    """True when most of the query's values appear in the candidate's records at the same ages."""
    by_age = {round(r["age_months"], 1): r for r in cand_records}
    hits = total = 0
    for q in query:
        for key in MEASURE_KEY.values():
            if q.get(key):
                total += 1
                c = by_age.get(round(float(q["age_months"]), 1))
                if c and c.get(key) and abs(c[key] - float(q[key])) < 0.05:
                    hits += 1
    return total > 0 and hits / total >= 0.5


def find_similar(sex: str, records: list[dict], measure: str, target_ages: list[float],
                 k: int = DEFAULT_K) -> dict:
    """Neighbours for one measure. `records` = [{age_months, height_cm?, weight_kg?}], `target_ages` in months."""
    if sex not in ("male", "female"):
        raise gr.GrowthRefError("sex must be 'male' or 'female'")
    if measure not in MEASURE_KEY:
        raise gr.GrowthRefError("measure must be 'height' or 'weight'")
    k = max(1, min(int(k), 10))
    q = _z_series(sex, records, measure)
    if not q:
        raise gr.GrowthRefError(f"no {measure} measurements in the history")
    now = q[-1][0]
    targets = [float(t) for t in target_ages]
    if any(t <= now for t in targets):
        raise gr.GrowthRefError("target ages must be after the last measurement")
    feats = {off: (q[-1][1] if off == 0 else _interp(q, now + off)) for off in OFFSETS_MONTHS}
    feats = {off: z for off, z in feats.items() if z is not None}
    excluded = _excluded.get()

    cands = []
    for c in _pool():
        if c["sex"] != sex or c["id"] in excluded or _same_child(records, c["records"]):
            continue
        series = c["z"][measure]
        z_now = _interp(series, now)
        if z_now is None:
            continue
        changes = [_interp(series, t) for t in targets]
        if any(z is None for z in changes):
            continue
        num = den = 0.0
        for off, zq in feats.items():
            zc = z_now if off == 0 else _interp(series, now + off)
            if zc is None:
                continue
            w = OFFSET_WEIGHTS[off]
            num += w * (zq - zc) ** 2
            den += w
        cands.append({"distance": math.sqrt(num / den), "z_now": z_now,
                      "z_change": [z - z_now for z in changes]})
    cands.sort(key=lambda c: c["distance"])
    top = cands[:k]

    summary = []
    for i, t in enumerate(targets):
        d = [c["z_change"][i] for c in top]
        mean = sum(d) / len(d) if d else None
        sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1)) if len(d) > 1 else None
        summary.append({"target_age_months": t, "n": len(d),
                        "mean_z_change": None if mean is None else round(mean, 3),
                        "sd_z_change": None if sd is None else round(sd, 3)})
    return {
        "measure": measure,
        "child_z_now": round(q[-1][1], 3),
        "current_age_months": now,
        "pool": f"{pool_size(sex)} {sex} children from the Berkeley Growth Study (development split)",
        "neighbors": [{"rank": i + 1, "distance": round(c["distance"], 3), "z_now": round(c["z_now"], 3),
                       "z_change": [{"target_age_months": t, "z_change": round(dz, 3)}
                                    for t, dz in zip(targets, c["z_change"])]}
                      for i, c in enumerate(top)],
        "summary": summary,
        "note": ("z_change = the neighbour's z-score at the target age minus its z-score at the child's current age. "
                 "This is evidence from similar children, not a forecast for this child."),
    }
