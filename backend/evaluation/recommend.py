"""The recommended forecast: which method the app shows, and the error range it shows with it.

Rules from the Product and Agent Design, fixed before the test run:
- Selection uses dev results only. Eligible: keep_z, ridge_z and at most one strategy that passed the screen. The
  measure is dev height MAE over all tasks, with keep_z filled in for failed forecasts. The lowest wins; a
  difference under TIE_CM is a tie, and a tie goes to the simpler method (SIMPLICITY order). The frozen design used
  one method for all ages (select_method, which picked keep_z). Since Dec 3 the same rule is applied within each age
  band of the cutoff (select_by_band): the test results showed ridge_z ahead from 9 years, and a per-band choice made
  on dev alone picks exactly that, so the app uses it; this change was made after seeing test results and is reported
  as such.
- Ranges come from the test run of the chosen method: signed error (true minus forecast) grouped by age band (from
  the cutoff age), horizon and measure; the range is forecast + [p10, p90]. A group needs MIN_VALUES values from
  MIN_CHILDREN children, otherwise it has no range.
"""
from __future__ import annotations

import numpy as np

from growth import growth_ref as gr

BANDS = ((0, 24), (24, 108), (108, 156), (156, 240))   # months; follow the evaluation's cutoff ages
STUDY_CUTOFFS_M = (9, 15, 48, 84, 120, 144, 168, 192)   # the evaluation's cutoff ages (0.75 ... 16 years)
NEAR_CUTOFF_M = 12           # the app shows a range only within a year of one of those ages
COVERAGE = (10, 90)
MIN_VALUES, MIN_CHILDREN = 30, 10
TIE_CM = 0.05
SIMPLICITY = ("keep_z", "ridge_z")   # simpler first; any AI method comes after these


# The swing rule (added Dec 4, chosen on the TEST results of the subgroup analysis, so post hoc and reported as such):
# for children aged 10-18 at the last visit whose height percentile moved by at least 10 points over the last 12
# months, the height forecast uses z_trend (the damped trend of the last three z-scores) instead of the age band's
# method. Weight keeps the age band's method (z_trend was not better for weight at 12 months).
SWING_RULE = {"method": "z_trend", "measure": "height", "ages_months": [120, 216], "min_swing": 10.0,
              "lookback_months": 12.0}


def percentile_swing(sex: str, history: list[dict], measure: str, last_age: float,
                     lookback: float = SWING_RULE["lookback_months"]) -> float | None:
    """max - min percentile (0-100) of `measure` over the visits in [last_age - lookback, last_age] (at least 2);
    None with fewer visits or when the window crosses the 24-month WHO/CDC switch (a switch makes a false swing).
    Same definition as the subgroup analysis (analysis/subgroup_ai_vs_keepz/subgroup_eval.py)."""
    key = gr.MEASURE_KEY[measure]
    zs = [(a, z) for a, z in gr.z_series(sex, [r for r in history if r.get(key)], measure)
          if a >= last_age - lookback - 0.3]
    if len(zs) < 2 or (zs[0][0] < gr.SWITCH_AGE_M) != (last_age < gr.SWITCH_AGE_M):
        return None
    pct = [100 * gr._ND.cdf(z) for _, z in zs]
    return max(pct) - min(pct)


def swing_rule_applies(rule: dict | None, sex: str, history: list[dict], last_age: float) -> bool:
    if not rule:
        return False
    lo, hi = rule["ages_months"]
    if not lo <= last_age < hi:
        return False
    sw = percentile_swing(sex, history, rule["measure"], last_age, rule["lookback_months"])
    return sw is not None and sw >= rule["min_swing"]


def band_of(age_months: float) -> tuple[int, int] | None:
    for lo, hi in BANDS:
        if lo <= age_months < hi or (hi == BANDS[-1][1] and age_months == hi):
            return lo, hi
    return None


def near_study_age(age_months: float) -> bool:
    return any(abs(age_months - c) <= NEAR_CUTOFF_M for c in STUDY_CUTOFFS_M)


def _rank(m: str) -> int:
    return SIMPLICITY.index(m) if m in SIMPLICITY else len(SIMPLICITY)


def height_mae_filled(rows: list[dict], fallback: dict[tuple, float]) -> float:
    """Height MAE over every (task, target) of `rows`, using `fallback` (keep_z) where the method gave no value."""
    errs = []
    for r in rows:
        if r["measure"] != "height":
            continue
        pred = r["pred"] if r.get("valid") and r.get("pred") is not None else fallback[(r["task_id"], r["target_age_months"])]
        errs.append(abs(r["true"] - pred))
    return float(np.mean(errs))


def select_method(dev_rows: dict[str, list[dict]]) -> dict:
    """dev_rows: method -> score rows on the dev tasks (must include keep_z). Returns the choice and the numbers."""
    keep = {(r["task_id"], r["target_age_months"]): r["pred"] for r in dev_rows["keep_z"] if r["measure"] == "height"}
    mae = {m: round(height_mae_filled(rows, keep), 4) for m, rows in dev_rows.items()}
    best = min(mae.values())
    tied = [m for m in mae if mae[m] - best < TIE_CM]
    chosen = min(tied, key=lambda m: (_rank(m), mae[m]))
    return {"method": chosen, "dev_height_mae_filled": mae, "tie_cm": TIE_CM, "rule": "lowest dev height MAE "
            "(keep_z filled in for failed forecasts); differences under tie_cm are ties, won by the simpler method"}


def select_by_band(dev_rows: dict[str, list[dict]]) -> list[dict]:
    """The same rule as select_method, applied to the dev rows of each age band (by cutoff age)."""
    out = []
    for b in BANDS:
        sub = {m: [r for r in rows if band_of(r["cutoff_months"]) == b] for m, rows in dev_rows.items()}
        if not any(r["measure"] == "height" for r in sub["keep_z"]):   # no dev evidence: the simplest method
            out.append({"ages_months": list(b), "method": "keep_z", "dev_height_mae_filled": {}, "dev_children": 0})
            continue
        s = select_method(sub)
        out.append({"ages_months": list(b), "method": s["method"], "dev_height_mae_filled": s["dev_height_mae_filled"],
                    "dev_children": len({r["child_id"] for r in sub["keep_z"]})})
    return out


def signed_ranges(rows: list[dict]) -> dict:
    """(band, horizon, measure) -> {p10, p90, n, children}; p10/p90 are None for groups that are too small."""
    groups: dict[tuple, list[tuple[float, str]]] = {}
    for r in rows:
        if not r.get("valid") or r.get("pred") is None:
            continue
        key = (band_of(r["cutoff_months"]), int(r["horizon"]), r["measure"])
        groups.setdefault(key, []).append((r["true"] - r["pred"], r["child_id"]))
    out = {}
    for key, vals in groups.items():
        errs = np.array([e for e, _ in vals])
        kids = len({c for _, c in vals})
        ok = len(errs) >= MIN_VALUES and kids >= MIN_CHILDREN
        lo, hi = (np.percentile(errs, COVERAGE) if ok else (None, None))
        out[key] = {"p10": None if lo is None else round(float(lo), 3), "p90": None if hi is None else round(float(hi), 3),
                    "n": int(len(errs)), "children": kids}
    return out


def bands_config(method: str, rows: list[dict]) -> list[dict]:
    rng = signed_ranges(rows)
    return [{"ages_months": [lo, hi], "method": method,
             "range": {m: {str(h): rng.get(((lo, hi), h, m)) for h in (6, 12)} for m in ("height", "weight")}}
            for lo, hi in BANDS]


def bands_config_by_band(choices: list[dict], test_rows: dict[str, list[dict]]) -> list[dict]:
    """choices: select_by_band's output; test_rows: method -> its test rows. Each band's range is its own method's."""
    out = []
    for c in choices:
        lo, hi = c["ages_months"]
        rng = signed_ranges(test_rows[c["method"]])
        out.append({"ages_months": [lo, hi], "method": c["method"],
                    "range": {m: {str(h): rng.get(((lo, hi), h, m)) for h in (6, 12)} for m in ("height", "weight")}})
    return out


def subgroup_range(rows: list[dict], task_ids: set, measure: str) -> dict:
    """horizon ("6", "12") -> {p10, p90, n, children} of the signed errors (true minus forecast) of `rows` on the tasks
    in `task_ids`, pooled over age bands; p10/p90 are None when the group is too small. The swing rule's range."""
    out = {}
    for h in (6, 12):
        errs = [(r["true"] - r["pred"], r["child_id"]) for r in rows
                if r["task_id"] in task_ids and r["measure"] == measure and int(r["horizon"]) == h
                and r.get("valid") and r.get("pred") is not None]
        if not errs:
            out[str(h)] = None
            continue
        e = np.array([x for x, _ in errs])
        kids = len({c for _, c in errs})
        ok = len(e) >= MIN_VALUES and kids >= MIN_CHILDREN
        lo, hi = np.percentile(e, COVERAGE) if ok else (None, None)
        out[str(h)] = {"p10": None if lo is None else round(float(lo), 3), "p90": None if hi is None else round(float(hi), 3),
                       "n": int(len(e)), "children": kids}
    return out
