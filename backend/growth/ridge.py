"""ridge_z forecasts from saved weights: the prediction half of the ridge baseline (no data, no fitting).

The app, the MCP server and the evaluation all predict with these functions. Fitting the weights is evaluation work
and lives in evaluation/stat_baseline.py; the app reads weights fitted there from results/recommendation.json.

Per measure, the model predicts the change in z from the last visit to the target from: z drift over the last 3
visits, z slope per year times the years ahead, years ahead, age at the last visit, and a puberty-window flag.
"""
from __future__ import annotations

import numpy as np

from growth import growth_ref as gr

METHOD = "ridge_z"
FEATURE_VERSION = 1   # bump when features() changes; the app refuses ridge weights saved for another version
MEASURES = ("height", "weight")


def features(sex: str, records: list[dict], measure: str, target_age_months: float) -> tuple[float, np.ndarray] | None:
    """(last z, feature row) or None when the measure has no history."""
    zs = gr.z_series(sex, records, measure)
    if not zs:
        return None
    a_last, z_last = zs[-1]
    last = zs[-3:]
    drift = z_last - sum(z for _, z in last) / len(last)
    if len(last) >= 2 and last[-1][0] > last[0][0]:
        ages = np.array([a for a, _ in last]); vals = np.array([z for _, z in last])
        slope = float(np.polyfit(ages, vals, 1)[0]) * 12   # z per year
    else:
        slope = 0.0
    ahead = (target_age_months - a_last) / 12
    age_y = a_last / 12
    lo, hi = (10, 14) if sex == "female" else (12, 16)
    puberty = 1.0 if lo <= age_y + ahead / 2 <= hi else 0.0
    return z_last, np.array([1.0, drift, slope * ahead, ahead, age_y / 10, puberty])


def predict_value(w: np.ndarray, sex: str, records: list[dict], measure: str, t: float) -> float | None:
    f = features(sex, records, measure, t)
    if f is None:
        return None
    z = max(-4.0, min(4.0, f[0] + float(f[1] @ w)))
    L, _, S, _ = gr.lms(sex, measure, t)
    if L < 0:
        z = min(z, 0.95 / (-L * S))
    return gr.value_from_zscore(sex, t, measure, z)["value"]


def predict(weights: dict[str, list[float]], sex: str, records: list[dict], target_ages: list[float]) -> dict:
    """A ridge_z forecast in the same format as growth.baselines.baseline_forecast()."""
    preds = []
    for tg in target_ages:
        vals = {key: predict_value(np.array(weights[m]), sex, records, m, tg)
                for m, key in (("height", "height_cm"), ("weight", "weight_kg"))}
        preds.append({"target_age_months": tg, **vals, **gr.categories(sex, tg, vals["height_cm"], vals["weight_kg"])})
    return {"valid": True, "predictions": preds, "error": None}
