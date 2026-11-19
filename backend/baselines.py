"""Non-LLM baselines. They use the same growth_ref functions as the agent's tools.

keep_z        : z-score of the last measurement is carried forward ("stay on the same percentile")
keep_z_mean3  : mean z of the last (up to) 3 measurements carried forward (dampens one bad measurement)
z_trend       : linear trend of z over the last (up to) 3 measurements, extrapolated, slope damped by half
knn_z         : last z + the mean z change of the 5 most similar children in the reference pool (retrieval.py);
                falls back to keep_z when no neighbour covers the target age. Kept out of BASELINES because it
                belongs to the retrieval experiment (tier 4); run it with methods=BASELINES + RETRIEVAL_BASELINES.
"""
from __future__ import annotations

import growth_ref as gr

BASELINES = ("keep_z", "keep_z_mean3", "z_trend")
RETRIEVAL_BASELINES = ("knn_z",)


def _z_history(sex: str, records: list[dict], measure: str) -> list[tuple[float, float]]:
    key = "height_cm" if measure == "height" else "weight_kg"
    out = []
    for r in sorted(records, key=lambda r: r["age_months"]):
        v = r.get(key)
        if v:
            out.append((r["age_months"], gr.compute_zscore(sex, r["age_months"], measure, v)["z"]))
    return out


def predict_baseline(method: str, sex: str, records: list[dict], measure: str, target_age_months: float) -> float | None:
    zs = _z_history(sex, records, measure)
    if not zs:
        return None
    if method == "keep_z":
        z = zs[-1][1]
    elif method == "keep_z_mean3":
        last = zs[-3:]
        z = sum(v for _, v in last) / len(last)
    elif method == "z_trend":
        last = zs[-3:]
        if len(last) < 2:
            z = last[-1][1]
        else:
            n = len(last)
            ma = sum(a for a, _ in last) / n
            mz = sum(v for _, v in last) / n
            den = sum((a - ma) ** 2 for a, _ in last)
            slope = sum((a - ma) * (v - mz) for a, v in last) / den if den else 0.0
            z = last[-1][1] + 0.5 * slope * (target_age_months - last[-1][0])
            z = max(-4.0, min(4.0, z))  # long horizons can extrapolate the trend off the chart
    elif method == "knn_z":
        import retrieval
        z = zs[-1][1]
        try:
            s = retrieval.find_similar(sex, records, measure, [target_age_months])["summary"][0]
            if s["n"]:
                z += s["mean_z_change"]
        except gr.GrowthRefError:   # no usable history or target for retrieval: keep the last z (keep_z)
            pass
    else:
        raise ValueError(f"unknown baseline method {method!r}")
    # With L < 0 the LMS curve has an upper limit on z (1 / (-L*S)); far extrapolations are capped just below it.
    L, _, S, _ = gr.lms(sex, measure, target_age_months)
    if L < 0:
        z = min(z, 0.95 / (-L * S))
    return gr.value_from_zscore(sex, target_age_months, measure, z)["value"]


def baseline_forecast(method: str, sex: str, records: list[dict], target_ages: list[float]) -> dict:
    preds = []
    for t in target_ages:
        h = predict_baseline(method, sex, records, "height", t)
        w = predict_baseline(method, sex, records, "weight", t)
        hc = gr.height_category(gr.compute_zscore(sex, t, "height", h)["z"]) if h else "unknown"
        bc = "unknown"
        if h and w and t >= gr.SWITCH_AGE_M:
            bc = gr.bmi_category(gr.compute_zscore(sex, t, "bmi", w / (h / 100) ** 2)["z"])
        preds.append({"target_age_months": t, "height_cm": h, "weight_kg": w,
                      "height_category": hc, "bmi_category": bc})
    return {"method": method, "predictions": preds, "explanation": None, "valid": True}
