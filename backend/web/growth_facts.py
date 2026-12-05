"""Facts the chat assistant uses to explain a forecast and to answer a worried parent, all computed in code.

The model words these facts for the parent; it never computes a percentile, decides a reason or judges a concern
itself (Study B: arithmetic in code; Study A: the model's own judgement of growth was worse than simple rules).

forecast_why(...)    why the forecast is what it is: the method and the study evidence behind it, the child's recent
                     percentiles, and what the likely range means
growth_check(...)    whether anything in the child's measurements is worth a doctor's look, with plain reasons:
                     percentiles outside the 3rd-97th, a fall across two major percentile lines within a year, the BMI
                     category, and jumps that are more likely a measuring mistake than real growth
"""
from __future__ import annotations

from growth import growth_ref as gr

LINE_GAP_Z = 0.67            # spacing of the major percentile lines (2nd, 9th, 25th, 50th, 75th, 91st, 98th) in z
TWO_LINES_Z = 2 * LINE_GAP_Z
CROSS_WINDOW_M = 13.0        # "within about a year": visits up to 13 months before the latest one
HISTORY_VISITS = 4           # visits shown in percentile_history

ROUTINE, CHECKUP, DOCTOR = "routine", "mention_at_checkup", "see_doctor"
_LEVELS = (ROUTINE, CHECKUP, DOCTOR)

METHOD_REASONS = {
    "keep_z": "Most healthy children keep growing along their own percentile line, so this forecast keeps {name} on "
              "the same line. Under 9 years this simple rule was the most accurate method on the {n} children the "
              "study held out for testing, more accurate than the AI forecasts.",
    "ridge_z": "From about 9 years, percentiles drift a little because puberty starts earlier or later. This forecast "
               "uses a small statistical model of how children with similar recent growth really moved, which was the "
               "most accurate method from 9 years in the study ({n} children held out for testing).",
}
SWING_REASON = ("{name}'s height percentile moved by 10 or more points in the last year. For children aged 10 to 18 "
                "who moved like this, following the recent trend (damped by half) was more accurate in the study, "
                "so the height forecast does that.")


def _latest(records: list[dict], key: str) -> dict | None:
    return next((r for r in reversed(records) if r.get(key)), None)


def _z(sex: str, rec_: dict, measure: str) -> float | None:
    try:
        return gr.compute_zscore(sex, rec_["age_months"], measure, rec_[gr.MEASURE_KEY[measure]])["z"]
    except (gr.GrowthRefError, KeyError, TypeError):
        return None


def _pct(z: float) -> float:
    return round(100 * gr._ND.cdf(z), 1)


def percentile_history(sex: str, records: list[dict], visits: int = HISTORY_VISITS) -> dict:
    """measure -> the last `visits` measurements as [{age_months, percentile}], oldest first."""
    out = {}
    for m, key in gr.MEASURE_KEY.items():
        pts = []
        for r in records:
            if r.get(key):
                z = _z(sex, r, m)
                if z is not None:
                    pts.append({"age_months": round(r["age_months"], 1), "percentile": _pct(z)})
        out[m] = pts[-visits:]
    return out


def forecast_why(cfg: dict | None, name: str, sex: str, records: list[dict], method: str,
                 height_method: str | None) -> dict:
    """Why the forecast is what it is, as facts the chat can put into words."""
    n = (cfg or {}).get("test_children") or "the"
    lo, hi = (cfg or {}).get("coverage") or (10, 90)
    reason = METHOD_REASONS.get(method, METHOD_REASONS["keep_z"]).format(name=name, n=n)
    return {
        "method_reason": reason,
        "height_reason": SWING_REASON.format(name=name) if height_method and height_method != method else None,
        "percentile_history": percentile_history(sex, records),
        "range_meaning": f"In the study the real value fell inside the likely range for about {hi - lo} in 100 "
                         f"children (the middle {hi - lo}% of the method's past errors). It is a guide, not a promise.",
        "not_a_diagnosis": "A forecast is an estimate from past growth; it cannot see illness, diet or puberty timing.",
    }


def _crossing(sex: str, records: list[dict], measure: str) -> dict | None:
    """The change over about the last year: first and last visit in the window, in percentiles and in major lines.
    None with fewer than two visits, or when the window crosses the 24-month WHO/CDC switch (a false change)."""
    key = gr.MEASURE_KEY[measure]
    last = _latest(records, key)
    if not last:
        return None
    window = [r for r in records if r.get(key) and last["age_months"] - CROSS_WINDOW_M <= r["age_months"]]
    if len(window) < 2 or (window[0]["age_months"] < gr.SWITCH_AGE_M) != (last["age_months"] < gr.SWITCH_AGE_M):
        return None
    z0, z1 = _z(sex, window[0], measure), _z(sex, last, measure)
    if z0 is None or z1 is None:
        return None
    return {"from_age_months": round(window[0]["age_months"], 1), "to_age_months": round(last["age_months"], 1),
            "from_percentile": _pct(z0), "to_percentile": _pct(z1),
            "major_lines_crossed": round((z1 - z0) / LINE_GAP_Z, 1)}


def growth_check(sex: str, records: list[dict]) -> dict:
    """Whether anything is worth a doctor's look. level: routine < mention_at_checkup < see_doctor (an ordinary
    appointment, never an emergency call: code cannot judge urgency, the prompt covers symptoms)."""
    level, reasons, measuring = ROUTINE, [], []

    def raise_to(new: str, why: str):
        nonlocal level
        reasons.append(why)
        if _LEVELS.index(new) > _LEVELS.index(level):
            level = new

    latest = {}
    for m, key in gr.MEASURE_KEY.items():
        r = _latest(records, key)
        z = _z(sex, r, m) if r else None
        if z is not None:
            latest[m] = {"value": r[key], "age_months": round(r["age_months"], 1), "percentile": _pct(z),
                         "in_typical_range": gr.Z_P3 <= z <= gr.Z_P97}
    if not latest:
        return {"level": ROUTINE, "reasons": [], "latest": {}, "change_last_year": {}, "measuring_check": [],
                "note": "No measurements yet, or none inside the growth charts' ages (0-20 years)."}

    if "height" in latest:
        p = latest["height"]["percentile"]
        if not latest["height"]["in_typical_range"] and p < 50:
            raise_to(DOCTOR, f"height is below the 3rd percentile ({p})")
        elif not latest["height"]["in_typical_range"]:
            raise_to(CHECKUP, f"height is above the 97th percentile ({p}); often just tall parents")
    if "weight" in latest and latest["weight"]["percentile"] < 3:
        raise_to(DOCTOR, f"weight is below the 3rd percentile ({latest['weight']['percentile']})")

    last = records[-1] if records else None
    if last and last.get("height_cm") and last.get("weight_kg") and last["age_months"] >= gr.SWITCH_AGE_M:
        f = gr.check_growth_flags(sex, last["age_months"], last["height_cm"], last["weight_kg"])
        cat = f.get("bmi_category")
        if cat:
            latest["bmi"] = {"value": f["bmi"], "category": cat}
            if cat in ("underweight", "obese"):
                raise_to(DOCTOR, f"BMI is in the {cat} range for age")
            elif cat == "overweight":
                raise_to(CHECKUP, "BMI is in the overweight range for age")

    change = {}
    for m in gr.MEASURE_KEY:
        c = _crossing(sex, records, m)
        if not c:
            continue
        change[m] = c
        lines = c["major_lines_crossed"]
        if lines <= -2:
            raise_to(DOCTOR, f"{m} fell across {abs(lines):.1f} major percentile lines within about a year "
                             f"({c['from_percentile']} -> {c['to_percentile']})")
        elif lines >= 2 and m == "weight":
            raise_to(CHECKUP, f"weight rose across {lines:.1f} major percentile lines within about a year "
                              f"({c['from_percentile']} -> {c['to_percentile']})")

    if len(records) >= 2:   # a jump since the previous visit is more often a measuring mistake than real growth
        cur, prev = records[-1], records[-2]
        f = gr.check_growth_flags(sex, cur["age_months"], cur.get("height_cm"), cur.get("weight_kg"),
                                  {"age_months": prev["age_months"], "height_cm": prev.get("height_cm"),
                                   "weight_kg": prev.get("weight_kg")})
        measuring = [x for x in f["flags"] if "re-measuring" in x or "measurement error" in x]

    return {"level": level, "reasons": reasons, "latest": latest, "change_last_year": change,
            "measuring_check": measuring,
            "note": "Percentiles compare a child with 100 children of the same age and sex; anywhere from the 3rd "
                    "to the 97th is typical. This check is information, not a diagnosis."}
