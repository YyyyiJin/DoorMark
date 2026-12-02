"""Growth reference calculations (WHO 0-24 months, CDC 24-240 months).

All calculations use the LMS method:
    z = ((X / M) ** L - 1) / (L * S)        if L != 0
    z = ln(X / M) / S                        if L == 0
    X = M * (1 + L * S * z) ** (1 / L)       if L != 0
    X = M * exp(S * z)                       if L == 0

Ages are in months. Reference is chosen by age: < 24 months -> WHO, >= 24 months -> CDC.
These are pure functions: the agent's tools and the baselines both call them, so
any accuracy difference between methods cannot come from different arithmetic.
"""
from __future__ import annotations

import bisect
import json
import math
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist

DATA = Path(__file__).resolve().parents[1] / "data" / "lms_tables.json"
MEASURES = ("height", "weight", "bmi")
SEXES = ("male", "female")
MIN_AGE_M, MAX_AGE_M = 0.0, 240.0
SWITCH_AGE_M = 24.0
MEASURE_KEY = {"height": "height_cm", "weight": "weight_kg"}   # record field of each measured quantity
_ND = NormalDist()


class GrowthRefError(ValueError):
    """Raised for inputs the reference cannot handle (bad sex, age out of range...)."""


@lru_cache(maxsize=1)
def _tables() -> dict:
    if not DATA.exists():
        raise RuntimeError(f"{DATA.name} not found: the data files are not in the repository; build them once with: "
                           "cd backend && ../.venv/bin/python data_prep.py")
    return json.loads(DATA.read_text(encoding="utf-8"))


def choose_reference(age_months: float) -> str:
    return "who" if age_months < SWITCH_AGE_M else "cdc"


def _check(sex: str, measure: str, age_months: float, reference: str | None) -> str:
    if sex not in SEXES:
        raise GrowthRefError(f"sex must be one of {SEXES}, got {sex!r}")
    if measure not in MEASURES:
        raise GrowthRefError(f"measure must be one of {MEASURES}, got {measure!r}")
    if not (MIN_AGE_M <= age_months <= MAX_AGE_M):
        raise GrowthRefError(f"age_months must be between {MIN_AGE_M} and {MAX_AGE_M}, got {age_months}")
    ref = reference or choose_reference(age_months)
    if ref not in ("who", "cdc"):
        raise GrowthRefError(f"reference must be 'who' or 'cdc', got {reference!r}")
    if ref == "who" and age_months > SWITCH_AGE_M:
        raise GrowthRefError("WHO table in this tool only covers 0-24 months")
    if ref == "cdc" and age_months < SWITCH_AGE_M:
        raise GrowthRefError("CDC table in this tool only covers 24-240 months")
    return ref


def lms(sex: str, measure: str, age_months: float, reference: str | None = None) -> tuple[float, float, float, str]:
    """Linearly interpolated L, M, S at an age."""
    ref = _check(sex, measure, age_months, reference)
    rows = _tables()[ref][measure][sex]
    ages = [r[0] for r in rows]
    i = bisect.bisect_left(ages, age_months)
    if i < len(ages) and abs(ages[i] - age_months) < 1e-9:
        _, L, M, S = rows[i]
        return L, M, S, ref
    if i == 0:
        _, L, M, S = rows[0]
        return L, M, S, ref
    if i >= len(ages):
        _, L, M, S = rows[-1]
        return L, M, S, ref
    a0, L0, M0, S0 = rows[i - 1]
    a1, L1, M1, S1 = rows[i]
    t = (age_months - a0) / (a1 - a0)
    return L0 + t * (L1 - L0), M0 + t * (M1 - M0), S0 + t * (S1 - S0), ref


def compute_zscore(sex: str, age_months: float, measure: str, value: float, reference: str | None = None) -> dict:
    if value is None or value <= 0 or not math.isfinite(value):
        raise GrowthRefError(f"value must be a positive number, got {value}")
    L, M, S, ref = lms(sex, measure, age_months, reference)
    z = math.log(value / M) / S if abs(L) < 1e-12 else ((value / M) ** L - 1) / (L * S)
    return {"z": z, "percentile": 100 * _ND.cdf(z), "reference": ref, "L": L, "M": M, "S": S}


def value_from_zscore(sex: str, age_months: float, measure: str, z: float, reference: str | None = None) -> dict:
    if z is None or not math.isfinite(z) or abs(z) > 6:
        raise GrowthRefError(f"z must be a finite number with |z| <= 6, got {z}")
    L, M, S, ref = lms(sex, measure, age_months, reference)
    if abs(L) < 1e-12:
        v = M * math.exp(S * z)
    else:
        base = 1 + L * S * z
        if base <= 0:
            raise GrowthRefError("z is outside the range the LMS curve can invert")
        v = M * base ** (1 / L)
    return {"value": v, "percentile": 100 * _ND.cdf(z), "reference": ref}


def forecast_value(sex: str, age_months: float, measure: str, z: float) -> float:
    """The value at a forecast z-score. With L < 0 the LMS curve has an upper limit on z (1 / (-L*S)); a forecast
    beyond it is capped just below (95 % of it) so it stays finite. Used by every method that forecasts a z-score."""
    L, _, S, _ = lms(sex, measure, age_months)
    if L < 0:
        z = min(z, 0.95 / (-L * S))
    return value_from_zscore(sex, age_months, measure, z)["value"]


def z_series(sex: str, records: list[dict], measure: str) -> list[tuple[float, float]]:
    """(age_months, z) of one measure over a child's records, oldest first. Records without that measure, or with a
    value the reference cannot score (e.g. an age beyond 240 months), are skipped."""
    out = []
    for r in sorted(records, key=lambda r: r["age_months"]):
        v = r.get(MEASURE_KEY[measure])
        if not v:
            continue
        age = float(r["age_months"])
        try:
            out.append((age, compute_zscore(sex, age, measure, float(v))["z"]))
        except GrowthRefError:
            continue
    return out


def percentile_to_z(p: float) -> float:
    return _ND.inv_cdf(p / 100)


DEFAULT_CENTILES = (3, 15, 50, 85, 97)


def get_reference_curve(sex: str, measure: str, start_month: float, end_month: float,
                        step_months: float = 3.0, centiles=DEFAULT_CENTILES) -> dict:
    """Centile curves between two ages. Each age uses its own reference (WHO < 24 m, CDC >= 24 m)."""
    if end_month < start_month:
        raise GrowthRefError("end_month must be >= start_month")
    if step_months <= 0:
        raise GrowthRefError("step_months must be > 0")
    n = int(math.floor((end_month - start_month) / step_months + 1e-9)) + 1
    if n > 400:
        raise GrowthRefError("too many points; increase step_months")
    ages = [start_month + k * step_months for k in range(n)]
    if ages[-1] < end_month - 1e-9:
        ages.append(end_month)
    points = []
    for a in ages:
        row = {"age_months": round(a, 3), "reference": choose_reference(a)}
        for c in centiles:
            row[f"p{c}"] = round(value_from_zscore(sex, a, measure, percentile_to_z(c))["value"], 2)
        points.append(row)
    return {"sex": sex, "measure": measure, "centiles": list(centiles), "points": points}


# ---------------------------------------------------------------- classification
Z_P3, Z_P5, Z_P85, Z_P95, Z_P97 = (percentile_to_z(p) for p in (3, 5, 85, 95, 97))


def height_category(z: float) -> str:
    if z < Z_P3:
        return "short"          # < 3rd centile
    if z > Z_P97:
        return "tall"           # > 97th centile
    return "normal"


def bmi_category(z: float) -> str:
    # CDC BMI-for-age categories (defined for age >= 24 months)
    if z < Z_P5:
        return "underweight"
    if z >= Z_P95:
        return "obese"
    if z >= Z_P85:
        return "overweight"
    return "healthy"


def bmi(height_cm: float, weight_kg: float) -> float:
    return weight_kg / (height_cm / 100) ** 2


def categories(sex: str, age_months: float, height_cm: float | None, weight_kg: float | None) -> dict:
    """Height and BMI category of one measurement; "unknown" without a height, and for BMI before 24 months."""
    out = {"height_category": "unknown", "bmi_category": "unknown"}
    if height_cm:
        out["height_category"] = height_category(compute_zscore(sex, age_months, "height", height_cm)["z"])
    if height_cm and weight_kg and age_months >= SWITCH_AGE_M:
        out["bmi_category"] = bmi_category(compute_zscore(sex, age_months, "bmi", bmi(height_cm, weight_kg))["z"])
    return out


def check_growth_flags(sex: str, age_months: float, height_cm: float | None = None, weight_kg: float | None = None,
                       previous: dict | None = None) -> dict:
    """Threshold-based screening flags. `previous` = {age_months, height_cm?, weight_kg?} to detect jumps."""
    out: dict = {"age_months": age_months, "reference": choose_reference(age_months), "flags": []}
    if height_cm:
        hz = compute_zscore(sex, age_months, "height", height_cm)["z"]
        out["height_z"] = round(hz, 3)
        out["height_category"] = height_category(hz)
        if out["height_category"] != "normal":
            out["flags"].append(f"height {out['height_category']} (z={hz:.2f})")
    if weight_kg:
        wz = compute_zscore(sex, age_months, "weight", weight_kg)["z"]
        out["weight_z"] = round(wz, 3)
        if wz < Z_P3:
            out["flags"].append(f"weight-for-age below 3rd centile (z={wz:.2f})")
    if height_cm and weight_kg and age_months >= SWITCH_AGE_M:
        b = bmi(height_cm, weight_kg)
        bz = compute_zscore(sex, age_months, "bmi", b)["z"]
        out["bmi"] = round(b, 2)
        out["bmi_z"] = round(bz, 3)
        out["bmi_category"] = bmi_category(bz)
        if out["bmi_category"] != "healthy":
            out["flags"].append(f"BMI {out['bmi_category']} (z={bz:.2f})")
    if previous:
        pa = previous.get("age_months")
        for m, cv in (("height", height_cm), ("weight", weight_kg)):
            pv = previous.get(MEASURE_KEY[m])
            if pa is None or not pv or not cv:
                continue
            pz = compute_zscore(sex, pa, m, pv)["z"]
            cz = compute_zscore(sex, age_months, m, cv)["z"]
            if abs(cz - pz) > 1.0:
                out["flags"].append(f"{m} z changed by {cz - pz:+.2f} since {pa:.1f} months; consider re-measuring")
            if m == "height" and cv < pv - 0.5:
                out["flags"].append("height decreased since previous measurement; likely measurement error")
    out["any_flag"] = bool(out["flags"])
    return out
