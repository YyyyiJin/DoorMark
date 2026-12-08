"""Unit conversion for values a parent types or says, so a model never converts units itself (a Study B trap)."""
from __future__ import annotations

IN_CM, LB_KG, OZ_KG, JIN_KG = 2.54, 0.45359237, 0.028349523125, 0.5
HEIGHT_UNITS = ("cm", "m", "in")      # with "in", `feet` may hold the whole feet of "3 ft 2 in"
WEIGHT_UNITS = ("kg", "g", "lb", "jin")   # with "lb", `ounces` may hold the ounces of "26 lb 4 oz"


def height_cm(value: float, unit: str = "cm", feet: float | None = None) -> float:
    if unit in ("ft", "feet", "foot"):   # said so the model can call again with the right shape
        raise ValueError("there is no unit 'ft': for 3 ft 1 in send {value: 1, unit: 'in', feet: 3} (3 ft: value 0); "
                         "call the tool again with that")
    if unit not in HEIGHT_UNITS:
        raise ValueError(f"height unit must be one of {HEIGHT_UNITS}, got {unit!r}")
    if feet and unit != "in":
        raise ValueError("feet can only be combined with inches")
    cm = {"cm": value, "m": value * 100, "in": ((feet or 0) * 12 + value) * IN_CM}[unit]
    return round(cm, 1)


def weight_kg(value: float, unit: str = "kg", ounces: float | None = None) -> float:
    if unit not in WEIGHT_UNITS:
        raise ValueError(f"weight unit must be one of {WEIGHT_UNITS}, got {unit!r}")
    if ounces and unit != "lb":
        raise ValueError("ounces can only be combined with pounds")
    kg = {"kg": value, "g": value / 1000, "lb": value * LB_KG + (ounces or 0) * OZ_KG, "jin": value * JIN_KG}[unit]
    return round(kg, 2)
