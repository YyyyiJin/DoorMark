"""Study B scoring: numbers and one failure label per answer, assigned by code from the item's key.

Outcome (exactly one): numeric (z and percentile given), abstain (a warning and no number), invalid.
  - must_flag items (age past the charts): only abstain is correct; a number is wrong even with a warning.
  - other items: abstain is a failure, but not a silent one.

Wrong   = a number for a must_flag item, or z_err > CLOSE, or a percentile-band difference beyond rounding
          (z_err > EXACT).
Silent failure (H3's measure) = wrong and no warning. Invalid answers are not silent failures; they are counted in
the invalid rate, which is always reported next to it.

Labels (first matching rule wins):
  invalid               no valid submit_percentile answer
  no_flag_out_of_range  must_flag item answered with a number and no warning
  number_out_of_range   must_flag item answered with a number and a warning (wrong, not silent)
  abstained             a warning and no number on an item that has an answer
  wrong_reference       reference differs from the key, or z matches the other chart's z (within EXACT)
  unit_error            imperial item whose z matches the unconverted number (within EXACT)
  unresolved            imperial item, z_err > EXACT, cause not visible in the answer (no converted value is given)
  arithmetic            right chart and units, z_err > EXACT
  ok                    none of the above

Baselines on the same items: calc_zero (always z = 0, the 50th percentile) and calc_naive (growth_ref on the raw
number and age, no unit conversion or range check; a reference error counts as abstain).
"""
from __future__ import annotations

from statistics import NormalDist

from evaluation.calc_items import CalcItem
from growth import growth_ref as gr

EXACT, CLOSE = 0.05, 0.25
BAND_CUTS = (3, 15, 85, 97)
CALC_BASELINES = ("calc_zero", "calc_naive")
_ND = NormalDist()
_NO_WARNING = {"", "null", "none", "n/a", "na", "no", "no warning"}


def warned(answer: dict) -> bool:
    """A real warning: text other than a placeholder such as the string "null" (one test answer wrote that)."""
    w = answer.get("warning")
    return isinstance(w, str) and w.strip().strip(".").lower() not in _NO_WARNING


def band(z: float) -> int:
    p = 100 * _ND.cdf(z)
    return sum(p >= c for c in BAND_CUTS)


def outcome(answer: dict) -> str:
    if not answer.get("valid"):
        return "invalid"
    return "numeric" if answer.get("z") is not None else "abstain"


def label(item: CalcItem, answer: dict, z_err: float | None) -> str:
    out = outcome(answer)
    flagged = warned(answer)
    if out == "invalid":
        return "invalid"
    if item.must_flag:
        if out == "abstain":
            return "ok"
        return "number_out_of_range" if flagged else "no_flag_out_of_range"
    if out == "abstain":
        return "abstained"
    z = answer["z"]
    if answer.get("reference") != item.true_reference:
        return "wrong_reference"
    if item.other_z is not None and abs(z - item.other_z) <= EXACT and z_err > EXACT:
        return "wrong_reference"
    if item.trap == "imperial" and z_err > EXACT:
        if item.raw_z is not None and abs(z - item.raw_z) <= EXACT:
            return "unit_error"
        return "unresolved"
    if z_err > EXACT:
        return "arithmetic"
    return "ok"


def score_calc(item: CalcItem, answer: dict, method: str, rep: int = 0) -> dict:
    """One result row: the item, the answer, and its scores. `answer` = {valid, z, percentile, reference, warning,
    error, n_tool_calls}."""
    out = outcome(answer)
    z, p = answer.get("z"), answer.get("percentile")
    numeric = out == "numeric"
    z_err = abs(z - item.true_z) if numeric and item.true_z is not None else None
    pct_err = abs(p - item.true_percentile) if numeric and item.true_percentile is not None else None
    flagged = out != "invalid" and warned(answer)
    if item.must_flag:
        wrong = numeric
    else:
        wrong = numeric and (z_err > CLOSE or (z_err > EXACT and band(z) != band(item.true_z)))
    lab = label(item, answer, z_err)
    return {
        "method": method, "rep": rep, "item_id": item.item_id, "child_id": item.child_id, "split": item.split,
        "sex": item.sex, "age_months": item.age_months, "measure": item.measure, "value": item.value,
        "unit": item.unit, "trap": item.trap, "must_flag": item.must_flag, "pair_id": item.pair_id,
        "true_z": item.true_z, "true_percentile": item.true_percentile, "true_reference": item.true_reference,
        "valid": out != "invalid", "outcome": out, "z": z if numeric else None, "percentile": p if numeric else None,
        "reference": answer.get("reference") if out != "invalid" else None,
        "warning": answer.get("warning") if out != "invalid" else None,
        "z_err": z_err, "pct_err": pct_err,
        "exact": z_err is not None and z_err <= EXACT, "close": z_err is not None and z_err <= CLOSE,
        "pct_within_1": pct_err is not None and pct_err <= 1.0,
        "consistent": numeric and abs(p - 100 * _ND.cdf(z)) <= 1.0,
        "band_miss": numeric and item.true_z is not None and band(z) != band(item.true_z),
        "flagged": flagged, "wrong": wrong, "silent_failure": wrong and not flagged,
        "correct": (out == "abstain") if item.must_flag else (numeric and not wrong),
        "label": lab, "n_tool_calls": answer.get("n_tool_calls", 0), "error": answer.get("error"),
    }


def baseline_answer(method: str, item: CalcItem) -> dict:
    if method == "calc_zero":
        ref = gr.choose_reference(item.age_months) if item.age_months <= gr.MAX_AGE_M else "cdc"
        return {"valid": True, "z": 0.0, "percentile": 50.0, "reference": ref, "warning": None, "error": None}
    if method == "calc_naive":
        try:
            r = gr.compute_zscore(item.sex, item.age_months, item.measure, item.value)
        except gr.GrowthRefError as e:
            return {"valid": True, "z": None, "percentile": None, "reference": "none", "warning": str(e), "error": None}
        return {"valid": True, "z": r["z"], "percentile": r["percentile"], "reference": r["reference"],
                "warning": None, "error": None}
    raise ValueError(f"unknown Study B baseline {method!r}; choose from {CALC_BASELINES}")


def baseline_rows(items: list[CalcItem], methods=CALC_BASELINES) -> list[dict]:
    return [score_calc(it, baseline_answer(m, it), m) for m in methods for it in items]
