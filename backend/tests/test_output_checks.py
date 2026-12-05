"""Code checks on the agent's answer (agents/output_checks.py): explanation claims and the move limit (research code;
the app itself serves no AI forecast)."""
from agents import output_checks as OC
from growth import growth_ref as gr
from growth.baselines import baseline_forecast

HIST = [{"age_months": 36.0, "height_cm": 96.0, "weight_kg": 14.5},
        {"age_months": 48.0, "height_cm": 103.5, "weight_kg": 16.4}]


def _z(age, measure, value):
    return gr.compute_zscore("male", age, measure, value)["z"]


def _keep(targets):
    return baseline_forecast("keep_z", "male", HIST, targets)["predictions"]


def test_explanation_report_names_the_unsupported_claims():
    keep = _keep([54.0, 60.0])
    right = round(gr.compute_zscore("male", 60.0, "height", keep[1]["height_cm"])["percentile"])
    wrong = (right + 40) % 100
    text = (f"At 5 years he will be {keep[1]['height_cm']:.1f} cm ({right}th percentile). "
            f"Later he reaches {keep[1]['height_cm']:.1f} cm ({wrong}th percentile).")
    rep = OC.explanation_report(text, "male", HIST, keep)
    assert rep["claims"] == 2 and rep["unsupported"] == [f"{keep[1]['height_cm']:.1f} cm ({wrong}th percentile"]
    assert OC.explanation_report(None, "male", HIST, keep) == {"claims": 0, "unsupported": []}


def test_small_moves_pass_and_big_moves_are_capped_at_the_limit():
    keep = _keep([54.0, 60.0])
    preds = [dict(p) for p in keep]
    preds[0]["height_cm"] = round(preds[0]["height_cm"] + 0.3, 1)   # a small move: kept as it is
    preds[1]["height_cm"] = round(preds[1]["height_cm"] + 9.0, 1)   # far off the line: capped
    preds[1]["weight_kg"] = round(preds[1]["weight_kg"] - 4.0, 2)
    out, changes = OC.limit_moves("male", HIST, preds)
    assert out[0]["height_cm"] == preds[0]["height_cm"] and out[0]["weight_kg"] == preds[0]["weight_kg"]
    assert [(c["target_age_months"], c["measure"]) for c in changes] == [(60.0, "height"), (60.0, "weight")]
    for measure, key, sign in (("height", "height_cm", 1), ("weight", "weight_kg", -1)):
        move = _z(60.0, measure, out[1][key]) - _z(60.0, measure, keep[1][key])
        assert abs(move - sign * OC.MOVE_LIMIT_Z) < 0.02   # pulled back to the limit, same direction
    assert out[1]["height_category"] == gr.categories("male", 60.0, out[1]["height_cm"], out[1]["weight_kg"])["height_category"]
    assert preds[1]["height_cm"] == round(keep[1]["height_cm"] + 9.0, 1)   # the input is not changed


def test_explanation_checks_directional_and_range_claims():
    age = 60.0
    height = gr.value_from_zscore("male", age, "height", gr.percentile_to_z(70))["value"]
    weight = gr.value_from_zscore("male", age, "weight", gr.percentile_to_z(35))["value"]
    history = [{"age_months": age, "height_cm": height, "weight_kg": weight}]
    text = ("Height is above the 60th percentile. Weight is higher than the 60th percentile. "
            "Weight is in the 25th–45th percentile range.")

    assert OC.explanation_report(text, "male", history, []) == {
        "claims": 3,
        "unsupported": ["higher than the 60th percentile"],
    }
