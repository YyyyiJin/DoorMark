"""Edge cases of the code every method shares: the growth formula, unit conversion, the calculator tools and the
baselines. A mistake here would move every method's numbers at once, so the limits are pinned down."""
import json
import math

import pytest

from agents.tools import run_tool, tools_for_tier
from growth import growth_ref as gr
from growth.baselines import predict_baseline
from web import units

GRE = gr.GrowthRefError


# ---------------------------------------------------------------- growth formula: inputs it refuses
@pytest.mark.parametrize("args, says", [
    (("boy", "height", 12.0, None), "sex must be"),
    (("male", "length", 12.0, None), "measure must be"),
    (("male", "height", -1.0, None), "between 0.0 and 240.0"),
    (("male", "height", 240.5, None), "between 0.0 and 240.0"),
    (("male", "height", 12.0, "uk90"), "reference must be"),
    (("male", "height", 30.0, "who"), "WHO table"),
    (("male", "height", 12.0, "cdc"), "CDC table"),
])
def test_lms_refuses_inputs_outside_the_reference_with_a_readable_reason(args, says):
    with pytest.raises(GRE, match=says):
        gr.lms(*args)


@pytest.mark.parametrize("value", [0, -3.0, float("nan"), float("inf"), None])
def test_compute_zscore_refuses_values_that_are_not_positive_numbers(value):
    with pytest.raises(GRE, match="positive number"):
        gr.compute_zscore("female", 36.0, "weight", value)


@pytest.mark.parametrize("z", [6.5, -7.0, float("nan"), float("inf"), None])
def test_value_from_zscore_refuses_z_off_the_chart(z):
    with pytest.raises(GRE, match=r"\|z\| <= 6"):
        gr.value_from_zscore("female", 36.0, "height", z)


def test_reference_switches_at_24_months_and_both_ends_are_allowed():
    assert gr.choose_reference(23.99) == "who" and gr.choose_reference(24.0) == "cdc"
    assert gr.lms("male", "height", 24.0)[3] == "cdc"
    assert gr.lms("male", "height", 24.0, "who")[3] == "who"   # WHO's last row is still usable at exactly 24 months
    for age in (gr.MIN_AGE_M, gr.MAX_AGE_M):
        assert gr.compute_zscore("female", age, "weight", 3.2 if age == 0 else 55.0)["reference"] in ("who", "cdc")


def test_lms_is_interpolated_linearly_between_table_rows():
    rows = gr._tables()["cdc"]["height"]["male"]
    (a0, *lms0), (a1, *lms1) = rows[10], rows[11]
    mid = gr.lms("male", "height", (a0 + a1) / 2)
    for got, lo, hi in zip(mid[:3], lms0, lms1):
        assert got == pytest.approx((lo + hi) / 2)
    assert gr.lms("male", "height", a0)[:3] == tuple(lms0)   # an age in the table uses its row as it is


def test_percentiles_and_z_agree_both_ways():
    assert gr.percentile_to_z(50) == pytest.approx(0)
    assert gr.percentile_to_z(97) == pytest.approx(1.8808, abs=1e-4)
    v = gr.value_from_zscore("female", 60.0, "height", gr.percentile_to_z(85))
    assert v["percentile"] == pytest.approx(85)
    assert gr.compute_zscore("female", 60.0, "height", v["value"])["percentile"] == pytest.approx(85)


# ---------------------------------------------------------------- reference curves (the chart and the tier-2 tool)
def test_reference_curve_ends_on_the_last_age_and_its_centiles_increase():
    c = gr.get_reference_curve("female", "height", 20.0, 31.0, 4.0)
    ages = [p["age_months"] for p in c["points"]]
    assert ages == [20.0, 24.0, 28.0, 31.0]   # the end age is added when the step does not land on it
    assert [p["reference"] for p in c["points"]] == ["who", "cdc", "cdc", "cdc"]
    for p in c["points"]:
        values = [p[f"p{k}"] for k in c["centiles"]]
        assert values == sorted(values) and len(set(values)) == len(values)


@pytest.mark.parametrize("start, end, step, says", [
    (30.0, 20.0, 3.0, "end_month must be >= start_month"),
    (0.0, 60.0, 0.0, "step_months must be > 0"),
    (0.0, 240.0, 0.5, "too many points"),
])
def test_reference_curve_refuses_bad_ranges(start, end, step, says):
    with pytest.raises(GRE, match=says):
        gr.get_reference_curve("male", "weight", start, end, step)


# ---------------------------------------------------------------- flags and categories
def test_flags_name_low_weight_and_bmi_category_only_from_24_months():
    low_w = gr.value_from_zscore("male", 48.0, "weight", -2.5)["value"]
    h = gr.value_from_zscore("male", 48.0, "height", 0.0)["value"]
    flags = gr.check_growth_flags("male", 48.0, height_cm=h, weight_kg=low_w)
    assert any("weight-for-age below 3rd centile" in f for f in flags["flags"])
    assert flags["bmi_category"] == "underweight"

    heavy = gr.value_from_zscore("male", 48.0, "weight", 2.5)["value"]
    assert gr.check_growth_flags("male", 48.0, height_cm=h, weight_kg=heavy)["bmi_category"] == "obese"
    baby = gr.check_growth_flags("male", 12.0, height_cm=75.0, weight_kg=9.5)
    assert "bmi_category" not in baby and baby["reference"] == "who"
    assert gr.categories("male", 12.0, 75.0, 9.5)["bmi_category"] == "unknown"
    assert gr.categories("male", 48.0, None, 16.0) == {"height_category": "unknown", "bmi_category": "unknown"}


@pytest.mark.parametrize("z, cat", [(-2.0, "short"), (0.0, "normal"), (1.88, "normal"), (2.0, "tall")])
def test_height_category_cut_points(z, cat):
    assert gr.height_category(z) == cat


@pytest.mark.parametrize("pct, cat", [(4, "underweight"), (5, "healthy"), (84.9, "healthy"), (85, "overweight"),
                                      (94.9, "overweight"), (95, "obese")])
def test_bmi_category_cut_points_follow_cdc(pct, cat):
    assert gr.bmi_category(gr.percentile_to_z(pct) + (1e-9 if pct in (5, 85, 95) else 0)) == cat


# ---------------------------------------------------------------- unit conversion (done in code, never by a model)
@pytest.mark.parametrize("call, want", [
    (lambda: units.height_cm(1.025, "m"), 102.5),
    (lambda: units.height_cm(2, "in", feet=3), 96.5),
    (lambda: units.weight_kg(15400, "g"), 15.4),
    (lambda: units.weight_kg(30, "jin"), 15.0),
    (lambda: units.weight_kg(26, "lb", ounces=4), 11.91),
])
def test_unit_conversions(call, want):
    assert call() == want


@pytest.mark.parametrize("call, says", [
    (lambda: units.height_cm(100, "yd"), "height unit"),
    (lambda: units.height_cm(100, "cm", feet=3), "feet can only"),
    (lambda: units.height_cm(3, "ft"), "no unit .ft."),
    (lambda: units.weight_kg(15, "kg", ounces=2), "ounces can only"),
])
def test_unit_conversion_refuses_mixed_or_unknown_units(call, says):
    with pytest.raises(ValueError, match=says):
        call()


# ---------------------------------------------------------------- calculator tools as the agent calls them
def test_tools_follow_the_tier_and_report_errors_as_text_the_model_can_read():
    assert [t["name"] for t in tools_for_tier(0)] == ["submit_forecast"]
    with pytest.raises(ValueError):
        tools_for_tier(4)

    text, err = run_tool("get_reference_curve", {"sex": "male", "measure": "height", "start_month": 24,
                                                 "end_month": 36}, tier=1)
    assert err and "not available" in text   # tier 1 has no curves

    text, err = run_tool("compute_zscore", {"sex": "male", "age_months": 250, "measure": "height", "value": 180},
                         tier=1)
    assert err and "between 0.0 and 240.0" in text   # the formula's own reason reaches the model

    text, err = run_tool("compute_zscore", {"sex": "male", "measure": "height", "value": 100}, tier=1)
    assert err and "age_months" in text   # a missing argument is named

    text, err = run_tool("compute_zscore", {"sex": "male", "age_months": "two", "measure": "height", "value": 100},
                         tier=1)
    assert err


def test_tier3_tools_give_the_formula_numbers():
    text, err = run_tool("get_reference_curve", {"sex": "female", "measure": "weight", "start_month": 24,
                                                 "end_month": 36, "step_months": 6}, tier=2)
    assert not err and [p["age_months"] for p in json.loads(text)["points"]] == [24.0, 30.0, 36.0]
    text, err = run_tool("check_growth_flags", {"sex": "female", "age_months": 48, "height_cm": 103.0,
                                                "weight_kg": 16.5, "previous": {"age_months": 36, "height_cm": 95.0}},
                         tier=3)
    out = json.loads(text)
    assert not err and out["height_z"] == round(gr.compute_zscore("female", 48, "height", 103.0)["z"], 3)
    text, err = run_tool("value_from_zscore", {"sex": "female", "age_months": 48, "measure": "height", "z": 0},
                         tier=1)
    assert not err and json.loads(text)["percentile"] == 50.0


# ---------------------------------------------------------------- baselines
HIST = [{"age_months": 36.0, "height_cm": 94.0, "weight_kg": 14.0},
        {"age_months": 42.0, "height_cm": 98.5, "weight_kg": 15.0},
        {"age_months": 48.0, "height_cm": 104.0, "weight_kg": 16.6}]


def _z(rec, measure="height"):
    return gr.compute_zscore("male", rec["age_months"], measure, rec[gr.MEASURE_KEY[measure]])["z"]


def test_baselines_carry_the_right_z_forward():
    at = lambda z: gr.value_from_zscore("male", 60.0, "height", z)["value"]
    assert predict_baseline("keep_z", "male", HIST, "height", 60.0) == pytest.approx(at(_z(HIST[-1])))
    mean3 = sum(_z(r) for r in HIST) / 3
    assert predict_baseline("keep_z_mean3", "male", HIST, "height", 60.0) == pytest.approx(at(mean3))
    one = HIST[-1:]
    assert predict_baseline("z_trend", "male", one, "height", 60.0) == predict_baseline("keep_z", "male", one,
                                                                                          "height", 60.0)


def test_baselines_without_data_or_with_an_unknown_name():
    no_height = [{"age_months": 48.0, "height_cm": None, "weight_kg": 16.0}]
    assert predict_baseline("keep_z", "male", no_height, "height", 60.0) is None
    with pytest.raises(ValueError, match="unknown baseline"):
        predict_baseline("last_value", "male", HIST, "height", 60.0)


def test_z_trend_is_clamped_on_long_extrapolations():
    steep = [{"age_months": 36.0, "height_cm": gr.value_from_zscore("male", 36.0, "height", -2.0)["value"]},
             {"age_months": 37.0, "height_cm": gr.value_from_zscore("male", 37.0, "height", 2.0)["value"]}]
    v = predict_baseline("z_trend", "male", steep, "height", 200.0)
    z = gr.compute_zscore("male", 200.0, "height", v)["z"]
    assert math.isfinite(z) and z <= 4.0 + 1e-6
