"""The facts the chat uses to explain a forecast and to answer a worried parent: computed in code, never by the model."""
import json
import tempfile

from starlette.testclient import TestClient

from growth import growth_ref as gr
from web import growth_facts as F


def _visit(sex, age, h_pct=None, w_pct=None):
    """A visit whose height/weight sit on the given percentiles."""
    r = {"age_months": age, "height_cm": None, "weight_kg": None}
    if h_pct is not None:
        r["height_cm"] = gr.value_from_zscore(sex, age, "height", gr.percentile_to_z(h_pct))["value"]
    if w_pct is not None:
        r["weight_kg"] = gr.value_from_zscore(sex, age, "weight", gr.percentile_to_z(w_pct))["value"]
    return r


def test_a_child_on_their_line_is_routine():
    recs = [_visit("female", a, 40, 45) for a in (48, 54, 60)]
    c = F.growth_check("female", recs)
    assert c["level"] == F.ROUTINE and c["reasons"] == [] and c["measuring_check"] == []
    assert c["latest"]["height"]["in_typical_range"] and abs(c["latest"]["height"]["percentile"] - 40) < 0.5
    assert abs(c["change_last_year"]["height"]["major_lines_crossed"]) < 0.1
    assert c["latest"]["bmi"]["category"] == "healthy"


def test_low_height_and_a_fall_across_two_lines_need_a_doctor():
    low = F.growth_check("male", [_visit("male", 60, 2, 30)])
    assert low["level"] == F.DOCTOR and "below the 3rd percentile" in low["reasons"][0]
    falling = [_visit("female", 48, 60, 75), _visit("female", 54, 60, 40), _visit("female", 60, 60, 20)]
    c = F.growth_check("female", falling)
    assert c["level"] == F.DOCTOR and any("weight fell across" in r for r in c["reasons"])
    assert c["change_last_year"]["weight"]["major_lines_crossed"] <= -2


def test_tall_or_rising_weight_is_for_the_next_checkup():
    tall = F.growth_check("male", [_visit("male", 96, 98.5, 70)])
    assert tall["level"] == F.CHECKUP and "tall parents" in tall["reasons"][0]
    rising = [_visit("male", 72, 50, 25), _visit("male", 84, 50, 85)]   # 2.5 lines up
    c = F.growth_check("male", rising)
    assert c["level"] in (F.CHECKUP, F.DOCTOR) and any("weight rose across" in r for r in c["reasons"])


def test_a_jump_is_flagged_as_a_possible_measuring_mistake():
    recs = [_visit("female", 48, 50, 50), _visit("female", 50, 50, 50)]
    recs[-1]["height_cm"] -= 3   # shorter than two months ago
    c = F.growth_check("female", recs)
    assert any("measurement error" in x for x in c["measuring_check"])


def test_the_who_cdc_switch_is_not_a_change():
    recs = [_visit("female", 18, 50, 50), _visit("female", 26, 50, 50)]
    assert "height" not in F.growth_check("female", recs)["change_last_year"]


def test_no_measurements_is_routine_with_a_note():
    c = F.growth_check("female", [])
    assert c["level"] == F.ROUTINE and "No measurements" in c["note"]


def test_forecast_why_gives_the_reason_history_and_range_meaning():
    recs = [_visit("female", a, 40, 45) for a in (36, 42, 48, 54, 60)]
    cfg = {"test_children": 102, "coverage": [10, 90]}
    w = F.forecast_why(cfg, "Emma", "female", recs, "keep_z", "keep_z")
    assert "same line" in w["method_reason"] and "102 children" in w["method_reason"] and w["height_reason"] is None
    assert [p["age_months"] for p in w["percentile_history"]["height"]] == [42, 48, 54, 60]
    assert "80 in 100" in w["range_meaning"]
    r = F.forecast_why(cfg, "Max", "male", recs, "ridge_z", "z_trend")
    assert "statistical model" in r["method_reason"] and r["height_reason"].startswith("Max's height percentile")


def test_chat_tools_return_the_facts():
    from test_chat import _setup
    from test_accounts import query_one
    from agents import chat
    with tempfile.TemporaryDirectory() as tmp:
        mod, c, kid = _setup(tmp)
        ann = query_one(mod, "SELECT * FROM users WHERE username='ann'")
        for d, h, w in (("2023-01-01", 95.0, 14.0), ("2023-07-01", 98.5, 15.0)):
            c.post(f"/api/children/{kid['id']}/records", json={"date": d, "height_cm": h, "weight_kg": w})
        text, err, _ = chat.run_chat_tool("get_forecast", {"child_id": kid["id"]}, ann)
        why = json.loads(text)["why"]
        assert not err and why["method_reason"] and len(why["percentile_history"]["height"]) == 2
        text, err, _ = chat.run_chat_tool("check_growth", {"child_id": kid["id"]}, ann)
        out = json.loads(text)
        assert not err and out["child"] == "Emma" and out["level"] in (F.ROUTINE, F.CHECKUP, F.DOCTOR)
        TestClient(mod.app).post("/api/auth/signup", json={"username": "bob", "password": "bob-pass-1"})
        bob = query_one(mod, "SELECT * FROM users WHERE username='bob'")
        text, err, _ = chat.run_chat_tool("check_growth", {"child_id": kid["id"]}, bob)
        assert err and "not found" in text   # another account cannot check ann's child


def test_prompt_tells_the_assistant_how_to_explain_and_reassure():
    from agents.chat import system_prompt
    SYSTEM_PROMPT = system_prompt(None, [])   # intents unknown: every section that uses tools
    for phrase in ("Explaining a forecast", "check_growth before you reassure", "see_doctor", "never blame the parent",
                   "Never diagnose", "Never add reasons the tools did not give"):
        assert phrase in SYSTEM_PROMPT
