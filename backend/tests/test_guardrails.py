"""Study B's traps as checks in code: units converted by code, jumps confirmed, no range for extreme values."""
import json
import os
import tempfile

import pytest
from starlette.testclient import TestClient

from web import units
from test_accounts import _fresh_app, query_one


def test_units_are_converted_in_code():
    assert units.height_cm(2, "in", feet=3) == 96.5            # 3 ft 2 in
    assert units.height_cm(1.02, "m") == 102.0
    assert units.weight_kg(26, "lb", ounces=4) == 11.91
    assert units.weight_kg(30, "jin") == 15.0 and units.weight_kg(3400, "g") == 3.4
    with pytest.raises(ValueError):
        units.height_cm(3, "cm", feet=1)
    with pytest.raises(ValueError):
        units.weight_kg(3, "stone")


def _app(tmp):
    mod = _fresh_app(tmp)
    c = TestClient(mod.app)
    c.post("/api/auth/signup", json={"username": "ann", "password": "secret-pass"})
    user = query_one(mod, "SELECT * FROM users WHERE username='ann'")
    return mod, c, user


def test_jumps_need_confirmation_in_the_form_and_in_chat():
    with tempfile.TemporaryDirectory() as tmp:
        mod, c, ann = _app(tmp)
        from agents import chat
        kid = c.post("/api/children", json={"name": "Emma", "sex": "female", "birth_date": "2020-01-01"}).json()
        url = f"/api/children/{kid['id']}/records"
        assert c.post(url, json={"date": "2023-01-01", "height_cm": 95.0, "weight_kg": 14.0}).status_code == 200
        r = c.post(url, json={"date": "2023-07-01", "height_cm": 37.4})     # 37.4: a height typed in inches
        assert r.status_code == 409 and "Is this right?" in r.json()["detail"]
        assert len(c.get(url).json()) == 1
        assert c.post(url, json={"date": "2023-07-01", "height_cm": 37.4, "confirm": True}).status_code == 200
        rid = c.get(url).json()[-1]["id"]
        assert c.put(f"/api/records/{rid}", json={"date": "2023-07-01", "height_cm": 99.0}).status_code == 200

        # chat: inches are converted by code; a jump comes back as the app's question
        text, err, _ = chat.run_chat_tool("add_measurement", {"child_id": kid["id"], "date": "2024-01-01",
                                                              "height": {"value": 40.5, "unit": "in"}}, ann)
        assert not err and json.loads(text)["saved"]["height_cm"] == 102.9
        text, err, _ = chat.run_chat_tool("add_measurement", {"child_id": kid["id"], "date": "2024-02-01",
                                                              "weight": {"value": 40, "unit": "kg"}}, ann)
        assert err and "Is this right?" in text
        text, err, _ = chat.run_chat_tool("add_measurement", {"child_id": kid["id"], "date": "2024-02-01",
                                                              "weight": {"value": 40, "unit": "kg"}, "confirm": True}, ann)
        assert not err
        text, err, _ = chat.run_chat_tool("add_measurement", {"child_id": kid["id"], "date": "2024-03-01",
                                                              "height": {"value": 3, "unit": "cm", "feet": 1}}, ann)
        assert err and "bad measurement" in text


def test_no_range_for_values_beyond_the_reference_and_chat_quotes_the_card():
    from evaluation import recommend as R
    from test_recommendation import CFG
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = os.path.join(tmp, "rec.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump({**CFG, "bands": R.bands_config("keep_z", [])}, f)
        mod, c, ann = _app(tmp)
        from agents import chat
        kid = c.post("/api/children", json={"name": "Tom", "sex": "male", "birth_date": "2014-01-01"}).json()
        c.post(f"/api/children/{kid['id']}/records", json={"date": "2024-01-01", "height_cm": 168.0, "weight_kg": 32.0})
        os.environ["TINYTREND_RECOMMENDATION"] = cfg_path
        try:
            r = c.post(f"/api/children/{kid['id']}/forecast", json={}).json()
            assert r["ranges"] is None and "talk to a doctor" in r["range_note"] and "height" in r["range_note"]
            out = json.loads(chat.run_chat_tool("get_forecast", {"child_id": kid["id"]}, ann)[0])
            assert out["method"] == "keep_z" and out["predictions"] == r["predictions"] and out["summary"].startswith("Tom")
        finally:
            os.environ.pop("TINYTREND_RECOMMENDATION", None)


def test_extreme_confirmed_measurement_returns_a_forecast_validation_error(tmp_path, monkeypatch):
    mod = _fresh_app(tmp_path)
    monkeypatch.setenv("TINYTREND_RECOMMENDATION", str(tmp_path / "missing.json"))
    monkeypatch.setattr("web.api.has_credentials", lambda: False)
    with TestClient(mod.app, raise_server_exceptions=False) as client:
        assert client.post("/api/auth/signup", json={"username": "ann", "password": "secret-pass"}).status_code == 200
        kid = client.post("/api/children", json={"name": "Emma", "sex": "female", "birth_date": "2020-01-01"}).json()
        url = f"/api/children/{kid['id']}"
        assert client.post(f"{url}/records", json={"date": "2024-01-01", "height_cm": 101,
                                                  "weight_kg": 15}).status_code == 200
        saved = client.post(f"{url}/records", json={"date": "2024-02-01", "height_cm": 45, "confirm": True})
        assert saved.status_code == 200

        for method in ("recommended", "keep_z", "agent"):
            response = client.post(f"{url}/forecast", json={"method": method})
            assert response.status_code == 422
            assert "outside the supported forecast range" in response.json()["detail"]
        assert client.get(f"{url}/records").json()[-1]["height_cm"] == 45
