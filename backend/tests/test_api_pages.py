"""The API endpoints behind the chart, the Accuracy page, the demo button and the status line, plus the forecast's
own refusals. Each one is what a page shows, so a broken one is a broken page."""
import json
import sys

import pytest
from starlette.testclient import TestClient

from growth import growth_ref as gr
from test_accounts import _fresh_app


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("TINYTREND_RECOMMENDATION", str(tmp_path / "missing.json"))
    mod = _fresh_app(tmp_path)
    c = TestClient(mod.app)
    assert c.post("/api/auth/signup", json={"username": "ann", "password": "secret-pass"}).status_code == 200
    return sys.modules["web.api"], c


def test_status_says_whether_a_model_is_there(app, monkeypatch):
    api, c = app
    monkeypatch.setattr(api, "has_credentials", lambda: False)
    off = c.get("/api/status").json()
    assert off["llm_available"] is False and off["model"] is None
    monkeypatch.setattr(api, "has_credentials", lambda: True)
    monkeypatch.setattr(api, "current_model", lambda: "qwen3:8b")
    assert c.get("/api/status").json()["model"] == "qwen3:8b"


def test_provenance_names_the_ollama_model_id(monkeypatch):
    import web.api as api
    monkeypatch.setattr(api, "provider", lambda: "ollama")
    monkeypatch.setattr(api, "current_model", lambda: "qwen3:8b")
    monkeypatch.setattr(api, "ollama_digest", lambda m: "500a1f067a9f")
    assert api.provenance() == {"provider": "ollama", "model": "qwen3:8b", "digest": "500a1f067a9f",
                                "thinking": "model default"}


def test_reference_chart_is_clamped_to_the_reference_ages(app):
    _, c = app
    r = c.get("/api/reference", params={"sex": "female", "measure": "height", "start": -12, "end": 400}).json()
    ages = [p["age_months"] for p in r["points"]]
    assert ages[0] == 0 and ages[-1] == gr.MAX_AGE_M and len(ages) <= 82
    assert c.get("/api/reference", params={"sex": "girl", "measure": "height"}).status_code == 422
    assert c.get("/api/reference", params={"sex": "female", "measure": "bmi"}).status_code == 422


def test_accuracy_page_reads_the_saved_summary(app, tmp_path, monkeypatch):
    api, c = app
    monkeypatch.setattr(api, "ROOT", tmp_path)
    assert c.get("/api/accuracy").json() == {"available": False}
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "latest_summary.json").write_text(json.dumps({"split": "test", "n_children": 102}), encoding="utf-8")
    assert c.get("/api/accuracy").json() == {"available": True, "split": "test", "n_children": 102}


def test_demo_adds_two_children_with_their_first_eight_years(app):
    _, c = app
    made = c.post("/api/demo").json()["created"]
    kids = c.get("/api/children").json()
    assert len(made) == 2 and sorted(k["name"] for k in kids) == ["Demo · Leo", "Demo · Mia"]
    for k in kids:
        recs = c.get(f"/api/children/{k['id']}/records").json()
        assert recs and max(r["age_months"] for r in recs) <= 96
        assert c.post(f"/api/children/{k['id']}/forecast", json={"method": "keep_z"}).status_code == 200


def test_demo_needs_a_login(tmp_path):
    c = TestClient(_fresh_app(tmp_path).app)
    assert c.post("/api/demo").status_code == 401


def test_forecast_refuses_without_measurements_and_past_twenty_years(app):
    _, c = app
    kid = c.post("/api/children", json={"name": "Sam", "sex": "male", "birth_date": "2006-03-01"}).json()
    url = f"/api/children/{kid['id']}/forecast"
    r = c.post(url, json={"method": "keep_z"})
    assert r.status_code == 422 and r.json()["detail"] == "add at least one measurement first"
    c.post(f"/api/children/{kid['id']}/records", json={"date": "2025-06-01", "height_cm": 176.0, "weight_kg": 68.0,
                                                       "confirm": True})
    r = c.post(url, json={"method": "keep_z"})
    assert r.status_code == 422 and "beyond 20 years" in r.json()["detail"]


def test_research_view_without_a_model_falls_back_and_says_why(app, monkeypatch):
    api, c = app
    monkeypatch.setattr(api, "has_credentials", lambda: False)
    monkeypatch.setattr(api, "make_agent", lambda **k: pytest.fail("no model: the agent must not be called"))
    kid = c.post("/api/children", json={"name": "Ana", "sex": "female", "birth_date": "2020-05-10"}).json()
    c.post(f"/api/children/{kid['id']}/records", json={"date": "2024-05-10", "height_cm": 100.5, "weight_kg": 16.2})
    url = f"/api/children/{kid['id']}/forecast"
    r = c.post(url, json={"method": "agent", "tier": 1}).json()
    keep = c.post(url, json={"method": "keep_z"}).json()
    assert r["method"] == "keep_z" and r["predictions"] == keep["predictions"]
    assert r["notice"].startswith("Showing the keep-percentile baseline instead")
    assert c.post(url, json={"method": "agent", "tier": 7}).status_code == 422
    assert c.post(url, json={"method": "magic"}).status_code == 422


def test_someone_elses_child_is_not_found(app):
    _, c = app
    kid = c.post("/api/children", json={"name": "Ana", "sex": "female", "birth_date": "2020-05-10"}).json()
    other = TestClient(c.app)
    other.cookies.clear()
    assert other.post("/api/auth/signup", json={"username": "bob", "password": "bob-pass-1"}).status_code == 200
    for call in (lambda: other.post(f"/api/children/{kid['id']}/forecast", json={}),
                 lambda: other.get(f"/api/children/{kid['id']}/records"),
                 lambda: other.delete(f"/api/children/{kid['id']}")):
        assert call().status_code == 404
