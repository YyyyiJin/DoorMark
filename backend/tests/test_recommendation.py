"""The recommended forecast: selection rule, signed error ranges, the app's ridge_z, and the forecast endpoint."""
import json
import os
import tempfile

import pytest
from starlette.testclient import TestClient

from agents.agent import AgentResult
from agents.error_codes import NO_SUBMIT, run_error
from evaluation import recommend as R
from evaluation import stat_baseline as SB
from evaluation.task_sets import main_tasks
from web import recommendation as rec

from test_accounts import _fresh_app


def _rows(bias: float, n_children: int = 12, per_child: int = 3, cutoff: float = 120, horizon: int = 6):
    """Fake score rows of a method that always forecasts `bias` cm too low."""
    return [{"method": "m", "task_id": f"{c}@{k}", "child_id": str(c), "cutoff_months": cutoff, "horizon": horizon,
             "measure": "height", "true": 140.0 + k, "pred": 140.0 + k - bias, "valid": True,
             "target_age_months": cutoff + horizon}
            for c in range(n_children) for k in range(per_child)]


def test_range_keeps_the_sign_of_the_bias():
    g = R.signed_ranges(_rows(bias=1.0))[((108, 156), 6, "height")]
    assert g["p10"] == pytest.approx(1.0) and g["p90"] == pytest.approx(1.0)   # forecasts 1 cm short: band shifted up
    assert (g["n"], g["children"]) == (36, 12)


def test_small_groups_get_no_range():
    g = R.signed_ranges(_rows(bias=0.5, n_children=9, per_child=4))[((108, 156), 6, "height")]
    assert g["p10"] is None and g["n"] == 36 and g["children"] == 9


def test_selection_ties_go_to_the_simpler_method():
    keep, close, better = _rows(0.0), _rows(0.0), _rows(0.0)
    for r in keep:
        r["pred"] = r["true"] - 1.00
    for r in close:
        r["pred"] = r["true"] - 0.97
    for r in better:
        r["pred"] = r["true"] - 0.50
    assert R.select_method({"keep_z": keep, "ridge_z": close})["method"] == "keep_z"
    assert R.select_method({"keep_z": keep, "ridge_z": better})["method"] == "ridge_z"
    failed = [dict(r, valid=False, pred=None) for r in better]   # failed forecasts count as keep_z
    assert R.select_method({"keep_z": keep, "ridge_z": close, "strat_x": failed})["dev_height_mae_filled"]["strat_x"] == 1.0


def test_app_ridge_matches_the_evaluation_rows():
    dev, test = main_tasks("dev"), main_tasks("test")[:15]
    w = SB.fit_all(dev)
    rows = {(r["task_id"], r["target_age_months"], r["measure"]): r["pred"] for r in SB.run_ridge(dev, test)}
    for t in test:
        for p in SB.predict(w, t.sex, t.history, t.target_ages)["predictions"]:
            for m, key in (("height", "height_cm"), ("weight", "weight_kg")):
                if (t.task_id, p["target_age_months"], m) in rows:
                    assert p[key] == pytest.approx(rows[(t.task_id, p["target_age_months"], m)], abs=1e-9)


CFG = {"method": "keep_z", "coverage": [10, 90], "test_children": 102, "model": None,
       "ridge": {"feature_version": SB.FEATURE_VERSION, "weights": None},
       "bands": R.bands_config("keep_z", _rows(1.0, cutoff=120, horizon=6) + _rows(1.0, cutoff=120, horizon=12))}


def test_ranges_only_for_the_configured_method_and_studied_ages():
    preds = [{"target_age_months": 126.0, "height_cm": 140.0, "weight_kg": None},
             {"target_age_months": 132.0, "height_cm": 143.0, "weight_kg": None}]
    rng, note, ev = rec.ranges(CFG, "keep_z", 120.0, preds)
    assert rng[0]["height_cm"] == [141.0, 141.0] and rng[1]["height_cm"] == [144.0, 144.0] and ev["children"] == 12
    assert rng[0]["weight_kg"] is None and note   # weight group is empty: said, not hidden
    assert rec.ranges(CFG, "ridge_z", 120.0, preds)[0] is None            # a fallback never gets the range
    assert rec.ranges(CFG, "keep_z", 100.0, preds)[0] is None             # 100 months: no study cutoff within a year
    assert rec.ranges(None, "keep_z", 120.0, preds)[1].startswith("no recommendation file")
    ai = {**CFG, "method": "agent_tier2", "model": {"name": "qwen3:8b", "digest": "500a1f067a9f"}}
    assert rec.ranges(ai, "agent_tier2", 120.0, preds, {"model": "qwen3:8b", "digest": "other"})[0] is None
    assert rec.ranges(ai, "agent_tier2", 120.0, preds, {"model": "qwen3:8b", "digest": "500a1f067a9f"})[0]


def test_ranges_stop_at_the_who_cdc_boundary_even_when_the_band_has_enough_data():
    cfg = {**CFG, "bands": R.bands_config("keep_z", _rows(1, cutoff=18, horizon=6))}
    assert cfg["bands"][0]["range"]["height"]["6"]["n"] == 36
    # A forecast just before 24 months can use the band, but one at exactly 24 months crosses the reference.
    inside = [{"target_age_months": 23.99, "height_cm": 85.0, "weight_kg": None}]
    crosses = [{"target_age_months": 24.0, "height_cm": 85.0, "weight_kg": None}]

    ranges, _, _ = rec.ranges(cfg, "keep_z", 17.99, inside)
    assert ranges[0]["height_cm"] == [86.0, 86.0]
    ranges, why, evidence = rec.ranges(cfg, "keep_z", 18.0, crosses)
    assert ranges is None and evidence is None
    assert "comparable study forecasts" in why


def test_template_explanation_names_the_child():
    recs = [{"age_months": 120.0, "height_cm": 140.0, "weight_kg": 33.0}]
    preds = [{"target_age_months": 132.0, "height_cm": 146.0, "weight_kg": 36.0}]
    s = rec.explain("Ana", "female", recs, preds, "keep_z")
    assert s.startswith("Ana is near the ") and "percentile for height" in s and "same percentile line" in s
    assert "statistical model" in rec.explain("Ana", "female", recs, preds, "ridge_z")


def test_forecast_endpoint_recommended_and_research_methods():
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = os.path.join(tmp, "recommendation.json")
        mod = _fresh_app(tmp)
        c = TestClient(mod.app)
        c.post("/api/auth/signup", json={"username": "ann", "password": "secret-pass"})
        kid = c.post("/api/children", json={"name": "Emma", "sex": "female", "birth_date": "2014-01-01"}).json()
        for d, h, w in (("2022-01-01", 127.0, 25.0), ("2023-01-01", 133.0, 28.5), ("2024-01-01", 138.5, 32.0)):
            c.post(f"/api/children/{kid['id']}/records", json={"date": d, "height_cm": h, "weight_kg": w})
        url = f"/api/children/{kid['id']}/forecast"

        os.environ["TINYTREND_RECOMMENDATION"] = os.path.join(tmp, "missing.json")
        try:
            r = c.post(url, json={}).json()   # default: recommended; no config yet -> keep_z, no range, said why
            assert r["method"] == "keep_z" and r["recommended"] and r["ranges"] is None and "no recommendation" in r["range_note"]
            assert r["summary"].startswith("Emma is near the ")
            assert c.get("/api/recommendation").json() == {"available": False}

            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(CFG, f)
            os.environ["TINYTREND_RECOMMENDATION"] = cfg_path
            r = c.post(url, json={"method": "recommended"}).json()
            keep = c.post(url, json={"method": "keep_z"}).json()
            assert r["method"] == "keep_z" and r["predictions"] == keep["predictions"]
            h6 = r["ranges"][0]["height_cm"]
            assert h6 == [round(r["predictions"][0]["height_cm"] + 1.0, 2)] * 2
            assert "ranges" not in keep   # research methods carry no range

            info = c.get("/api/recommendation").json()   # the Accuracy page's "why this method" section
            assert info["available"] and info["method"] == "keep_z" and len(info["bands"]) == 4

            ridge = c.post(url, json={"method": "ridge_z"}).json()   # CFG saves no weights: the app does not fit any
            assert ridge["method"] == "keep_z" and "no ridge_z weights" in ridge["notice"]

            weights = SB.fit_all(main_tasks("dev"))
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump({**CFG, "ridge": {"feature_version": SB.FEATURE_VERSION, "weights": weights}}, f)
            ridge = c.post(url, json={"method": "ridge_z"}).json()   # the saved weights, as evaluated
            assert ridge["method"] == "ridge_z" and ridge["notice"] is None
            hist = [{"age_months": rr["age_months"], "height_cm": rr["height_cm"], "weight_kg": rr["weight_kg"]}
                    for rr in c.get(f"/api/children/{kid['id']}/records").json()]
            assert ridge["predictions"] == SB.predict(weights, "female", hist, [p["target_age_months"] for p in
                                                                                 ridge["predictions"]])["predictions"]
            assert ridge["predictions"][0]["height_cm"] != keep["predictions"][0]["height_cm"]
        finally:
            os.environ.pop("TINYTREND_RECOMMENDATION", None)


@pytest.mark.parametrize("model_available", [False, True])
def test_recommended_agent_fallback_has_no_agent_error_range(tmp_path, monkeypatch, model_available):
    mod = _fresh_app(tmp_path)
    config = tmp_path / "recommendation.json"
    config.write_text(json.dumps({**CFG, "method": "agent_tier2"}), encoding="utf-8")
    monkeypatch.setenv("TINYTREND_RECOMMENDATION", str(config))
    monkeypatch.setattr(mod.api, "has_credentials", lambda: model_available)

    class InvalidAgent:
        def forecast(self, *args, **kwargs):
            return AgentResult(valid=False, error=run_error(NO_SUBMIT), served_model="fake")

    def make_agent(**kwargs):
        assert model_available, "An unavailable model should not be called"
        return InvalidAgent()

    monkeypatch.setattr(mod.api, "make_agent", make_agent)
    monkeypatch.setattr(mod.api, "provenance", lambda: {"model": "fake"})
    with TestClient(mod.app) as client:
        assert client.post("/api/auth/signup", json={"username": "ann", "password": "secret-pass"}).status_code == 200
        created = client.post("/api/children", json={"name": "Emma", "sex": "female", "birth_date": "2014-01-01"})
        assert created.status_code == 200
        child = f"/api/children/{created.json()['id']}"
        assert client.post(f"{child}/records", json={"date": "2024-01-01", "height_cm": 138.5,
                                                    "weight_kg": 32.0}).status_code == 200
        fallback = client.post(f"{child}/forecast", json={})
        keep = client.post(f"{child}/forecast", json={"method": "keep_z"})

    assert fallback.status_code == keep.status_code == 200
    result = fallback.json()
    assert result["method"] == "keep_z" and result["predictions"] == keep.json()["predictions"]
    assert result["ranges"] is None
    assert "recommended method did not produce this forecast" in result["range_note"]
    reason = "did not return a valid forecast" if model_available else "no model available"
    assert reason in result["notice"]


def _choice(rows_keep_bias: float, rows_ridge_bias: float, cutoff: float) -> dict:
    keep, ridge = _rows(rows_keep_bias, cutoff=cutoff), _rows(rows_ridge_bias, cutoff=cutoff)
    return {"keep_z": [dict(r, method="keep_z") for r in keep], "ridge_z": [dict(r, method="ridge_z") for r in ridge]}


def test_selection_by_band_applies_the_same_rule_within_each_band():
    young, old = _choice(0.5, 0.9, cutoff=48), _choice(0.9, 0.5, cutoff=120)
    rows = {m: young[m] + old[m] for m in young}
    by = {tuple(c["ages_months"]): c for c in R.select_by_band(rows)}
    assert by[(24, 108)]["method"] == "keep_z" and by[(108, 156)]["method"] == "ridge_z"
    assert by[(0, 24)]["method"] == "keep_z" and by[(0, 24)]["dev_children"] == 0   # no dev rows: the simplest
    assert by[(108, 156)]["dev_height_mae_filled"] == {"keep_z": 0.9, "ridge_z": 0.5} and by[(24, 108)]["dev_children"] == 12
    cfg = R.bands_config_by_band(list(by.values()), rows)
    assert [b["method"] for b in cfg] == ["keep_z", "keep_z", "ridge_z", "keep_z"]
    assert cfg[2]["range"]["height"]["6"]["p10"] == pytest.approx(0.5)   # ridge's own errors, not keep_z's


def test_recommended_forecast_follows_the_age_band():
    weights = SB.fit_all(main_tasks("dev"))
    bands = R.bands_config("keep_z", _rows(1.0, cutoff=120, horizon=6) + _rows(1.0, cutoff=120, horizon=12))
    for b in bands:
        b["method"] = "ridge_z" if b["ages_months"][0] >= 108 else "keep_z"
    cfg = {**CFG, "by_age": True, "bands": bands, "ridge": {"feature_version": SB.FEATURE_VERSION, "weights": weights}}
    assert rec.servable_method(cfg, 60.0) == "keep_z" and rec.servable_method(cfg, 120.0) == "ridge_z"
    assert rec.servable_method({**cfg, "by_age": False}, 120.0) == "keep_z" and rec.servable_method(cfg) == "keep_z"
    preds = [{"target_age_months": 126.0, "height_cm": 140.0, "weight_kg": None}]
    assert rec.ranges(cfg, "ridge_z", 120.0, preds)[0] and rec.ranges(cfg, "keep_z", 120.0, preds)[0] is None

    with tempfile.TemporaryDirectory() as tmp:
        mod = _fresh_app(tmp)
        c = TestClient(mod.app)
        c.post("/api/auth/signup", json={"username": "bea", "password": "secret-pass"})
        kid = c.post("/api/children", json={"name": "Emma", "sex": "female", "birth_date": "2014-01-01"}).json()
        for d, h, w in (("2022-01-01", 127.0, 25.0), ("2023-01-01", 133.0, 28.5), ("2024-01-01", 138.5, 32.0)):
            c.post(f"/api/children/{kid['id']}/records", json={"date": d, "height_cm": h, "weight_kg": w})
        cfg_path = os.path.join(tmp, "recommendation.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        os.environ["TINYTREND_RECOMMENDATION"] = cfg_path
        try:
            r = c.post(f"/api/children/{kid['id']}/forecast", json={"method": "recommended"}).json()
            ridge = c.post(f"/api/children/{kid['id']}/forecast", json={"method": "ridge_z"}).json()
            assert r["method"] == "ridge_z" and r["predictions"] == ridge["predictions"] and r["ranges"]   # 10 y: ridge
            assert "statistical model" in r["summary"]
            assert c.get("/api/recommendation").json()["by_age"] is True
        finally:
            os.environ.pop("TINYTREND_RECOMMENDATION", None)
