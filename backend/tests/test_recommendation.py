"""The recommended forecast: selection rule, signed error ranges, the app's ridge_z, and the forecast endpoint."""
import json
import os
import tempfile

import pytest
from starlette.testclient import TestClient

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

            with open(cfg_path, "w") as f:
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

            ridge = c.post(url, json={"method": "ridge_z"}).json()
            assert ridge["method"] == "ridge_z" and ridge["predictions"][0]["height_cm"] != keep["predictions"][0]["height_cm"]
        finally:
            os.environ.pop("TINYTREND_RECOMMENDATION", None)
