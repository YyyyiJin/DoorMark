"""The app's main flow end to end, as a parent clicks through it: sign up, add a child, add and fix measurements,
get the forecast, clean up and log out. Each step checks what the page shows, including the error messages."""
import os
import tempfile
from datetime import date, timedelta

import pytest
from starlette.testclient import TestClient

from test_accounts import _fresh_app


@pytest.mark.parametrize(("start", "end"), [(24, 23), (241, 260), (-20, -1), ("nan", 12), (12, "inf")])
def test_bad_reference_ranges_return_validation_errors(tmp_path, start, end):
    with TestClient(_fresh_app(tmp_path).app, raise_server_exceptions=False) as client:
        response = client.get("/api/reference", params={"sex": "female", "measure": "height", "start": start, "end": end})

    assert response.status_code == 422
    assert "reference" in response.json()["detail"]


def test_reference_ranges_still_clip_to_the_supported_ages(tmp_path):
    with TestClient(_fresh_app(tmp_path).app) as client:
        response = client.get("/api/reference", params={"sex": "female", "measure": "height", "start": -10, "end": 250})

    assert response.status_code == 200
    points = response.json()["points"]
    assert (points[0]["age_months"], points[0]["reference"]) == (0.0, "who")
    assert (points[-1]["age_months"], points[-1]["reference"]) == (240.0, "cdc")


def test_parent_flow_from_signup_to_logout():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["TINYTREND_RECOMMENDATION"] = os.path.join(tmp, "missing.json")
        try:
            c = TestClient(_fresh_app(tmp).app)
            # the page and its script load
            assert c.get("/").status_code == 200 and "tinyTrend" in c.get("/").text
            assert c.get("/static/app.js").status_code == 200

            # sign up; a new account starts empty
            assert c.post("/api/auth/signup", json={"username": "pat", "password": "secret-pass"}).status_code == 200
            assert c.get("/api/children").json() == []

            # a birth date in the future is a typo
            future = (date.today() + timedelta(days=30)).isoformat()
            r = c.post("/api/children", json={"name": "Ana", "sex": "female", "birth_date": future})
            assert r.status_code == 422 and "in the future" in r.json()["detail"]
            kid = c.post("/api/children", json={"name": "Ana", "sex": "female", "birth_date": "2020-05-10"}).json()
            assert c.put(f"/api/children/{kid['id']}", json={"name": "Ana", "sex": "female",
                                                             "birth_date": future}).status_code == 422
            recs = f"/api/children/{kid['id']}/records"

            # measurements: an empty one, a future one and one before birth are refused with a reason
            assert c.post(recs, json={"date": "2024-05-10"}).json()["detail"] == "enter height or weight"
            assert "in the future" in c.post(recs, json={"date": future, "height_cm": 110}).json()["detail"]
            assert "before the birth date" in c.post(recs, json={"date": "2019-01-01", "height_cm": 50}).json()["detail"]
            c.post(recs, json={"date": "2024-05-10", "height_cm": 100.5, "weight_kg": 16.2})
            rows = c.post(recs, json={"date": "2025-05-10", "height_cm": 107.4, "weight_kg": 18.1}).json()
            assert [x["height_cm"] for x in rows] == [100.5, 107.4] and rows[-1]["height_percentile"] is not None

            # a jump is held until the parent confirms; the reason is in percentiles, not z-scores
            r = c.post(recs, json={"date": "2025-11-10", "height_cm": 125.4})
            assert r.status_code == 409
            msg = r.json()["detail"]
            assert msg.startswith("Height 125.4 cm is above the 99th percentile, but at the visit of 2025-05-10 it was at the ")
            assert " z " not in msg and "Confirm to save it anyway" in msg
            assert len(c.get(recs).json()) == 2   # nothing saved yet
            r = c.post(recs, json={"date": "2025-11-10", "height_cm": 98.0, "confirm": True})   # a shrink, confirmed
            assert r.status_code == 200 and len(r.json()) == 3
            shrink = r.json()[-1]

            # fixing the typo: the edit is checked too (a drop needs confirming), then saved as the right value
            put = c.put(f"/api/records/{shrink['id']}", json={"date": "2025-11-10", "height_cm": 97.5})
            assert put.status_code == 409 and "lower than at the visit of 2025-05-10 (107.4 cm)" in put.json()["detail"]
            fixed = c.put(f"/api/records/{shrink['id']}", json={"date": "2025-11-10", "height_cm": 110.6}).json()
            assert fixed[-1]["height_cm"] == 110.6

            # the default forecast: the recommended method, 6 and 12 months after the last visit, a summary by name
            f = c.post(f"/api/children/{kid['id']}/forecast", json={}).json()
            assert f["recommended"] and f["method"] == "keep_z" and f["summary"].startswith("Ana")
            assert [p["target_age_months"] for p in f["predictions"]] == [
                round(fixed[-1]["age_months"] + 6, 2), round(fixed[-1]["age_months"] + 12, 2)]
            assert all(p["height_cm"] > 110.6 for p in f["predictions"])

            # delete a measurement, then the child
            assert c.delete(f"/api/records/{shrink['id']}").status_code == 200 and len(c.get(recs).json()) == 2
            assert c.delete(f"/api/children/{kid['id']}").status_code == 200 and c.get("/api/children").json() == []

            # log out: the data API is closed again
            assert c.post("/api/auth/logout").status_code == 200
            assert c.get("/api/children").status_code == 401
        finally:
            os.environ.pop("TINYTREND_RECOMMENDATION", None)
