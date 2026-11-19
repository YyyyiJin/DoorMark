"""The app's data API: children, measurements, forecasts, reference curves, accuracy summary and demo data."""
from __future__ import annotations

import json
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from growth import growth_ref as gr
from web.accounts import current_user
from agents.agent import current_model, env_flag, has_credentials, make_agent, provider
from growth.baselines import baseline_forecast
from agents.error_codes import user_message
from web.storage import DAYS_PER_MONTH, age_months, child_records, db, owned_child, owned_record

ROOT = Path(__file__).resolve().parents[2]
# The app's AI forecasts run without extended thinking (much faster). The evaluation notebook is not affected.
APP_THINKING = env_flag("TINYTREND_APP_THINKING", False)

router = APIRouter()


class ChildIn(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    sex: Literal["male", "female"]
    birth_date: date


class RecordIn(BaseModel):
    date: date
    height_cm: float | None = Field(default=None, gt=30, lt=230)
    weight_kg: float | None = Field(default=None, gt=0.5, lt=250)


def _require_value(r: RecordIn) -> None:
    if r.height_cm is None and r.weight_kg is None:
        raise HTTPException(422, "enter height or weight")


class ForecastIn(BaseModel):
    method: Literal["agent", "keep_z", "knn_z"] = "agent"
    tier: int = Field(default=2, ge=0, le=4)


@router.get("/api/status")
def status():
    ok = has_credentials()
    return {"llm_available": ok, "provider": provider(), "model": current_model() if ok else None}


@router.get("/api/children")
def list_children(user=Depends(current_user)):
    with closing(db()) as con:
        return [dict(r) for r in con.execute("SELECT * FROM children WHERE user_id = ? ORDER BY id", (user["id"],))]


@router.post("/api/children")
def create_child(c: ChildIn, user=Depends(current_user)):
    with closing(db()) as con, con:
        cur = con.execute("INSERT INTO children (name, sex, birth_date, user_id) VALUES (?,?,?,?)",
                          (c.name.strip(), c.sex, c.birth_date.isoformat(), user["id"]))
        return dict(owned_child(con, cur.lastrowid, user))


def _check_age(birth: str, d: str) -> None:
    age = age_months(birth, d)
    if age < 0:
        raise HTTPException(422, f"measurement on {d} is before the birth date")
    if age > gr.MAX_AGE_M:
        raise HTTPException(422, "the growth reference only covers ages up to 20 years")


@router.put("/api/children/{cid}")
def update_child(cid: int, c: ChildIn, user=Depends(current_user)):
    with closing(db()) as con, con:
        owned_child(con, cid, user)
        for (d,) in con.execute("SELECT date FROM records WHERE child_id = ?", (cid,)):
            _check_age(c.birth_date.isoformat(), d)
        con.execute("UPDATE children SET name = ?, sex = ?, birth_date = ? WHERE id = ?",
                    (c.name.strip(), c.sex, c.birth_date.isoformat(), cid))
        return dict(owned_child(con, cid, user))


@router.delete("/api/children/{cid}")
def delete_child(cid: int, user=Depends(current_user)):
    with closing(db()) as con, con:
        owned_child(con, cid, user)
        con.execute("DELETE FROM children WHERE id = ?", (cid,))
    return {"ok": True}


@router.get("/api/children/{cid}/records")
def get_records(cid: int, user=Depends(current_user)):
    with closing(db()) as con:
        return child_records(con, owned_child(con, cid, user))


@router.post("/api/children/{cid}/records")
def add_record(cid: int, r: RecordIn, user=Depends(current_user)):
    _require_value(r)
    with closing(db()) as con, con:
        child = owned_child(con, cid, user)
        _check_age(child["birth_date"], r.date.isoformat())
        con.execute("INSERT INTO records (child_id, date, height_cm, weight_kg) VALUES (?,?,?,?)",
                    (cid, r.date.isoformat(), r.height_cm, r.weight_kg))
        return child_records(con, child)


@router.put("/api/records/{rid}")
def update_record(rid: int, r: RecordIn, user=Depends(current_user)):
    _require_value(r)
    with closing(db()) as con, con:
        child = owned_child(con, owned_record(con, rid, user)["child_id"], user)
        _check_age(child["birth_date"], r.date.isoformat())
        con.execute("UPDATE records SET date = ?, height_cm = ?, weight_kg = ? WHERE id = ?",
                    (r.date.isoformat(), r.height_cm, r.weight_kg, rid))
        return child_records(con, child)


@router.delete("/api/records/{rid}")
def delete_record(rid: int, user=Depends(current_user)):
    with closing(db()) as con, con:
        con.execute("DELETE FROM records WHERE id = ? AND child_id IN (SELECT id FROM children WHERE user_id = ?)",
                    (rid, user["id"]))
    return {"ok": True}


def no_model_message() -> str:
    return f"no model available for provider '{provider()}' (set an API key in .env, or start Ollama)"


FALLBACK_NOTICE = "Showing the keep-percentile baseline instead: {reason}."


@router.post("/api/children/{cid}/forecast")
def forecast(cid: int, f: ForecastIn, user=Depends(current_user)):
    with closing(db()) as con:
        child = owned_child(con, cid, user)
        recs = child_records(con, child)
    if not recs:
        raise HTTPException(422, "add at least one measurement first")
    last_age = recs[-1]["age_months"]
    targets = [round(last_age + 6, 2), round(last_age + 12, 2)]
    if targets[-1] > gr.MAX_AGE_M:
        raise HTTPException(422, "forecast would go beyond 20 years")
    history = [{"age_months": r["age_months"], "height_cm": r["height_cm"], "weight_kg": r["weight_kg"]} for r in recs]
    notice = None
    if f.method == "knn_z":
        fc = baseline_forecast("knn_z", child["sex"], history, targets)
        return {"method": "knn_z", "predictions": fc["predictions"], "explanation": None, "tool_calls": [],
                "served_model": None, "notice": None}
    if f.method == "agent" and has_credentials():
        res = make_agent(tier=f.tier, use_fallbacks=True, thinking=APP_THINKING).forecast(child["sex"], history, targets, language="English")
        if res.valid:
            return {"method": f"agent_tier{f.tier}", "predictions": res.predictions, "explanation": res.explanation,
                    "tool_calls": res.tool_calls, "served_model": res.served_model, "notice": None}
        notice = FALLBACK_NOTICE.format(reason=f"the agent did not return a valid forecast ({user_message(res.error)})")
    elif f.method == "agent":
        notice = FALLBACK_NOTICE.format(reason=no_model_message())
    fc = baseline_forecast("keep_z", child["sex"], history, targets)
    return {"method": "keep_z", "predictions": fc["predictions"], "explanation": None, "tool_calls": [],
            "served_model": None, "notice": notice}


@router.get("/api/reference")
def reference(sex: Literal["male", "female"], measure: Literal["height", "weight"], start: float = 0, end: float = 60):
    start, end = max(0.0, start), min(gr.MAX_AGE_M, end)
    step = max(0.5, (end - start) / 80)
    return gr.get_reference_curve(sex, measure, start, end, step)


@router.get("/api/accuracy")
def accuracy():
    p = ROOT / "results" / "latest_summary.json"
    if not p.exists():
        return {"available": False}
    return {"available": True, **json.loads(p.read_text())}


@router.post("/api/demo")
def load_demo(user=Depends(current_user)):
    """Add two children from the Berkeley study (real measurements, made-up names and birth dates)."""
    from evaluation.tasks import load_children
    kids = load_children()
    picks = [("Demo · Leo", "201"), ("Demo · Mia", "301")]
    made = []
    with closing(db()) as con, con:
        for name, kid_id in picks:
            k = kids.get(kid_id)
            if not k:
                continue
            birth = date(2016, 3, 1)
            cur = con.execute("INSERT INTO children (name, sex, birth_date, user_id) VALUES (?,?,?,?)",
                              (name, k["sex"], birth.isoformat(), user["id"]))
            for r in k["records"]:
                if r["age_months"] > 96:  # first 8 years only, so a forecast is still interesting
                    break
                d = birth + timedelta(days=round(r["age_months"] * DAYS_PER_MONTH))
                con.execute("INSERT INTO records (child_id, date, height_cm, weight_kg) VALUES (?,?,?,?)",
                            (cur.lastrowid, d.isoformat(), r["height_cm"], r["weight_kg"]))
            made.append(cur.lastrowid)
    return {"created": made}
