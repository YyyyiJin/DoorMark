"""The app's data API: children, measurements, forecasts, reference curves, accuracy summary and demo data."""
from __future__ import annotations

import json
from contextlib import closing
from datetime import date, timedelta
from math import isfinite
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from agents import output_checks as OC
from agents.agent import current_model, env_flag, has_credentials, make_agent, provider
from agents.error_codes import user_message
from agents.providers import ollama_digest
from growth import growth_ref as gr
from web import recommendation as rec
from web.accounts import current_user
from web.storage import DAYS_PER_MONTH, age_months, child_records, db, owned_child, owned_record

ROOT = Path(__file__).resolve().parents[2]
# App forecasts run as they were evaluated: thinking on (Claude, Gemini; Ollama models use their own default, and
# qwen3 thinks by default). TINYTREND_APP_THINKING=off makes them faster but unevaluated. Chat has its own setting.
APP_THINKING = env_flag("TINYTREND_APP_THINKING", True)

router = APIRouter()


class ChildIn(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]
    sex: Literal["male", "female"]
    birth_date: date


class RecordIn(BaseModel):
    date: date
    height_cm: float | None = Field(default=None, gt=30, lt=230)
    weight_kg: float | None = Field(default=None, gt=0.5, lt=250)
    confirm: bool = False   # save even when the value jumps from the previous visit (the parent checked it)


def _require_value(r: RecordIn) -> None:
    if r.height_cm is None and r.weight_kg is None:
        raise HTTPException(422, "enter height or weight")


class ForecastIn(BaseModel):
    method: Literal["recommended", "agent", "keep_z", "ridge_z"] = "recommended"
    tier: int = Field(default=2, ge=0, le=3)


def provenance() -> dict:
    """What actually produced an AI forecast: provider, model, model ID (digest) and thinking setting."""
    p, model = provider(), current_model()
    return {"provider": p, "model": model, "digest": ollama_digest(model) if p == "ollama" else None,
            "thinking": "model default" if p == "ollama" else ("on" if APP_THINKING else "off")}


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
    _not_future(c.birth_date, "birth date")
    with closing(db()) as con, con:
        cur = con.execute("INSERT INTO children (name, sex, birth_date, user_id) VALUES (?,?,?,?)",
                          (c.name, c.sex, c.birth_date.isoformat(), user["id"]))
        return dict(owned_child(con, cur.lastrowid, user))


def _not_future(d: date, what: str) -> None:
    """A date after tomorrow is a typo (tomorrow allows for time zones)."""
    if d > date.today() + timedelta(days=1):
        raise HTTPException(422, f"the {what} {d.isoformat()} is in the future")


def _check_age(birth: str, d: str) -> None:
    age = age_months(birth, d)
    if age < 0:
        raise HTTPException(422, f"measurement on {d} is before the birth date")
    if age > gr.MAX_AGE_M:
        raise HTTPException(422, "the growth reference only covers ages up to 20 years")


@router.put("/api/children/{cid}")
def update_child(cid: int, c: ChildIn, user=Depends(current_user)):
    _not_future(c.birth_date, "birth date")
    with closing(db()) as con, con:
        owned_child(con, cid, user)
        for (d,) in con.execute("SELECT date FROM records WHERE child_id = ?", (cid,)):
            _check_age(c.birth_date.isoformat(), d)
        con.execute("UPDATE children SET name = ?, sex = ?, birth_date = ? WHERE id = ?",
                    (c.name, c.sex, c.birth_date.isoformat(), cid))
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


JUMP_HINT = "Is this right? A typo or another unit (inches, pounds) often causes this. Confirm to save it anyway."


def _jump_check(con, child, r: RecordIn, record_id: int | None = None) -> None:
    """Refuse (409) a value that jumps more than 1 z from the previous visit, or a height that went down, unless the
    parent confirms it: such jumps are usually typos or unit mix-ups, which Study B shows a model may not catch."""
    if r.confirm:
        return
    d = r.date.isoformat()
    before = [x for x in child_records(con, child) if x["date"] < d and x["id"] != record_id]
    jumps = []
    for key, value in (("height_cm", r.height_cm), ("weight_kg", r.weight_kg)):
        prev = next((x for x in reversed(before) if x[key]), None)   # the last earlier visit with this measure
        if value is None or prev is None:
            continue
        try:
            flags = gr.check_growth_flags(child["sex"], age_months(child["birth_date"], d), **{key: value},
                                          previous={"age_months": prev["age_months"], key: prev[key]})["flags"]
        except gr.GrowthRefError:
            continue
        m, unit = ("height", "cm") if key == "height_cm" else ("weight", "kg")
        if any("decreased" in f for f in flags):
            jumps.append(f"{m} {value:g} {unit} is lower than at the visit of {prev['date']} ({prev[key]:g} {unit})")
        elif any(" since " in f for f in flags):   # more than 1 z off the last visit: say it in percentiles
            now = gr.compute_zscore(child["sex"], age_months(child["birth_date"], d), m, value)["percentile"]
            then = gr.compute_zscore(child["sex"], prev["age_months"], m, prev[key])["percentile"]
            jumps.append(f"{m} {value:g} {unit} is {_pct_words(now)}, but at the visit of {prev['date']} it was "
                         f"{_pct_words(then)}")
    if jumps:
        raise HTTPException(409, f"{_sentence('; '.join(jumps))}. {JUMP_HINT}")


def _sentence(t: str) -> str:
    return t[:1].upper() + t[1:]


def _pct_words(p: float) -> str:
    if p > 99.5:
        return "above the 99th percentile"
    if p < 0.5:
        return "below the 1st percentile"
    return f"at the {rec.ordinal(round(p))} percentile"


@router.post("/api/children/{cid}/records")
def add_record(cid: int, r: RecordIn, user=Depends(current_user)):
    _require_value(r)
    _not_future(r.date, "measurement date")
    with closing(db()) as con, con:
        child = owned_child(con, cid, user)
        _check_age(child["birth_date"], r.date.isoformat())
        _jump_check(con, child, r)
        con.execute("INSERT INTO records (child_id, date, height_cm, weight_kg) VALUES (?,?,?,?)",
                    (cid, r.date.isoformat(), r.height_cm, r.weight_kg))
        return child_records(con, child)


@router.put("/api/records/{rid}")
def update_record(rid: int, r: RecordIn, user=Depends(current_user)):
    _require_value(r)
    _not_future(r.date, "measurement date")
    with closing(db()) as con, con:
        child = owned_child(con, owned_record(con, rid, user)["child_id"], user)
        _check_age(child["birth_date"], r.date.isoformat())
        _jump_check(con, child, r, record_id=rid)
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


OUT_OF_RANGE = "A measurement is outside the supported forecast range. Check the child's height and weight."


def _baseline(method: str, sex: str, history: list[dict], targets: list[float],
              cfg: dict | None) -> tuple[str, list[dict], str | None]:
    """(method used, predictions, notice) for keep_z / ridge_z (web/recommendation.py); 422 when a measurement is
    outside the reference."""
    try:
        used, fc, notice = rec.non_ai_forecast(method, sex, history, targets, cfg)
    except gr.GrowthRefError as exc:
        raise HTTPException(422, OUT_OF_RANGE) from exc
    return used, fc["predictions"], notice


def _agent(child, history: list[dict], targets: list[float], tier: int, research: bool) -> dict:
    """The fields an AI forecast adds to the answer, or only a notice (and provenance) when there is none to show."""
    if not has_credentials():
        return {"notice": FALLBACK_NOTICE.format(reason=no_model_message())}
    res = make_agent(tier=tier, use_fallbacks=True, thinking=APP_THINKING).forecast(child["sex"], history, targets, language="English")
    out = {"provenance": {**provenance(), "served_model": res.served_model}}
    if not res.valid:
        out["notice"] = FALLBACK_NOTICE.format(reason=f"the agent did not return a valid forecast ({user_message(res.error)})")
        return out
    # code checks on the agent's answer (agents/output_checks.py): percentile claims in its explanation, and in the
    # research view a cap on how far it moves the child off their line (the study's tiers stay uncapped, so the
    # recommended forecast, if it is ever an agent, is served as it was measured)
    preds, capped = res.predictions, None
    if research:
        preds, changes = OC.limit_moves(child["sex"], history, preds)
        capped = {"limit_z": OC.MOVE_LIMIT_Z, "changes": changes}
    out.update(method=f"agent_tier{tier}", predictions=preds, explanation=res.explanation, tool_calls=res.tool_calls,
               served_model=res.served_model, move_limit=capped,
               explanation_check=OC.explanation_report(res.explanation, child["sex"], history, res.predictions))
    return out


@router.post("/api/children/{cid}/forecast")
def forecast(cid: int, f: ForecastIn, user=Depends(current_user)):
    """One forecast at +6 and +12 months. method="recommended" runs the configured method and adds its measured
    error range, a template explanation and the evidence; the other methods are the research view."""
    with closing(db()) as con:
        child = owned_child(con, cid, user)
        recs = child_records(con, child)
    if not recs:
        raise HTTPException(422, "add at least one measurement first")
    last_age = recs[-1]["age_months"]
    targets = rec.forecast_targets(last_age)
    if targets is None:
        raise HTTPException(422, "forecast would go beyond 20 years")
    history = [{"age_months": r["age_months"], "height_cm": r["height_cm"], "weight_kg": r["weight_kg"]} for r in recs]
    recommended = f.method == "recommended"
    cfg = rec.load_config() if recommended or f.method == "ridge_z" else None   # ridge_z: the saved, evaluated weights
    method = rec.servable_method(cfg, last_age) if recommended else f"agent_tier{f.tier}" if f.method == "agent" else f.method

    out = {"method": "keep_z", "predictions": None, "explanation": None, "tool_calls": [], "served_model": None,
           "provenance": None, "notice": None}
    tier = rec.agent_tier(method)
    if tier is None:
        out["method"], out["predictions"], out["notice"] = _baseline(method, child["sex"], history, targets, cfg)
    else:
        out.update(_agent(child, history, targets, tier, research=f.method == "agent"))
    if out["predictions"] is None:   # the agent gave none: the keep-percentile baseline, with the notice saying why
        out["predictions"] = _baseline("keep_z", child["sex"], history, targets, cfg)[1]
    if recommended:
        out.update(recommended=True, **rec.card(cfg, child["name"], child["sex"], history, out["method"], last_age,
                                                out["predictions"], out["provenance"]))
    return out


@router.get("/api/reference")
def reference(sex: Literal["male", "female"], measure: Literal["height", "weight"], start: float = 0, end: float = 60):
    if not isfinite(start) or not isfinite(end):
        raise HTTPException(422, "reference ages must be finite numbers")
    start, end = max(0.0, start), min(gr.MAX_AGE_M, end)
    if end < start:
        raise HTTPException(422, "reference start must be at or before end within the 0–240 month range")
    step = max(0.5, (end - start) / 80)
    return gr.get_reference_curve(sex, measure, start, end, step)


@router.get("/api/recommendation")
def recommendation():
    """What the forecast card recommends and why: the method, the dev selection numbers and the measured ranges."""
    cfg = rec.load_config()
    if not cfg:
        return {"available": False}
    keys = ("method", "by_age", "selected_on", "ranges_from", "selection", "coverage", "min_values", "min_children",
            "test_children", "bands", "model")
    return {"available": True, **{k: cfg.get(k) for k in keys}}


@router.get("/api/accuracy")
def accuracy():
    p = ROOT / "results" / "latest_summary.json"
    if not p.exists():
        return {"available": False}
    return {"available": True, **json.loads(p.read_text(encoding="utf-8"))}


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
