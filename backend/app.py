"""tinyTrend app server (FastAPI + SQLite). Serves the web app in ../frontend.

Run:  cd backend && uvicorn app:app --reload
Then open http://localhost:8000
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import growth_ref as gr
from agent import current_model, has_credentials, make_agent, provider
from baselines import baseline_forecast

ROOT = Path(__file__).resolve().parents[1]
DB = Path(__file__).parent / "data" / "app.db"
DAYS_PER_MONTH = 30.4375

app = FastAPI(title="tinyTrend")


# ------------------------------------------------------------------ storage
def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_db() -> None:
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(db()) as con, con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS children (
            id INTEGER PRIMARY KEY, name TEXT NOT NULL, sex TEXT NOT NULL CHECK (sex IN ('male','female')),
            birth_date TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY, child_id INTEGER NOT NULL REFERENCES children(id) ON DELETE CASCADE,
            date TEXT NOT NULL, height_cm REAL, weight_kg REAL);
        """)


init_db()


class ChildIn(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    sex: Literal["male", "female"]
    birth_date: date


class RecordIn(BaseModel):
    date: date
    height_cm: float | None = Field(default=None, gt=30, lt=230)
    weight_kg: float | None = Field(default=None, gt=0.5, lt=250)


class ForecastIn(BaseModel):
    method: Literal["agent", "keep_z"] = "agent"
    tier: int = Field(default=2, ge=0, le=3)


def _child(con, cid: int) -> sqlite3.Row:
    row = con.execute("SELECT * FROM children WHERE id = ?", (cid,)).fetchone()
    if not row:
        raise HTTPException(404, "child not found")
    return row


def _age_months(birth: str, d: str) -> float:
    return round((date.fromisoformat(d) - date.fromisoformat(birth)).days / DAYS_PER_MONTH, 2)


def _records(con, child: sqlite3.Row) -> list[dict]:
    rows = con.execute("SELECT * FROM records WHERE child_id = ? ORDER BY date", (child["id"],)).fetchall()
    out = []
    for r in rows:
        rec = dict(r)
        rec["age_months"] = _age_months(child["birth_date"], r["date"])
        for m, key in (("height", "height_cm"), ("weight", "weight_kg")):
            v = r[key]
            rec[f"{m}_percentile"] = None
            if v and 0 <= rec["age_months"] <= gr.MAX_AGE_M:
                rec[f"{m}_percentile"] = round(gr.compute_zscore(child["sex"], rec["age_months"], m, v)["percentile"], 1)
        out.append(rec)
    return out


# ------------------------------------------------------------------ API
@app.get("/api/status")
def status():
    ok = has_credentials()
    return {"llm_available": ok, "provider": provider(), "model": current_model() if ok else None}


@app.get("/api/children")
def list_children():
    with closing(db()) as con:
        return [dict(r) for r in con.execute("SELECT * FROM children ORDER BY id")]


@app.post("/api/children")
def create_child(c: ChildIn):
    with closing(db()) as con, con:
        cur = con.execute("INSERT INTO children (name, sex, birth_date) VALUES (?,?,?)",
                          (c.name.strip(), c.sex, c.birth_date.isoformat()))
        return dict(_child(con, cur.lastrowid))


@app.delete("/api/children/{cid}")
def delete_child(cid: int):
    with closing(db()) as con, con:
        _child(con, cid)
        con.execute("DELETE FROM children WHERE id = ?", (cid,))
    return {"ok": True}


@app.get("/api/children/{cid}/records")
def get_records(cid: int):
    with closing(db()) as con:
        return _records(con, _child(con, cid))


@app.post("/api/children/{cid}/records")
def add_record(cid: int, r: RecordIn):
    if r.height_cm is None and r.weight_kg is None:
        raise HTTPException(422, "enter height or weight")
    with closing(db()) as con, con:
        child = _child(con, cid)
        age = _age_months(child["birth_date"], r.date.isoformat())
        if age < 0:
            raise HTTPException(422, "measurement date is before the birth date")
        if age > gr.MAX_AGE_M:
            raise HTTPException(422, "the growth reference only covers ages up to 20 years")
        con.execute("INSERT INTO records (child_id, date, height_cm, weight_kg) VALUES (?,?,?,?)",
                    (cid, r.date.isoformat(), r.height_cm, r.weight_kg))
        return _records(con, child)


@app.delete("/api/records/{rid}")
def delete_record(rid: int):
    with closing(db()) as con, con:
        con.execute("DELETE FROM records WHERE id = ?", (rid,))
    return {"ok": True}


@app.post("/api/children/{cid}/forecast")
def forecast(cid: int, f: ForecastIn):
    with closing(db()) as con:
        child = _child(con, cid)
        recs = _records(con, child)
    if not recs:
        raise HTTPException(422, "add at least one measurement first")
    last_age = recs[-1]["age_months"]
    targets = [round(last_age + 6, 2), round(last_age + 12, 2)]
    if targets[-1] > gr.MAX_AGE_M:
        raise HTTPException(422, "forecast would go beyond 20 years")
    history = [{"age_months": r["age_months"], "height_cm": r["height_cm"], "weight_kg": r["weight_kg"]} for r in recs]
    notice = None
    if f.method == "agent" and has_credentials():
        res = make_agent(tier=f.tier, use_fallbacks=True).forecast(child["sex"], history, targets, language="English")
        if res.valid:
            return {"method": f"agent_tier{f.tier}", "predictions": res.predictions, "explanation": res.explanation,
                    "tool_calls": res.tool_calls, "served_model": res.served_model, "notice": None}
        notice = f"The agent did not return a valid forecast ({res.error}); showing the keep-percentile baseline instead."
    elif f.method == "agent":
        notice = (f"No model available for provider '{provider()}' (set an API key in .env, or start Ollama); "
                  "showing the keep-percentile baseline instead.")
    fc = baseline_forecast("keep_z", child["sex"], history, targets)
    return {"method": "keep_z", "predictions": fc["predictions"], "explanation": None, "tool_calls": [],
            "served_model": None, "notice": notice}


@app.get("/api/reference")
def reference(sex: Literal["male", "female"], measure: Literal["height", "weight"], start: float = 0, end: float = 60):
    start, end = max(0.0, start), min(gr.MAX_AGE_M, end)
    step = max(0.5, (end - start) / 80)
    return gr.get_reference_curve(sex, measure, start, end, step)


@app.get("/api/accuracy")
def accuracy():
    p = ROOT / "results" / "latest_summary.json"
    if not p.exists():
        return {"available": False}
    return {"available": True, **json.loads(p.read_text())}


@app.post("/api/demo")
def load_demo():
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
            cur = con.execute("INSERT INTO children (name, sex, birth_date) VALUES (?,?,?)",
                              (name, k["sex"], birth.isoformat()))
            for r in k["records"]:
                if r["age_months"] > 96:  # first 8 years only, so a forecast is still interesting
                    break
                d = birth + timedelta(days=round(r["age_months"] * DAYS_PER_MONTH))
                con.execute("INSERT INTO records (child_id, date, height_cm, weight_kg) VALUES (?,?,?,?)",
                            (cur.lastrowid, d.isoformat(), r["height_cm"], r["weight_kg"]))
            made.append(cur.lastrowid)
    return {"created": made}


# ------------------------------------------------------------------ frontend
FRONT = ROOT / "frontend"
app.mount("/static", StaticFiles(directory=FRONT), name="static")


@app.get("/")
def index():
    return FileResponse(FRONT / "index.html")


@app.get("/manifest.webmanifest")
def manifest():
    return FileResponse(FRONT / "manifest.webmanifest", media_type="application/manifest+json")
