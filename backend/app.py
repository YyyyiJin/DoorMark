"""tinyTrend app server (FastAPI + SQLite). Serves the web app in ../frontend.

Run:  cd backend && uvicorn app:app --reload
Then open http://localhost:8000
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

import chat as chatmod
import growth_ref as gr
import agent as agentmod
from agent import current_model, env_flag, has_credentials, make_agent, provider
from baselines import baseline_forecast
from chat import ToolError, chat_tool
from error_codes import user_message

ROOT = Path(__file__).resolve().parents[1]
DB = Path(os.environ.get("TINYTREND_DB") or Path(__file__).parent / "data" / "app.db")
DAYS_PER_MONTH = 30.4375
SESSION_COOKIE = "tt_session"
SESSION_DAYS = 30
# The app's AI forecasts run without extended thinking (much faster). The evaluation notebook is not affected.
APP_THINKING = env_flag("TINYTREND_APP_THINKING", False)
agentmod._GEMINI_LIMITER.set_reserve(2)   # keep 2 Gemini calls per minute free for chat replies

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
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE, pw_salt TEXT NOT NULL, pw_hash TEXT NOT NULL,
            created TEXT NOT NULL DEFAULT (datetime('now')));
        CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            expires TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS children (
            id INTEGER PRIMARY KEY, name TEXT NOT NULL, sex TEXT NOT NULL CHECK (sex IN ('male','female')),
            birth_date TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY, child_id INTEGER NOT NULL REFERENCES children(id) ON DELETE CASCADE,
            date TEXT NOT NULL, height_cm REAL, weight_kg REAL);
        """)
        cols = {r["name"] for r in con.execute("PRAGMA table_info(children)")}
        if "user_id" not in cols:  # databases from before accounts existed
            con.execute("ALTER TABLE children ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE CASCADE")
        con.execute("DELETE FROM sessions WHERE expires < datetime('now')")


init_db()


# ------------------------------------------------------------------ accounts
class AuthIn(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=8, max_length=200)


def _hash_pw(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32).hex()


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _start_session(con, user_id: int, response: Response) -> None:
    token = secrets.token_urlsafe(32)
    con.execute("INSERT INTO sessions (token_hash, user_id, expires) VALUES (?, ?, datetime('now', ?))",
                (_token_hash(token), user_id, f"+{SESSION_DAYS} days"))
    response.set_cookie(SESSION_COOKIE, token, max_age=SESSION_DAYS * 86400, httponly=True, samesite="lax")


def current_user(request: Request) -> sqlite3.Row:
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        with closing(db()) as con:
            row = con.execute("SELECT u.id, u.username FROM sessions s JOIN users u ON u.id = s.user_id "
                              "WHERE s.token_hash = ? AND s.expires > datetime('now')", (_token_hash(token),)).fetchone()
            if row:
                return row
    raise HTTPException(401, "please log in")


def _clean_username(name: str) -> str:
    name = name.strip().lower()
    if not re.fullmatch(r"[a-z0-9_.@-]{3,32}", name):
        raise HTTPException(422, "username: 3-32 characters, letters, digits and _ . @ - only")
    return name


@app.post("/api/auth/signup")
def signup(a: AuthIn, response: Response):
    name = _clean_username(a.username)
    salt = secrets.token_bytes(16)
    with closing(db()) as con, con:
        if con.execute("SELECT 1 FROM users WHERE username = ?", (name,)).fetchone():
            raise HTTPException(409, "this username is taken")
        uid = con.execute("INSERT INTO users (username, pw_salt, pw_hash) VALUES (?,?,?)",
                          (name, salt.hex(), _hash_pw(a.password, salt))).lastrowid
        if con.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1:
            # the first account keeps the children entered before accounts existed
            con.execute("UPDATE children SET user_id = ? WHERE user_id IS NULL", (uid,))
        _start_session(con, uid, response)
    return {"username": name}


@app.post("/api/auth/login")
def login(a: AuthIn, response: Response):
    name = a.username.strip().lower()
    with closing(db()) as con, con:
        u = con.execute("SELECT * FROM users WHERE username = ?", (name,)).fetchone()
        if not u or not hmac.compare_digest(u["pw_hash"], _hash_pw(a.password, bytes.fromhex(u["pw_salt"]))):
            raise HTTPException(401, "wrong username or password")
        _start_session(con, u["id"], response)
    return {"username": u["username"]}


@app.post("/api/auth/logout")
def logout(request: Request, response: Response):
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        with closing(db()) as con, con:
            con.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))
    response.delete_cookie(SESSION_COOKIE)
    return {"ok": True}


@app.get("/api/auth/me")
def me(user=Depends(current_user)):
    return {"username": user["username"]}


class AccountIn(BaseModel):
    current_password: str = Field(min_length=1, max_length=200)
    username: str | None = Field(default=None, min_length=3, max_length=32)
    new_password: str | None = Field(default=None, min_length=8, max_length=200)


@app.patch("/api/auth/me")
def update_account(a: AccountIn, request: Request, user=Depends(current_user)):
    """Change username and/or password. Needs the current password; a new password logs out other devices."""
    with closing(db()) as con, con:
        u = con.execute("SELECT * FROM users WHERE id = ?", (user["id"],)).fetchone()
        if not hmac.compare_digest(u["pw_hash"], _hash_pw(a.current_password, bytes.fromhex(u["pw_salt"]))):
            raise HTTPException(403, "current password is wrong")
        name = u["username"]
        if a.username is not None and a.username.strip().lower() != name:
            name = _clean_username(a.username)
            if con.execute("SELECT 1 FROM users WHERE username = ?", (name,)).fetchone():
                raise HTTPException(409, "this username is taken")
            con.execute("UPDATE users SET username = ? WHERE id = ?", (name, u["id"]))
        if a.new_password:
            salt = secrets.token_bytes(16)
            con.execute("UPDATE users SET pw_salt = ?, pw_hash = ? WHERE id = ?",
                        (salt.hex(), _hash_pw(a.new_password, salt), u["id"]))
            con.execute("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?",
                        (u["id"], _token_hash(request.cookies.get(SESSION_COOKIE, ""))))
    return {"username": name}


class ChildIn(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    sex: Literal["male", "female"]
    birth_date: date


class RecordIn(BaseModel):
    date: date
    height_cm: float | None = Field(default=None, gt=30, lt=230)
    weight_kg: float | None = Field(default=None, gt=0.5, lt=250)


class ForecastIn(BaseModel):
    method: Literal["agent", "keep_z", "knn_z"] = "agent"
    tier: int = Field(default=2, ge=0, le=4)


def _child(con, cid: int, user) -> sqlite3.Row:
    row = con.execute("SELECT * FROM children WHERE id = ? AND user_id = ?", (cid, user["id"])).fetchone()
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
def list_children(user=Depends(current_user)):
    with closing(db()) as con:
        return [dict(r) for r in con.execute("SELECT * FROM children WHERE user_id = ? ORDER BY id", (user["id"],))]


@app.post("/api/children")
def create_child(c: ChildIn, user=Depends(current_user)):
    with closing(db()) as con, con:
        cur = con.execute("INSERT INTO children (name, sex, birth_date, user_id) VALUES (?,?,?,?)",
                          (c.name.strip(), c.sex, c.birth_date.isoformat(), user["id"]))
        return dict(_child(con, cur.lastrowid, user))


def _check_age(birth: str, d: str) -> None:
    age = _age_months(birth, d)
    if age < 0:
        raise HTTPException(422, f"measurement on {d} is before the birth date")
    if age > gr.MAX_AGE_M:
        raise HTTPException(422, "the growth reference only covers ages up to 20 years")


@app.put("/api/children/{cid}")
def update_child(cid: int, c: ChildIn, user=Depends(current_user)):
    with closing(db()) as con, con:
        _child(con, cid, user)
        for (d,) in con.execute("SELECT date FROM records WHERE child_id = ?", (cid,)):
            _check_age(c.birth_date.isoformat(), d)
        con.execute("UPDATE children SET name = ?, sex = ?, birth_date = ? WHERE id = ?",
                    (c.name.strip(), c.sex, c.birth_date.isoformat(), cid))
        return dict(_child(con, cid, user))


@app.delete("/api/children/{cid}")
def delete_child(cid: int, user=Depends(current_user)):
    with closing(db()) as con, con:
        _child(con, cid, user)
        con.execute("DELETE FROM children WHERE id = ?", (cid,))
    return {"ok": True}


@app.get("/api/children/{cid}/records")
def get_records(cid: int, user=Depends(current_user)):
    with closing(db()) as con:
        return _records(con, _child(con, cid, user))


@app.post("/api/children/{cid}/records")
def add_record(cid: int, r: RecordIn, user=Depends(current_user)):
    if r.height_cm is None and r.weight_kg is None:
        raise HTTPException(422, "enter height or weight")
    with closing(db()) as con, con:
        child = _child(con, cid, user)
        _check_age(child["birth_date"], r.date.isoformat())
        con.execute("INSERT INTO records (child_id, date, height_cm, weight_kg) VALUES (?,?,?,?)",
                    (cid, r.date.isoformat(), r.height_cm, r.weight_kg))
        return _records(con, child)


@app.put("/api/records/{rid}")
def update_record(rid: int, r: RecordIn, user=Depends(current_user)):
    if r.height_cm is None and r.weight_kg is None:
        raise HTTPException(422, "enter height or weight")
    with closing(db()) as con, con:
        row = con.execute("SELECT r.child_id FROM records r JOIN children c ON c.id = r.child_id "
                          "WHERE r.id = ? AND c.user_id = ?", (rid, user["id"])).fetchone()
        if not row:
            raise HTTPException(404, "measurement not found")
        child = _child(con, row["child_id"], user)
        _check_age(child["birth_date"], r.date.isoformat())
        con.execute("UPDATE records SET date = ?, height_cm = ?, weight_kg = ? WHERE id = ?",
                    (r.date.isoformat(), r.height_cm, r.weight_kg, rid))
        return _records(con, child)


@app.delete("/api/records/{rid}")
def delete_record(rid: int, user=Depends(current_user)):
    with closing(db()) as con, con:
        con.execute("DELETE FROM records WHERE id = ? AND child_id IN (SELECT id FROM children WHERE user_id = ?)",
                    (rid, user["id"]))
    return {"ok": True}


def no_model_message() -> str:
    return f"no model available for provider '{provider()}' (set an API key in .env, or start Ollama)"


FALLBACK_NOTICE = "Showing the keep-percentile baseline instead: {reason}."


@app.post("/api/children/{cid}/forecast")
def forecast(cid: int, f: ForecastIn, user=Depends(current_user)):
    with closing(db()) as con:
        child = _child(con, cid, user)
        recs = _records(con, child)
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


# ------------------------------------------------------------------ chat assistant
# The chat's tools call the endpoint functions above, so they share their validation and per-account checks.
def _call(fn, *args, **kw):
    """Run an endpoint function for a chat tool; HTTP and validation errors become messages for the model."""
    try:
        return fn(*args, **kw)
    except HTTPException as e:
        raise ToolError(str(e.detail))
    except ValidationError as e:
        raise ToolError("; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))


def _fmt_rec(r: dict) -> str:
    parts = [f"{r['height_cm']} cm" if r.get("height_cm") else None, f"{r['weight_kg']} kg" if r.get("weight_kg") else None]
    return f"{r['date']} · " + ", ".join(p for p in parts if p)


_CID = {"type": "integer", "description": "Child id from list_children"}
_DATE = {"type": "string", "description": "YYYY-MM-DD"}
_H = {"type": "number", "description": "Height in cm (30-230)"}
_W = {"type": "number", "description": "Weight in kg (0.5-250)"}


@chat_tool({"name": "list_children", "description": "List this account's children with id, name, sex, birth date, "
            "number of measurements and the latest measurement.",
            "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}})
def _t_list_children(user, args):
    out = []
    with closing(db()) as con:
        for k in list_children(user=user):
            recs = _records(con, k)
            out.append({**{x: k[x] for x in ("id", "name", "sex", "birth_date")}, "n_measurements": len(recs),
                        "latest": recs[-1] if recs else None})
    return {"children": out}


@chat_tool({"name": "get_measurements", "description": "All measurements of one child, oldest first, with record id, "
            "age in months and WHO/CDC percentiles.",
            "input_schema": {"type": "object", "properties": {"child_id": _CID}, "required": ["child_id"],
                             "additionalProperties": False}})
def _t_get_measurements(user, args):
    return {"measurements": _call(get_records, int(args["child_id"]), user=user)}


@chat_tool({"name": "add_child", "description": "Add a child to this account.",
            "input_schema": {"type": "object", "properties": {
                "name": {"type": "string"}, "sex": {"type": "string", "enum": ["male", "female"]},
                "birth_date": _DATE}, "required": ["name", "sex", "birth_date"], "additionalProperties": False}})
def _t_add_child(user, args):
    k = _call(create_child, _call(ChildIn, **args), user=user)
    return {"child": k, "_action": {"title": "Child added", "child_id": k["id"],
                                    "detail": f"{k['name']} · {'boy' if k['sex'] == 'male' else 'girl'} · born {k['birth_date']}"}}


@chat_tool({"name": "update_child", "description": "Change a child's name, sex or birth date (only the given fields).",
            "input_schema": {"type": "object", "properties": {
                "child_id": _CID, "name": {"type": "string"}, "sex": {"type": "string", "enum": ["male", "female"]},
                "birth_date": _DATE}, "required": ["child_id"], "additionalProperties": False}})
def _t_update_child(user, args):
    cid = int(args.pop("child_id"))
    with closing(db()) as con:
        old = dict(_call(_child, con, cid, user))
    k = _call(update_child, cid, _call(ChildIn, **{**old, **args}), user=user)
    return {"child": k, "_action": {"title": "Child updated", "child_id": cid,
                                    "detail": f"{k['name']} · {'boy' if k['sex'] == 'male' else 'girl'} · born {k['birth_date']}"}}


@chat_tool({"name": "add_measurement", "description": "Save a height and/or weight measurement for a child. "
            "Returns all the child's measurements with percentiles.",
            "input_schema": {"type": "object", "properties": {"child_id": _CID, "date": _DATE, "height_cm": _H,
                                                              "weight_kg": _W},
                             "required": ["child_id", "date"], "additionalProperties": False}})
def _t_add_measurement(user, args):
    cid = int(args.pop("child_id"))
    recs = _call(add_record, cid, _call(RecordIn, **args), user=user)
    with closing(db()) as con:
        name = _child(con, cid, user)["name"]
    new = max(recs, key=lambda r: r["id"])
    return {"saved": new, "all_measurements": recs,
            "_action": {"title": "Measurement added", "child_id": cid, "detail": f"{name} · {_fmt_rec(new)}"}}


@chat_tool({"name": "update_measurement", "description": "Correct one saved measurement (only the given fields change).",
            "input_schema": {"type": "object", "properties": {"record_id": {"type": "integer"}, "date": _DATE,
                                                              "height_cm": _H, "weight_kg": _W},
                             "required": ["record_id"], "additionalProperties": False}})
def _t_update_measurement(user, args):
    rid = int(args.pop("record_id"))
    with closing(db()) as con:
        row = con.execute("SELECT r.* FROM records r JOIN children c ON c.id = r.child_id "
                          "WHERE r.id = ? AND c.user_id = ?", (rid, user["id"])).fetchone()
        if not row:
            raise ToolError("measurement not found")
        name = _child(con, row["child_id"], user)["name"]
    merged = {"date": row["date"], "height_cm": row["height_cm"], "weight_kg": row["weight_kg"], **args}
    recs = _call(update_record, rid, _call(RecordIn, **merged), user=user)
    new = next(r for r in recs if r["id"] == rid)
    return {"saved": new, "_action": {"title": "Measurement updated", "child_id": row["child_id"],
                                      "detail": f"{name} · {_fmt_rec(new)}"}}


@chat_tool({"name": "get_forecast", "description": "Keep-percentile baseline forecast of height and weight 6 and 12 "
            "months after the child's last measurement.",
            "input_schema": {"type": "object", "properties": {"child_id": _CID}, "required": ["child_id"],
                             "additionalProperties": False}})
def _t_get_forecast(user, args):
    r = _call(forecast, int(args["child_id"]), ForecastIn(method="keep_z", tier=0), user=user)
    return {"method": "keep_percentile_baseline", "predictions": r["predictions"]}


@chat_tool({"name": "compute_percentile", "description": "Percentile and z-score of a height or weight at an age "
            "(WHO under 24 months, CDC from 24 months), e.g. for a value that is not saved.",
            "input_schema": {"type": "object", "properties": {
                "sex": {"type": "string", "enum": ["male", "female"]},
                "age_months": {"type": "number", "description": "0-240"},
                "measure": {"type": "string", "enum": ["height", "weight", "bmi"]}, "value": {"type": "number"}},
                "required": ["sex", "age_months", "measure", "value"], "additionalProperties": False}})
def _t_compute_percentile(user, args):
    try:
        r = gr.compute_zscore(args["sex"], float(args["age_months"]), args["measure"], float(args["value"]))
    except gr.GrowthRefError as e:
        raise ToolError(str(e))
    return {"z": round(r["z"], 3), "percentile": round(r["percentile"], 1), "reference": r["reference"]}


class ChatMsg(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatIn(BaseModel):
    messages: list[ChatMsg] = Field(min_length=1, max_length=40)
    child_id: int | None = None   # the child open in the UI, as context


@app.post("/api/chat")
def chat_endpoint(c: ChatIn, user=Depends(current_user)):
    if c.messages[-1].role != "user":
        raise HTTPException(422, "the last message must be from the user")
    if not has_credentials():
        raise HTTPException(503, no_model_message())
    open_child = None
    if c.child_id is not None:
        with closing(db()) as con:
            row = con.execute("SELECT id, name FROM children WHERE id = ? AND user_id = ?",
                              (c.child_id, user["id"])).fetchone()
            open_child = dict(row) if row else None
    kids = _t_list_children(user, {})["children"]   # in the prompt, so the model rarely needs to look them up
    res = chatmod.chat([m.model_dump() for m in c.messages[-20:]], user, open_child, children=kids)
    return {"reply": res.reply, "memo": res.memo(), "actions": res.actions, "error": user_message(res.error),
            "changed_children": sorted({a["child_id"] for a in res.actions if a.get("child_id")}),
            "served_model": res.served_model}


# ------------------------------------------------------------------ frontend
FRONT = ROOT / "frontend"
app.mount("/static", StaticFiles(directory=FRONT), name="static")


@app.middleware("http")
async def no_stale_assets(request: Request, call_next):
    """Browsers must re-check the app's files on each load, so an update is never mixed with a cached old script."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
def index():
    html = (FRONT / "index.html").read_text(encoding="utf-8")
    for name in ("app.js", "style.css"):   # version each file by its modification time
        html = html.replace(f"/static/{name}\"", f"/static/{name}?v={int((FRONT / name).stat().st_mtime)}\"")
    return HTMLResponse(html)


@app.get("/manifest.webmanifest")
def manifest():
    return FileResponse(FRONT / "manifest.webmanifest", media_type="application/manifest+json")
