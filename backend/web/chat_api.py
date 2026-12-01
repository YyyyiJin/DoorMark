"""The chat assistant's tools and the /api/chat endpoint.

The tools call the data API's endpoint functions (api.py), so a chat action goes through exactly the same validation
and per-account checks as the web forms. They register themselves in chat.TOOLS when this module is imported.
"""
from __future__ import annotations

from contextlib import closing
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, ValidationError

from agents import chat as chatmod
from growth import growth_ref as gr
from web.accounts import current_user
from agents.agent import has_credentials
from web.api import (ChildIn, ForecastIn, RecordIn, add_record, create_child, forecast, get_records, list_children,
                 no_model_message, update_child, update_record)
from agents.chat import ToolError, chat_tool
from agents.error_codes import user_message
from web import units
from web.storage import child_records, db, owned_child, owned_record

router = APIRouter()


def _call(fn, *args, **kw):
    """Run an endpoint function for a chat tool; HTTP and validation errors become messages for the model."""
    try:
        return fn(*args, **kw)
    except HTTPException as e:
        raise ToolError(str(e.detail))
    except ValidationError as e:
        raise ToolError("; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))


def _fmt_child(k: dict) -> str:
    return f"{k['name']} · {'boy' if k['sex'] == 'male' else 'girl'} · born {k['birth_date']}"


def _fmt_rec(r: dict) -> str:
    parts = [f"{r['height_cm']} cm" if r.get("height_cm") else None, f"{r['weight_kg']} kg" if r.get("weight_kg") else None]
    return f"{r['date']} · " + ", ".join(p for p in parts if p)


_CID = {"type": "integer", "description": "Child id from list_children"}
_SEX = {"type": "string", "enum": ["male", "female"]}
_DATE = {"type": "string", "description": "YYYY-MM-DD"}
# Values go in with the unit the parent used; code converts (web/units.py), the model never does.
_H = {"type": "object", "description": "Height as the parent gave it. 3 ft 2 in = {value: 2, unit: 'in', feet: 3}",
      "properties": {"value": {"type": "number"}, "unit": {"type": "string", "enum": list(units.HEIGHT_UNITS)},
                     "feet": {"type": "number", "description": "Whole feet, only with unit 'in'"}},
      "required": ["value", "unit"], "additionalProperties": False}
_W = {"type": "object", "description": "Weight as the parent gave it. 26 lb 4 oz = {value: 26, unit: 'lb', ounces: 4}",
      "properties": {"value": {"type": "number"}, "unit": {"type": "string", "enum": list(units.WEIGHT_UNITS)},
                     "ounces": {"type": "number", "description": "Ounces, only with unit 'lb'"}},
      "required": ["value", "unit"], "additionalProperties": False}
_CONFIRM = {"type": "boolean", "description": "true only after the parent confirmed a value the app flagged as a jump"}


def _metric(args: dict) -> dict:
    """height/weight objects -> height_cm/weight_kg, converted in code."""
    out = {k: v for k, v in args.items() if k not in ("height", "weight")}
    try:
        if args.get("height"):
            h = args["height"]
            out["height_cm"] = units.height_cm(float(h["value"]), h.get("unit", "cm"), h.get("feet"))
        if args.get("weight"):
            w = args["weight"]
            out["weight_kg"] = units.weight_kg(float(w["value"]), w.get("unit", "kg"), w.get("ounces"))
    except (KeyError, TypeError, ValueError) as e:
        raise ToolError(f"bad measurement: {e}")
    return out


@chat_tool({"name": "list_children", "description": "List this account's children with id, name, sex, birth date, "
            "number of measurements and the latest measurement.",
            "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}})
def _t_list_children(user, args):
    out = []
    with closing(db()) as con:
        for k in list_children(user=user):
            recs = child_records(con, k)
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
                "name": {"type": "string"}, "sex": _SEX,
                "birth_date": _DATE}, "required": ["name", "sex", "birth_date"], "additionalProperties": False}})
def _t_add_child(user, args):
    k = _call(create_child, _call(ChildIn, **args), user=user)
    return {"child": k, "_action": {"title": "Child added", "child_id": k["id"], "detail": _fmt_child(k)}}


@chat_tool({"name": "update_child", "description": "Change a child's name, sex or birth date (only the given fields).",
            "input_schema": {"type": "object", "properties": {
                "child_id": _CID, "name": {"type": "string"}, "sex": _SEX,
                "birth_date": _DATE}, "required": ["child_id"], "additionalProperties": False}})
def _t_update_child(user, args):
    cid = int(args.pop("child_id"))
    with closing(db()) as con:
        old = dict(_call(owned_child, con, cid, user))
    k = _call(update_child, cid, _call(ChildIn, **{**old, **args}), user=user)
    return {"child": k, "_action": {"title": "Child updated", "child_id": cid, "detail": _fmt_child(k)}}


@chat_tool({"name": "add_measurement", "description": "Save a height and/or weight measurement for a child. "
            "Returns all the child's measurements with percentiles.",
            "input_schema": {"type": "object", "properties": {"child_id": _CID, "date": _DATE, "height": _H,
                                                              "weight": _W, "confirm": _CONFIRM},
                             "required": ["child_id", "date"], "additionalProperties": False}})
def _t_add_measurement(user, args):
    cid = int(args.pop("child_id"))
    recs = _call(add_record, cid, _call(RecordIn, **_metric(args)), user=user)
    with closing(db()) as con:
        name = owned_child(con, cid, user)["name"]
    new = max(recs, key=lambda r: r["id"])
    return {"saved": new, "all_measurements": recs,
            "_action": {"title": "Measurement added", "child_id": cid, "detail": f"{name} · {_fmt_rec(new)}"}}


@chat_tool({"name": "update_measurement", "description": "Correct one saved measurement (only the given fields change).",
            "input_schema": {"type": "object", "properties": {"record_id": {"type": "integer"}, "date": _DATE,
                                                              "height": _H, "weight": _W, "confirm": _CONFIRM},
                             "required": ["record_id"], "additionalProperties": False}})
def _t_update_measurement(user, args):
    rid = int(args.pop("record_id"))
    args = _metric(args)
    with closing(db()) as con:
        row = _call(owned_record, con, rid, user)
        name = owned_child(con, row["child_id"], user)["name"]
    merged = {"date": row["date"], "height_cm": row["height_cm"], "weight_kg": row["weight_kg"], **args}
    recs = _call(update_record, rid, _call(RecordIn, **merged), user=user)
    new = next(r for r in recs if r["id"] == rid)
    return {"saved": new, "_action": {"title": "Measurement updated", "child_id": row["child_id"],
                                      "detail": f"{name} · {_fmt_rec(new)}"}}


@chat_tool({"name": "get_forecast", "description": "The app's recommended forecast of height and weight 6 and 12 "
            "months after the child's last measurement: the same numbers and likely ranges the forecast card shows.",
            "input_schema": {"type": "object", "properties": {"child_id": _CID}, "required": ["child_id"],
                             "additionalProperties": False}})
def _t_get_forecast(user, args):
    r = _call(forecast, int(args["child_id"]), ForecastIn(method="recommended"), user=user)
    if r["method"] not in ("keep_z", "ridge_z"):   # never wait minutes for an AI forecast inside a chat reply
        r = _call(forecast, int(args["child_id"]), ForecastIn(method="keep_z"), user=user)
    return {k: r.get(k) for k in ("method", "predictions", "ranges", "range_note", "summary")}


@chat_tool({"name": "compute_percentile", "description": "Percentile and z-score of a height or weight at an age "
            "(WHO under 24 months, CDC from 24 months), e.g. for a value that is not saved.",
            "input_schema": {"type": "object", "properties": {
                "sex": _SEX,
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


@router.post("/api/chat")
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
