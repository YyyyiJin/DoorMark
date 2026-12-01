"""tinyTrend's growth tools as an MCP server, so any MCP client (Claude Desktop, Claude Code, ...) can use them.

    python backend/mcp_server.py          # speaks MCP over stdio; a client starts it, people don't

The tools are the same tested code the app and the evaluation use, so a model calling them never does LMS arithmetic
or unit conversion itself (Study B's lesson):

  compute_zscore, value_from_zscore, get_reference_curve, check_growth_flags   the agent's tools (agents/tools.py)
  convert_units      a value in in / ft+in / m / lb / lb+oz / g / jin to cm or kg (web/units.py)
  forecast_growth    the app's recommended forecast at +6 and +12 months with its measured "likely" range and a
                     plain-language summary (results/recommendation.json, as on the forecast card)

No SDK: newline-delimited JSON-RPC 2.0 on stdin/stdout (MCP's stdio transport) with initialize, ping, tools/list and
tools/call. Logs go to stderr, never stdout.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agents.tools import TOOL_SPECS, run_tool  # noqa: E402
from evaluation import stat_baseline as SB  # noqa: E402
from growth import growth_ref as gr  # noqa: E402
from growth.baselines import baseline_forecast  # noqa: E402
from web import recommendation as rec  # noqa: E402
from web import units  # noqa: E402

SERVER = {"name": "tinytrend-growth", "version": "1.0.0"}
PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
INSTRUCTIONS = ("Growth-chart tools for children 0-20 years (WHO under 24 months, CDC from 24 months). Use them for "
                "every z-score, percentile, unit conversion and forecast instead of computing these yourself. "
                "forecast_growth gives the evidence-backed forecast and its likely range; it is information, not a "
                "diagnosis.")
_REC = {"type": "object", "properties": {"age_months": {"type": "number"}, "height_cm": {"type": "number"},
                                         "weight_kg": {"type": "number"}},
        "required": ["age_months"], "additionalProperties": False}
EXTRA = {
    "convert_units": {
        "name": "convert_units",
        "description": "Convert a height to cm or a weight to kg. Height units: cm, m, in (with optional feet for "
                       "'3 ft 2 in'); weight units: kg, g, lb (with optional ounces), jin.",
        "input_schema": {"type": "object", "properties": {
            "measure": {"type": "string", "enum": ["height", "weight"]}, "value": {"type": "number"},
            "unit": {"type": "string", "enum": [*units.HEIGHT_UNITS, *units.WEIGHT_UNITS]},
            "feet": {"type": "number"}, "ounces": {"type": "number"}},
            "required": ["measure", "value", "unit"], "additionalProperties": False}},
    "forecast_growth": {
        "name": "forecast_growth",
        "description": "Forecast a child's height and weight 6 and 12 months after the last measurement, with the "
                       "method the tinyTrend evaluation recommends and its measured 'likely' range (the middle 80% of "
                       "that method's real errors on held-out children), plus a one-paragraph summary.",
        "input_schema": {"type": "object", "properties": {
            "sex": {"type": "string", "enum": ["male", "female"]},
            "measurements": {"type": "array", "items": _REC, "minItems": 1,
                             "description": "Past measurements, any order; height in cm, weight in kg"},
            "name": {"type": "string", "description": "Used in the summary; default 'The child'"}},
            "required": ["sex", "measurements"], "additionalProperties": False}},
}
ALL_TOOLS = {**{n: TOOL_SPECS[n] for n in ("compute_zscore", "value_from_zscore", "get_reference_curve",
                                            "check_growth_flags")}, **EXTRA}


class ToolFailure(Exception):
    pass


def _convert(args: dict) -> dict:
    try:
        if args["measure"] == "height":
            return {"height_cm": units.height_cm(float(args["value"]), args["unit"], args.get("feet"))}
        return {"weight_kg": units.weight_kg(float(args["value"]), args["unit"], args.get("ounces"))}
    except (KeyError, TypeError, ValueError) as e:
        raise ToolFailure(str(e))


def _forecast(args: dict) -> dict:
    sex = args.get("sex")
    recs = sorted(args.get("measurements") or [], key=lambda r: r["age_months"])
    if sex not in gr.SEXES or not recs:
        raise ToolFailure("give sex (male or female) and at least one measurement")
    if not any(r.get("height_cm") or r.get("weight_kg") for r in recs):
        raise ToolFailure("every measurement is empty: give height_cm or weight_kg")
    last = recs[-1]["age_months"]
    targets = [round(last + 6, 2), round(last + 12, 2)]
    if targets[-1] > gr.MAX_AGE_M:
        raise ToolFailure("the forecast would go past 20 years, where the growth charts end")
    cfg = rec.load_config()
    method = rec.recommended_method(cfg)
    if method == SB.METHOD and rec.ridge_weights(cfg):
        fc = SB.predict(rec.ridge_weights(cfg), sex, recs, targets)
    else:   # keep_z, or an AI method the server does not run: the evaluated keep-percentile forecast
        method = "keep_z"
        fc = baseline_forecast("keep_z", sex, recs, targets)
    rng, note, evid = rec.ranges(cfg, method, last, fc["predictions"], extreme=rec.extreme_measures(sex, recs))
    shown = [{**p, **{k: round(p[k], nd) for k, nd in (("height_cm", 1), ("weight_kg", 2)) if p.get(k) is not None}}
             for p in fc["predictions"]]   # a client shows these as they are: no 13-digit centimetres
    return {"method": method, "predictions": shown, "ranges": rng, "range_note": note,
            "range_evidence": evid, "summary": rec.explain(args.get("name") or "The child", sex, recs,
                                                           fc["predictions"], method),
            "note": "Information, not a diagnosis; ranges describe past errors in the Berkeley Growth Study."}


def call_tool(name: str, args: dict) -> tuple[dict, bool]:
    """(result, is_error)."""
    if name not in ALL_TOOLS:
        return {"error": f"unknown tool {name}"}, True
    try:
        if name == "convert_units":
            return _convert(args), False
        if name == "forecast_growth":
            return _forecast(args), False
    except ToolFailure as e:
        return {"error": str(e)}, True
    text, is_err = run_tool(name, args, 3)   # tier 3 holds every growth tool
    return json.loads(text), is_err


def handle(msg: dict) -> dict | None:
    """One JSON-RPC message in, its response out (None for a notification)."""
    mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
    if mid is None:   # a notification (e.g. notifications/initialized): no reply
        return None

    def ok(result):
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    if method == "initialize":
        want = params.get("protocolVersion")
        return ok({"protocolVersion": want if want in PROTOCOLS else PROTOCOLS[0],
                   "capabilities": {"tools": {"listChanged": False}}, "serverInfo": SERVER,
                   "instructions": INSTRUCTIONS})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": [{"name": t["name"], "description": t["description"], "inputSchema": t["input_schema"],
                              "annotations": {"readOnlyHint": True, "openWorldHint": False}}
                             for t in ALL_TOOLS.values()]})
    if method == "tools/call":
        result, is_err = call_tool(params.get("name", ""), params.get("arguments") or {})
        return ok({"content": [{"type": "text", "text": json.dumps(result)}], "structuredContent": result,
                   "isError": is_err})
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}


def main() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            out = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            try:
                out = handle(msg)
            except Exception as e:   # a bug in a tool must not kill the server; the client sees the error
                print(f"tinytrend-growth: {type(e).__name__}: {e}", file=sys.stderr)
                out = {"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32603, "message": str(e)}}
        if out is not None:
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
