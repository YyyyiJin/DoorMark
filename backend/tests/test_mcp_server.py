"""The MCP server, spoken to over stdio exactly as an MCP client would."""
import json
import subprocess
import sys
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1] / "mcp_server.py"


def talk(*messages):
    p = subprocess.run([sys.executable, str(SERVER)], input="".join(json.dumps(m) + "\n" for m in messages),
                       capture_output=True, text=True, timeout=60)
    return [json.loads(line) for line in p.stdout.splitlines()]


def call(i, name, args):
    return {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": name, "arguments": args}}


def test_handshake_and_tool_list():
    init, listed = talk({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                         "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t"}}},
                        {"jsonrpc": "2.0", "method": "notifications/initialized"},
                        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert init["result"]["protocolVersion"] == "2025-06-18" and "tools" in init["result"]["capabilities"]
    names = {t["name"] for t in listed["result"]["tools"]}
    assert names == {"compute_zscore", "value_from_zscore", "get_reference_curve", "check_growth_flags",
                     "convert_units", "forecast_growth"}
    assert all(t["inputSchema"]["type"] == "object" for t in listed["result"]["tools"])


def test_tools_give_the_tested_numbers():
    z, conv, fc, bad, unknown = talk(
        call(1, "compute_zscore", {"sex": "male", "age_months": 12, "measure": "height", "value": 75.7488}),
        call(2, "convert_units", {"measure": "height", "value": 2, "unit": "in", "feet": 3}),
        call(3, "forecast_growth", {"sex": "female", "name": "Ana", "measurements": [
            {"age_months": 108, "height_cm": 132.0, "weight_kg": 28.0},
            {"age_months": 120, "height_cm": 138.0, "weight_kg": 32.0}]}),
        call(4, "compute_zscore", {"sex": "male", "age_months": 300, "measure": "height", "value": 170}),
        {"jsonrpc": "2.0", "id": 5, "method": "resources/list"})
    assert abs(z["result"]["structuredContent"]["z"]) < 1e-3 and not z["result"]["isError"]
    assert conv["result"]["structuredContent"] == {"height_cm": 96.5}
    f = fc["result"]["structuredContent"]
    assert [p["target_age_months"] for p in f["predictions"]] == [126.0, 132.0] and f["summary"].startswith("Ana")
    assert all(p["height_cm"] == round(p["height_cm"], 1) and p["weight_kg"] == round(p["weight_kg"], 2) for p in f["predictions"])
    assert bad["result"]["isError"] and "240" in bad["result"]["structuredContent"]["error"]
    assert unknown["error"]["code"] == -32601


def test_invalid_tool_inputs_leave_mcp_ready_for_the_next_request():
    empty, too_late, wrong_unit, unknown, ping = talk(
        call(1, "forecast_growth", {"sex": "female", "measurements": [{"age_months": 120}]}),
        call(2, "forecast_growth", {"sex": "female", "measurements": [{"age_months": 231, "height_cm": 160}]}),
        call(3, "convert_units", {"measure": "weight", "value": 30, "unit": "in"}),
        call(4, "unknown", {}),
        {"jsonrpc": "2.0", "id": 5, "method": "ping"},
    )
    for response, reason in (
        (empty, "every measurement is empty"),
        (too_late, "past 20 years"),
        (wrong_unit, "weight unit"),
        (unknown, "unknown tool"),
    ):
        assert response["result"]["isError"]
        assert reason in response["result"]["structuredContent"]["error"]
    assert ping == {"jsonrpc": "2.0", "id": 5, "result": {}}
