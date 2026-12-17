"""evaluation/scripts/fill_numbers.py: every slot in the report resolves from the result files, or stays a visible TBD."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation" / "scripts"))
from fill_numbers import SLOT, fill, load, resolve  # noqa: E402

AGENTS = ("agent_tier0", "agent_tier1", "agent_tier2")


def _fake_results():
    """numbers.json and calc_numbers.json as the scripts write them, with an agent row for every slot kind."""
    row = lambda m, meas, h, mae, bias=-0.1: {"method": m, "measure": meas, "horizon_m": h, "MAE": mae, "bias": bias}
    summary = [row(m, meas, h, 1.0 + i / 10 + (meas == "weight")) for i, m in enumerate(("keep_z",) + AGENTS + ("z_trend",))
               for meas in ("height", "weight") for h in (6, 12)]
    pair = lambda a, b: {"a": a, "b": b, "measure": "height", "horizon_m": 12, "mean_diff": -0.123, "CI_low": -0.2,
                         "CI_high": 0.05}
    endpoint = {"height": {"mean_diff": 0.31, "CI_low": 0.11, "CI_high": 0.52}, "weight": {"mean_diff": -0.05,
                                                                                      "CI_low": -0.2, "CI_high": 0.1}}
    nums = {"summary": summary, "paired": [pair("agent_tier1", "agent_tier0"), pair("agent_tier2", "agent_tier1"),
                                                 pair("strat_pct_retry", "keep_z"), pair("strat_pct_retry", "agent_tier2")],
            "crossing": [row(m, "height", 6, 1.7, -1.4) for m in ("keep_z",) + AGENTS],
            "noise": [row(m, "height", 12, 1.5) for m in ("keep_z", "z_trend", "agent_tier2")],
            "shuffled": [row(m, "height", 12, 6.2) for m in ("keep_z", "agent_tier2")],
            "own": [row(m, "height", 12, 1.2) for m in ("keep_z", "z_trend", "agent_tier2")],
            "primary": {"H1 agent_tier2 - agent_tier0": endpoint, "H2 agent_tier2 - keep_z": endpoint, "note": "x"},
            "validity": {m: {"valid_forecasts": 0.97} for m in AGENTS},
            "tool_usage": [{"method": m, "mean_tool_calls": 3.25} for m in AGENTS]}
    rate = lambda r: {"rate": r, "n": 1, "of": 10}
    calc = {"split": "test", "methods": {"calc_tier0": {"silent_failure": rate(0.42), "exact": rate(0.06),
                                                        "by_trap": {t: rate(0.5) for t in ("imperial", "boundary", "extreme")}},
                                         "calc_tier1": {"silent_failure": rate(0.08), "by_trap": {"imperial": rate(0.08)}}},
            "h3": {"diff": -0.34, "ci": [-0.41, -0.27], "items": 301, "children": 90, "supported": True}}
    return nums, calc


def test_every_slot_in_the_report_resolves_when_the_results_are_in():
    md = (ROOT / "paper" / "report.md").read_text(encoding="utf-8")
    slots = set(SLOT.findall(md))
    assert len(slots) >= 20
    out, missing = fill(md, *_fake_results())
    assert missing == [] and "{{" not in out   # a slot the pattern misses would stay raw in the PDF


def test_values_are_formatted_as_the_report_writes_them():
    nums, calc = _fake_results()
    assert resolve("mae:agent_tier2:height:12", nums, calc) == "1.30"
    assert resolve("pair:agent_tier1:agent_tier0:height:12:d", nums, calc) == "−0.12"   # typographic minus
    assert resolve("primary:H2:height:hi", nums, calc) == "+0.52"
    assert resolve("primary:H2:height:half", nums, calc) == "0.21"   # (0.52 - 0.11) / 2
    assert resolve("calc:calc_tier0:by_trap:boundary", nums, calc) == "50.0"
    assert resolve("invalid:agent_tier0", nums, calc) == "3.0"
    assert resolve("calc:calc_tier0:silent_failure", nums, calc) == "42.0"
    assert resolve("h3:d", nums, calc) == "−34.0"
    assert resolve("ctlbias:crossing:agent_tier0:height:6", nums, calc) == "−1.40"


def test_real_baseline_numbers_match_the_text_and_missing_ones_stay_visible(tmp_path):
    nums, calc = load()
    assert resolve("mae:keep_z:height:12", nums, calc) == "1.09"   # the report's sentence on the baselines
    out, missing = fill("Tier 2: {{mae:agent_tier2:height:12}} cm", {}, {})
    assert out == "Tier 2: [[TBD: mae:agent_tier2:height:12]] cm" and missing == ["mae:agent_tier2:height:12"]
    with pytest.raises(ValueError):
        resolve("nonsense:1", nums, calc)
    (tmp_path / "calc_numbers.json").write_text(json.dumps({**_fake_results()[1], "split": "dev"}), encoding="utf-8")
    assert load(tmp_path)[1] == {}   # a dev audit never fills the report


def test_build_strips_comments_before_filling():
    md = (ROOT / "paper" / "report.md").read_text(encoding="utf-8")
    body = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    assert "[[TBD]]" not in body   # every bare number gap became a slot


def test_dev_check_rule(monkeypatch, tmp_path):
    """The second dev check passes at or under +0.1 cm (height, keep_z filled in) and needs every task answered."""
    sys.path.insert(0, str(ROOT / "evaluation" / "scripts"))
    import dev_check
    import pandas as pd
    tasks = [type("T", (), {"child_id": c, "task_id": c})() for c in ("c1", "c2")]
    monkeypatch.setattr(dev_check, "pilot_children", lambda: [])
    monkeypatch.setattr(dev_check, "main_tasks", lambda split: tasks)
    monkeypatch.setattr(dev_check.P, "baseline_frame", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(dev_check.P.M, "load_predictions", lambda f: pd.DataFrame(
        {"method": ["strat_x"] * 2, "child_id": ["c1", "c2"], "task_id": ["c1", "c2"]}))

    def rows(err):
        keys = [("h1", "height", "c1"), ("h2", "height", "c2"), ("w1", "weight", "c1"), ("w2", "weight", "c2")]
        return pd.DataFrame([{"key": k, "measure": m, "child_id": c, "method": meth, "abs_err": 1.0 if meth == "keep_z" else err}
                             for meth in ("keep_z", "strat_x") for k, m, c in keys])
    for err, passed in ((1.1, True), (1.2, False)):
        monkeypatch.setattr(dev_check.P.M, "per_target", lambda df, e=err: rows(e))
        res = dev_check.check(tmp_path / "x.jsonl", "strat_x")
        assert res["passed"] is passed and abs(res["height"]["diff"] - (err - 1.0)) < 1e-6


def test_every_slot_in_the_project_report_resolves_from_the_real_results():
    md = (ROOT / "paper" / "project_report.md").read_text(encoding="utf-8")
    assert len(SLOT.findall(md)) >= 15
    out, missing = fill(md, *load())
    assert missing == [] and "{{" not in out
