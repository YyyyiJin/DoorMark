"""Offline tests for the forecast strategies, the ridge baseline, the task sets and the run script."""
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_client import FakeClient  # noqa: E402

from agents.agent import AgentResult, GrowthAgent  # noqa: E402
from agents.providers.loop import Backend, Conversation, ToolCall, Turn  # noqa: E402
from agents.strategies import (PCT_CAP, STRATEGIES, SelfConsistentAgent, StrategyAgent,  # noqa: E402
                               anchor_lines, current_z)
from growth.baselines import baseline_forecast  # noqa: E402

HIST = [{"age_months": 36, "height_cm": 96.0, "weight_kg": 14.5}, {"age_months": 48, "height_cm": 103.5, "weight_kg": 16.4}]


class ScriptedBackend(Backend):
    """Replies with the given turns in order; records what the agent sent back."""
    model = "scripted"

    def __init__(self, turns):
        self.turns, self.sent = list(turns), []

    def start(self, system, tools, history):
        self.system, self.tool_names = system, [t["name"] for t in tools]
        return Conversation(system, tools, list(history))

    def send(self, conv):
        return self.turns.pop(0)

    def add_tool_results(self, conv, calls, results):
        self.sent.append(results)

    def add_user_text(self, conv, text):
        self.sent.append(text)


def _pct_turn(changes, targets=(54, 60)):
    preds = [{"target_age_months": t, "height_z_change": changes[0], "weight_z_change": changes[1]} for t in targets]
    return Turn(calls=[ToolCall("submit_percentile_forecast", {"predictions": preds, "explanation": "x"})])


@pytest.mark.parametrize("name", ["recipe", "anchor"])
def test_value_strategies_run_on_the_tier_loop(name):
    agent = StrategyAgent(GrowthAgent(tier=2, client=FakeClient()).backend, STRATEGIES[name])
    r = agent.forecast("female", HIST, [54, 60])
    assert r.valid, r.error
    keep = baseline_forecast("keep_z", "female", HIST, [54, 60])["predictions"]
    for p, q in zip(r.predictions, keep):
        assert abs(p["height_cm"] - q["height_cm"]) < 0.01


def test_anchor_prompt_shows_keep_z_values():
    agent = StrategyAgent(None, STRATEGIES["anchor"])
    prompt = agent.user_prompt("female", HIST, [60], "English")
    h = baseline_forecast("keep_z", "female", HIST, [60])["predictions"][0]["height_cm"]
    assert f"height {h:.1f} cm" in prompt and prompt.startswith("Sex: female")
    assert "keep-percentile" in anchor_lines("female", HIST, [60])


def test_pct_zero_change_equals_keep_z_and_offers_no_converter():
    be = ScriptedBackend([_pct_turn((0.0, 0.0))])
    r = StrategyAgent(be, STRATEGIES["pct"]).forecast("female", HIST, [54, 60])
    assert r.valid, r.error
    assert "value_from_zscore" not in be.tool_names and "submit_percentile_forecast" in be.tool_names
    keep = baseline_forecast("keep_z", "female", HIST, [54, 60])["predictions"]
    for p, q in zip(r.predictions, keep):
        assert abs(p["height_cm"] - q["height_cm"]) < 0.01 and abs(p["weight_kg"] - q["weight_kg"]) < 0.01


def test_pct_bounded_clips_big_changes():
    be = ScriptedBackend([_pct_turn((2.0, -0.2), targets=(60,))])
    r = StrategyAgent(be, STRATEGIES["pct_bounded"]).forecast("female", HIST, [60])
    assert r.valid and r.extra["clipped"] == 1 and r.extra["z_changes"] == [PCT_CAP, -0.2]
    from growth import growth_ref as gr
    z_now = current_z("female", HIST, "height")[1]
    assert abs(gr.compute_zscore("female", 60, "height", r.predictions[0]["height_cm"])["z"] - (z_now + PCT_CAP)) < 1e-3


def test_pct_rejects_hidden_tool_and_bad_answers():
    be = ScriptedBackend([Turn(calls=[ToolCall("value_from_zscore", {"sex": "female", "age_months": 60,
                                                                     "measure": "height", "z": 0})]),
                          _pct_turn((0.0, None), targets=(60,))])
    r = StrategyAgent(be, STRATEGIES["pct"]).forecast("female", HIST, [60])
    assert "not available" in be.sent[0][0][0]
    assert not r.valid and "weight_z_change" in r.error


def test_pct_nudges_with_its_own_tool_name():
    be = ScriptedBackend([Turn(text="hmm"), _pct_turn((0.0, 0.0), targets=(60,))])
    r = StrategyAgent(be, STRATEGIES["pct"]).forecast("female", HIST, [60])
    assert r.valid and r.nudged and "submit_percentile_forecast" in be.sent[0]


class _Fixed:
    model = "fixed"

    def __init__(self, h, valid=True):
        self.h, self.valid = h, valid

    def forecast(self, sex, records, target_ages, language="English"):
        if not self.valid:
            return AgentResult(valid=False, error="invalid forecast: x", seconds=1)
        return AgentResult(valid=True, seconds=1, predictions=[
            {"target_age_months": t, "height_cm": self.h, "weight_kg": 20.0} for t in target_ages])


def test_self_consistency_takes_the_median():
    it = iter([_Fixed(100.0), _Fixed(130.0), _Fixed(110.0)])
    r = SelfConsistentAgent(lambda: next(it), 3).forecast("female", HIST, [60])
    assert r.valid and r.predictions[0]["height_cm"] == 110.0 and r.seconds == 3


def test_self_consistency_needs_a_majority():
    it = iter([_Fixed(100.0), _Fixed(0, valid=False), _Fixed(0, valid=False)])
    r = SelfConsistentAgent(lambda: next(it), 3).forecast("female", HIST, [60])
    assert not r.valid and r.extra["valid_samples"] == 1


def test_task_sets_are_fixed_and_nested():
    from evaluation.task_sets import shard, task_set
    quick, screen, pilot, dev = task_set("quick"), task_set("screen"), task_set("pilot"), task_set("dev")
    assert len(quick) == 8 and len(screen) == 24 and len(pilot) == 77
    assert len({t.cutoff_months for t in quick}) == 8
    assert {t.task_id for t in quick} <= {t.task_id for t in screen}
    assert {t.task_id for t in screen} <= {t.task_id for t in pilot} <= {t.task_id for t in dev}
    parts = [shard(dev, i, 3) for i in (1, 2, 3)]
    assert sorted(t.task_id for p in parts for t in p) == sorted(t.task_id for t in dev)
    assert not {t.child_id for t in parts[0]} & {t.child_id for t in parts[1]}


def test_ridge_is_leave_one_child_out_on_dev():
    from evaluation.stat_baseline import run_ridge
    from evaluation.task_sets import task_set
    tasks = task_set("screen")
    rows = run_ridge(task_set("dev"), tasks)
    assert rows and all(r["method"] == "ridge_z" for r in rows)
    assert all(r["pred"] is not None for r in rows if r["valid"])
    # a training set without the evaluated child gives the same answer: the child never sees itself
    kid = tasks[0].child_id
    same = run_ridge([t for t in task_set("dev") if t.child_id != kid], [tasks[0]])
    mine = [r for r in rows if r["task_id"] == tasks[0].task_id]
    assert [round(r["pred"], 6) for r in same] == [round(r["pred"], 6) for r in mine]


def test_run_script_names_and_files(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts"))
    import run_strategies as rs
    assert rs.method_name("tier2", 1, "") == "agent_tier2"
    assert rs.method_name("pct_bounded", 3, "_32b") == "strat_pct_bounded_sc3_32b"
    with tempfile.TemporaryDirectory() as d:
        monkeypatch.setattr(rs, "ROOT", Path(d))
        rs.main(["--method", "ridge", "--tasks", "screen", "--run", "t"])
        assert (Path(d) / "results/t/ridge_z.jsonl").exists() and (Path(d) / "results/t/ridge_z_info.json").exists()


def test_pct_retry_fixes_a_malformed_answer_once():
    missing = Turn(calls=[ToolCall("submit_percentile_forecast", {"predictions": [
        {"target_age_months": 54, "height_z_change": 0.0, "weight_z_change": 0.0}], "explanation": "x"})])
    be = ScriptedBackend([missing, _pct_turn((0.1, 0.0))])
    r = StrategyAgent(be, STRATEGIES["pct_retry"]).forecast("female", HIST, [54, 60])
    assert r.valid and r.extra["resubmits"] == 1 and "missing target age 60" in r.extra["resubmit_errors"][0]
    assert "missing target age 60" in be.sent[0][0][0]           # the model saw why
    be = ScriptedBackend([missing, missing])
    r = StrategyAgent(be, STRATEGIES["pct_retry"]).forecast("female", HIST, [54, 60])
    assert not r.valid and "missing target age" in r.error         # only one retry
    r = StrategyAgent(ScriptedBackend([missing]), STRATEGIES["pct"]).forecast("female", HIST, [54, 60])
    assert not r.valid                                              # plain pct: no retry


def test_tiers_never_retry():
    bad = Turn(calls=[ToolCall("submit_forecast", {"predictions": [], "explanation": ""})])
    from agents.agent import ForecastAgent
    agent = ForecastAgent(ScriptedBackend([bad, bad]), 2)
    r = agent.forecast("female", HIST, [54, 60])
    assert agent.max_resubmits == 0 and not r.valid and r.turns == 1


# ---------------------------------------------------------------- forced answer (pct_forced)
class ForcingBackend(ScriptedBackend):
    """A scripted backend that supports forced answers; records the ForcedAnswer each send() was asked for."""
    forced_answers = True

    def send(self, conv):
        self.forces = getattr(self, "forces", []) + [conv.force]
        return self.turns.pop(0)


def _pinned(changes, targets=(54, 60)):
    """A forced answer in the pinned shape: one key per target age."""
    preds = {f"{t:g}_months": {"height_z_change": changes[0], "weight_z_change": changes[1]} for t in targets}
    return Turn(calls=[ToolCall("submit_percentile_forecast", {"predictions": preds, "explanation": "x"})])


def test_pct_forced_asks_for_schema_checked_json_when_the_model_stops():
    be = ForcingBackend([Turn(text="I think it stays."), _pinned((0.0, 0.0))])
    r = StrategyAgent(be, STRATEGIES["pct_forced"]).forecast("female", HIST, [54, 60])
    assert r.valid, r.error
    assert r.extra["forced_answer"] == "no submit" and be.sent == [[]]   # no reminder text: the forced call is it
    first, forced = be.forces
    assert first is None and forced.name == "submit_percentile_forecast"
    preds = forced.schema["properties"]["predictions"]
    assert preds["required"] == ["54_months", "60_months"] and preds["additionalProperties"] is False
    assert "target_age_months" not in preds["properties"]["54_months"]["properties"]
    keep = baseline_forecast("keep_z", "female", HIST, [54, 60])["predictions"]
    assert [p["target_age_months"] for p in r.predictions] == [54, 60]
    assert abs(r.predictions[1]["height_cm"] - keep[1]["height_cm"]) < 0.01


def test_pct_forced_replaces_a_malformed_answer_once():
    missing = _pct_turn((0.0, 0.0), targets=(54,))
    be = ForcingBackend([missing, _pinned((0.1, 0.0))])
    r = StrategyAgent(be, STRATEGIES["pct_forced"]).forecast("female", HIST, [54, 60])
    assert r.valid and r.extra["forced_answer"].startswith("invalid: invalid forecast: missing target age 60")
    assert "missing target age 60" in be.sent[0][0][0]           # the model saw why
    be = ForcingBackend([missing, _pinned((0.0, None))])
    r = StrategyAgent(be, STRATEGIES["pct_forced"]).forecast("female", HIST, [54, 60])
    assert not r.valid and "weight_z_change" in r.error and r.turns == 2   # the forced answer is checked too, once


def test_pct_forced_answers_on_the_last_turn():
    from agents.agent import MAX_TURNS
    look = Turn(calls=[ToolCall("compute_zscore", {"sex": "female", "age_months": 48, "measure": "height",
                                                   "value": 103.5})])
    be = ForcingBackend([look] * (MAX_TURNS - 1) + [_pinned((0.0, 0.0))])
    r = StrategyAgent(be, STRATEGIES["pct_forced"]).forecast("female", HIST, [54, 60])
    assert r.valid and r.turns == MAX_TURNS and r.extra["forced_answer"] == "turn limit"
    assert be.forces[-1] is not None and not any(be.forces[:-1])


def test_tiers_and_plain_pct_never_force():
    from agents.agent import ForecastAgent
    from agents.error_codes import NO_SUBMIT
    be = ForcingBackend([Turn(text="a"), Turn(text="b")])
    r = ForecastAgent(be, 2).forecast("female", HIST, [54, 60])
    assert r.error == NO_SUBMIT and not any(be.forces) and "forced_answer" not in r.extra
    be = ForcingBackend([_pct_turn((0.0, 0.0), targets=(54,))])
    r = StrategyAgent(be, STRATEGIES["pct"]).forecast("female", HIST, [54, 60])
    assert not r.valid and not any(be.forces)


def test_pct_forced_needs_a_backend_that_can_force():
    with pytest.raises(ValueError, match="forced answers"):
        StrategyAgent(ScriptedBackend([]), STRATEGIES["pct_forced"])


def test_pct_neutral_differs_from_pct_retry_only_in_the_puberty_text():
    from dataclasses import replace
    from agents.strategies import PCT_NEUTRAL_PROMPT, PCT_PROMPT
    n, r = STRATEGIES["pct_neutral"], STRATEGIES["pct_retry"]
    assert replace(n, name=r.name, description=r.description, prompt=None) == r
    agent = StrategyAgent(None, n)
    assert agent.system_prompt == PCT_NEUTRAL_PROMPT and "pubertal spurt)" not in agent.system_prompt
    assert "expected timing of the pubertal spurt" in PCT_PROMPT and "not a reason to move up" in PCT_NEUTRAL_PROMPT
    assert StrategyAgent(None, r).system_prompt == PCT_PROMPT


# ---------------------------------------------------------------- triage: judge the line first, then move only if off it
HIST3 = [{"age_months": 24, "height_cm": 86.0, "weight_kg": 12.0}] + HIST


def _triage_turn(height_follows, weight_follows, changes, targets=(54, 60)):
    preds = [{"target_age_months": t, "height_z_change": changes[0], "weight_z_change": changes[1]} for t in targets]
    return Turn(calls=[ToolCall("submit_triage_forecast", {
        "height_follows_line": height_follows, "weight_follows_line": weight_follows, "evidence": "",
        "predictions": preds, "explanation": "x"})])


def test_triage_uses_keep_z_for_a_measure_on_its_line():
    be = ForcingBackend([_triage_turn(True, True, (0.4, -0.3))])   # changes given anyway: ignored
    agent = StrategyAgent(be, STRATEGIES["triage"])
    r = agent.forecast("female", HIST3, [54, 60])
    assert r.valid, r.error
    keep = baseline_forecast("keep_z", "female", HIST3, [54, 60])["predictions"]
    for p, q in zip(r.predictions, keep):
        assert abs(p["height_cm"] - q["height_cm"]) < 1e-9 and abs(p["weight_kg"] - q["weight_kg"]) < 1e-9
    assert r.extra["follows_line"] == {"height": True, "weight": True} and r.extra["z_changes"] == [0.0] * 4
    assert set(r.extra["rule_follows_line"]) == {"height", "weight"}
    assert "submit_triage_forecast" in be.tool_names and "value_from_zscore" not in be.tool_names
    prompt = agent.user_prompt("female", HIST3, [54, 60], "English")
    assert "Z-scores at each visit" in prompt and "z per year" in prompt


def test_triage_moves_only_the_measure_off_its_line_and_caps_it():
    from growth import growth_ref as gr
    be = ForcingBackend([_triage_turn(False, True, (0.9, 0.4), targets=(60,))])
    r = StrategyAgent(be, STRATEGIES["triage"]).forecast("female", HIST3, [60])
    assert r.valid and r.extra["clipped"] == 1 and r.extra["z_changes"] == [PCT_CAP, 0.0]
    z_now = current_z("female", HIST3, "height")[1]
    assert abs(gr.compute_zscore("female", 60, "height", r.predictions[0]["height_cm"])["z"] - (z_now + PCT_CAP)) < 1e-3
    keep = baseline_forecast("keep_z", "female", HIST3, [60])["predictions"][0]
    assert abs(r.predictions[0]["weight_kg"] - keep["weight_kg"]) < 1e-9


def test_triage_needs_a_judgement_for_each_measure_with_history():
    bad = _triage_turn(None, True, (0.0, 0.0))
    be = ForcingBackend([bad, _triage_turn(True, True, (0.0, 0.0))])
    r = StrategyAgent(be, STRATEGIES["triage"]).forecast("female", HIST3, [54, 60])
    assert r.valid and r.extra["resubmits"] == 1 and "no height_follows_line" in r.extra["resubmit_errors"][0]
    weight_only = [{"age_months": 48, "height_cm": None, "weight_kg": 16.4}]   # no height: null is the right answer
    r = StrategyAgent(ForcingBackend([_triage_turn(None, True, (0.0, 0.0))]), STRATEGIES["triage"]).forecast(
        "female", weight_only, [54, 60])
    assert r.valid and r.extra["follows_line"] == {"height": None, "weight": True}
    assert r.predictions[0]["height_cm"] is None and r.extra["rule_follows_line"]["weight"] is None   # one visit


def test_regularity_rule():
    from agents.strategies import RULE_SLOPE, regularity, rule_follows_line
    assert regularity("female", HIST, "height") is None and rule_follows_line("female", HIST, "height") is None
    slope, jump = regularity("female", HIST3, "height")
    assert 0 < slope <= RULE_SLOPE and jump < 0.3 and rule_follows_line("female", HIST3, "height") is True
    drifting = HIST3 + [{"age_months": 60, "height_cm": 116.0, "weight_kg": 18.0}]   # well above her line
    assert rule_follows_line("female", drifting, "height") is False
