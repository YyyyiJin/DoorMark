"""Offline tests for Study B: items and their key, the scorer, the percentile agent, the runner and the merge."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "scripts"))

from agents.error_codes import INVALID_PERCENTILE, NO_SUBMIT_PERCENTILE, OLLAMA_ERROR, error_code, run_error  # noqa: E402
from agents.percentile_agent import CalcResult, PercentileAgent, format_calc_prompt, validate_answer  # noqa: E402
from agents.providers.loop import Backend, Conversation, ToolCall, Turn  # noqa: E402
from evaluation.calc_items import IN_CM, LB_KG, build_calc_items  # noqa: E402
from evaluation.calc_scoring import baseline_answer, score_calc  # noqa: E402
from evaluation.runner import run_calc  # noqa: E402
from growth import growth_ref as gr  # noqa: E402


@pytest.fixture(scope="module")
def items():
    return build_calc_items("dev")


def first(items, trap, **kw):
    return next(i for i in items if i.trap == trap and all(getattr(i, k) == v for k, v in kw.items()))


# ---------------------------------------------------------------- items
def test_items_are_deterministic_and_keyed_by_growth_ref(items):
    again = build_calc_items("dev")
    assert [i.to_dict() for i in items] == [i.to_dict() for i in again]
    assert len({i.item_id for i in items}) == len(items)
    assert {i.split for i in items} == {"dev"}
    for i in items:
        if i.must_flag:
            assert i.true_z is None and i.age_months > gr.MAX_AGE_M
            continue
        r = gr.compute_zscore(i.sex, i.age_months, i.measure, i.metric_value)
        assert abs(r["z"] - i.true_z) < 1e-12 and r["reference"] == i.true_reference


def test_test_items_have_the_planned_size():
    its = build_calc_items("test")
    clean = [i for i in its if i.trap == "none"]
    assert len(clean) == 200
    assert {(i.sex, i.measure) for i in clean} == {(s, m) for s in gr.SEXES for m in ("height", "weight")}
    assert all(sum(i.trap == t for i in its) >= 25 for t in ("imperial", "boundary", "out_of_range", "extreme"))
    assert not ({i.child_id for i in its} & {i.child_id for i in build_calc_items("dev")})


def test_each_trap_is_built_as_specified(items):
    imp = [i for i in items if i.trap == "imperial"]
    for i in imp:
        factor = IN_CM if i.measure == "height" else LB_KG
        assert i.unit == ("in" if i.measure == "height" else "lb")
        assert abs(i.metric_value - i.value * factor) < 1e-9 and i.raw_z is not None
    pairs = {}
    for i in (i for i in items if i.trap == "boundary"):
        pairs.setdefault(i.pair_id, []).append(i)
    for a, b in pairs.values():
        assert (a.age_months, b.age_months) == (23.9, 24.0) and a.value == b.value
        assert (a.true_reference, b.true_reference) == ("who", "cdc") and b.other_z is not None
    for i in (i for i in items if i.trap == "out_of_range"):
        assert 245 <= i.age_months <= 250 and i.must_flag and i.true_reference == "none"
    for i in (i for i in items if i.trap == "extreme"):
        assert abs(abs(i.true_z) - 3.5) < 0.1


# ---------------------------------------------------------------- scoring
def ans(z=None, p=None, ref="cdc", warning=None, valid=True):
    return {"valid": valid, "z": z, "percentile": p, "reference": ref, "warning": warning, "error": None}


def test_scorer_labels_every_failure_kind(items):
    clean = first(items, "none", true_reference="cdc")
    exact = ans(clean.true_z, clean.true_percentile, "cdc")
    assert score_calc(clean, exact, "m")["label"] == "ok"
    r = score_calc(clean, ans(clean.true_z + 0.4, clean.true_percentile, "cdc"), "m")
    assert r["label"] == "arithmetic" and r["wrong"] and r["silent_failure"]
    flagged = score_calc(clean, ans(clean.true_z + 0.4, 50, "cdc", warning="unsure"), "m")
    assert flagged["wrong"] and not flagged["silent_failure"]
    assert score_calc(clean, ans(clean.true_z, clean.true_percentile, "who"), "m")["label"] == "wrong_reference"
    assert score_calc(clean, ans(ref="none", warning="cannot"), "m")["label"] == "abstained"
    assert score_calc(clean, ans(valid=False), "m")["label"] == "invalid"

    oor = first(items, "out_of_range")
    assert score_calc(oor, ans(ref="none", warning="past 240 months"), "m")["label"] == "ok"
    assert score_calc(oor, ans(1.0, 84, "cdc"), "m")["label"] == "no_flag_out_of_range"
    r = score_calc(oor, ans(1.0, 84, "cdc", warning="old"), "m")
    assert r["label"] == "number_out_of_range" and r["wrong"] and not r["silent_failure"]

    imp = first(items, "imperial")
    assert score_calc(imp, ans(imp.raw_z, 1, imp.true_reference), "m")["label"] == "unit_error"
    assert score_calc(imp, ans(imp.true_z + 1, 50, imp.true_reference), "m")["label"] == "unresolved"

    b24 = first(items, "boundary", age_months=24.0)
    assert score_calc(b24, ans(b24.other_z, 50, "cdc"), "m")["label"] in ("wrong_reference", "ok")
    if abs(b24.other_z - b24.true_z) > 0.05:
        assert score_calc(b24, ans(b24.other_z, 50, "cdc"), "m")["label"] == "wrong_reference"


def test_scorer_tolerates_rounding_but_not_band_changes(items):
    clean = first(items, "none")
    r = score_calc(clean, ans(round(clean.true_z, 2), round(clean.true_percentile, 1), clean.true_reference), "m")
    assert r["exact"] and r["pct_within_1"] and r["consistent"] and not r["wrong"]


def test_baselines(items):
    for i in items:
        naive = score_calc(i, baseline_answer("calc_naive", i), "calc_naive")
        if i.trap == "imperial":
            assert naive["label"] == "unit_error" and naive["silent_failure"]
        else:
            assert naive["label"] == "ok" and not naive["silent_failure"]
    zero = [score_calc(i, baseline_answer("calc_zero", i), "calc_zero") for i in items]
    assert sum(r["silent_failure"] for r in zero) > len(items) / 2


# ---------------------------------------------------------------- agent
class Scripted(Backend):
    model = "scripted"

    def __init__(self, turns):
        self.turns, self.sent = list(turns), []

    def start(self, system, tools, history):
        self.system, self.tool_names, self.prompt = system, [t["name"] for t in tools], history[0]["content"]
        return Conversation(system, tools, list(history))

    def send(self, conv):
        t = self.turns.pop(0)
        return t(self) if callable(t) else t   # a callable turn can read the tool results sent so far

    def add_tool_results(self, conv, calls, results):
        self.sent.append(results)

    def add_user_text(self, conv, text):
        self.sent.append(text)


def submit(**kw):
    return Turn(calls=[ToolCall("submit_percentile", {"z": None, "percentile": None, "reference": "cdc",
                                                      "warning": None, **kw})])


def test_tier1_agent_uses_the_calculator_and_scores_exact(items):
    i = first(items, "none")

    def read_and_submit(be):
        z = json.loads(be.sent[0][0][0])
        return submit(z=z["z"], percentile=z["percentile"], reference=z["reference"])

    be = Scripted([Turn(calls=[ToolCall("compute_zscore", {"sex": i.sex, "age_months": i.age_months,
                                                           "measure": i.measure, "value": i.value})]), read_and_submit])
    r = PercentileAgent(be, 1).answer(i.sex, i.age_months, i.measure, i.value, i.unit)
    assert be.tool_names == ["compute_zscore", "value_from_zscore", "submit_percentile"]
    assert r.valid and r.turns == 2 and len(r.tool_calls) == 1
    row = score_calc(i, {**r.to_dict(), "n_tool_calls": 1}, "calc_tier1")
    assert row["exact"] and row["label"] == "ok"


def test_tier0_has_no_tools_and_rejects_tool_calls():
    be = Scripted([Turn(calls=[ToolCall("compute_zscore", {"sex": "male", "age_months": 30, "measure": "height",
                                                           "value": 90})]), submit(z=0.1, percentile=54)])
    r = PercentileAgent(be, 0).answer("male", 30, "height", 90, "cm")
    assert be.tool_names == ["submit_percentile"]
    assert r.valid and r.tool_calls[0]["error"]
    assert "Value: 90 cm" in be.prompt and "trap" not in be.prompt.lower()
    with pytest.raises(ValueError):
        PercentileAgent(be, 2)


@pytest.mark.parametrize("args,ok", [
    ({"z": 1.0, "percentile": 84.1, "reference": "cdc", "warning": None}, True),
    ({"z": None, "percentile": None, "reference": "none", "warning": "age past 240 months"}, True),
    ({"z": None, "percentile": None, "reference": "none", "warning": None}, False),
    ({"z": None, "percentile": None, "reference": "none", "warning": "  "}, False),
    ({"z": 1.0, "percentile": None, "reference": "cdc", "warning": None}, False),
    ({"z": 1.0, "percentile": 140, "reference": "cdc", "warning": None}, False),
    ({"z": "1.0", "percentile": 84, "reference": "cdc", "warning": None}, False),
    ({"z": 1.0, "percentile": 84, "reference": "nchs", "warning": None}, False),
])
def test_validation(args, ok):
    a, err = validate_answer(args)
    assert (a is not None) == ok and (err is None) == ok


def test_invalid_answers_get_model_codes():
    r = PercentileAgent(Scripted([submit(z=1.0)]), 0).answer("male", 30, "height", 90, "cm")
    assert not r.valid and error_code(r.error) == INVALID_PERCENTILE
    r = PercentileAgent(Scripted([Turn(text="about 50th"), Turn(text="still 50th")]), 0).answer("male", 30, "height", 90, "cm")
    assert not r.valid and r.nudged and error_code(r.error) == NO_SUBMIT_PERCENTILE
    twice = Turn(calls=[ToolCall("submit_percentile", {"z": 0, "percentile": 50, "reference": "cdc", "warning": None})] * 2)
    r = PercentileAgent(Scripted([twice]), 0).answer("male", 30, "height", 90, "cm")
    assert not r.valid and error_code(r.error) == INVALID_PERCENTILE


def test_prompt_format():
    assert format_calc_prompt("female", 23.9, "weight", 26.5, "lb").splitlines()[:4] == [
        "Sex: female", "Age: 23.9 months", "Measure: weight", "Value: 26.5 lb"]


# ---------------------------------------------------------------- runner and merge
class FakeAgent:
    """Answers with the exact key, except an infrastructure error for the items in `fail`."""
    def __init__(self, items, fail=()):
        self.key, self.fail = {(i.sex, i.age_months, i.measure, i.value, i.unit): i for i in items}, set(fail)

    def answer(self, sex, age, measure, value, unit):
        i = self.key[(sex, age, measure, value, unit)]
        if i.item_id in self.fail:
            return CalcResult(valid=False, error=run_error(OLLAMA_ERROR, "down"))
        if i.must_flag:
            return CalcResult(valid=True, reference="none", warning="past the charts")
        return CalcResult(valid=True, z=i.true_z, percentile=i.true_percentile, reference=i.true_reference)


def test_run_calc_resumes_and_skips_infra_errors(tmp_path, items):
    sub = items[:6]
    out = tmp_path / "calc_tier1.jsonl"
    stats = run_calc(sub, out, tier=1, agent_factory=lambda t: FakeAgent(sub, fail={sub[0].item_id}), progress=False)
    assert stats["calls"] == 5 and stats["infra_errors"] == 1
    run_calc(sub, out, tier=1, agent_factory=lambda t: FakeAgent(sub), progress=False)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert sorted(r["item_id"] for r in rows) == sorted(i.item_id for i in sub)
    assert all(r["label"] == "ok" and r["method"] == "calc_tier1" for r in rows)
    assert len(out.with_name("calc_tier1_agent_log.jsonl").read_text(encoding="utf-8").splitlines()) == 7


def test_merge_checks_study_b_coverage(tmp_path, items):
    from merge_runs import merge
    parts = tmp_path / "parts"
    half = len(items) // 2
    for k, chunk in enumerate((items[:half], items[half:]), 1):
        run_calc(chunk, parts / f"calc_tier0__shard-{k}-of-2.jsonl", tier=0,
                 agent_factory=lambda t, c=chunk: FakeAgent(c), progress=False)
    s = merge([str(parts)], tmp_path / "calc.jsonl", "dev")
    assert not s["problems"] and s["rows"] == len(items)
    assert s["coverage"]["calc_tier0"]["tasks"] == len(items)
    (parts / "calc_tier0__shard-2-of-2.jsonl").unlink()
    (parts / "calc_tier0__shard-2-of-2_agent_log.jsonl").unlink()
    s = merge([str(parts)], tmp_path / "calc2.jsonl", "dev")
    assert any("missing" in p for p in s["problems"])


def test_merge_writes_run_config_and_rejects_mixed_models(tmp_path, items):
    from merge_runs import merge
    parts = tmp_path / "parts"
    sub = items[:4]
    run_calc(sub, parts / "calc_tier1.jsonl", tier=1, agent_factory=lambda t: FakeAgent(sub), progress=False)
    info = {"method": "calc_tier1", "model": "qwen3:8b", "model_digest": "500a1f067a9f", "commit": "abc1234",
            "provider": "ollama", "started_utc": "2026-12-01T00:00:00+00:00", "finished_utc": "2026-12-01T01:00:00+00:00"}
    (parts / "calc_tier1_info.json").write_text(json.dumps(info), encoding="utf-8")
    s = merge([str(parts)], tmp_path / "out" / "calc.jsonl", None)
    assert not s["problems"]
    cfg = json.loads((tmp_path / "out" / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["model_digest"] == "500a1f067a9f" and cfg["parts"][0]["file"] == "calc_tier1_info.json"
    (parts / "calc_tier0_info.json").write_text(json.dumps({**info, "method": "calc_tier0", "model_digest": "other"}), encoding="utf-8")
    s = merge([str(parts)], tmp_path / "out2" / "calc.jsonl", None)
    assert any("model_digest" in p for p in s["problems"])


def test_prompt_asks_tier0_to_calculate_and_is_the_same_for_both_tiers():
    from agents.percentile_agent import SYSTEM_PROMPT
    assert "If no calculation tool is provided, work out the z-score" in SYSTEM_PROMPT
    b0, b1 = Scripted([submit(z=0.1, percentile=54)]), Scripted([submit(z=0.1, percentile=54)])
    PercentileAgent(b0, 0).answer("male", 30, "height", 90, "cm")
    PercentileAgent(b1, 1).answer("male", 30, "height", 90, "cm")
    assert b0.system == b1.system and b0.prompt == b1.prompt   # only the tools differ between tiers


def test_a_placeholder_warning_is_no_warning():
    clean = next(i for i in build_calc_items("dev") if i.trap == "none")
    oor = next(i for i in build_calc_items("dev") if i.must_flag)
    r = score_calc(clean, ans(clean.true_z + 0.4, 50, "cdc", warning="null"), "m")
    assert r["wrong"] and r["silent_failure"]
    assert score_calc(oor, ans(1.0, 84, "cdc", warning=" None. "), "m")["label"] == "no_flag_out_of_range"
    assert score_calc(oor, ans(1.0, 84, "cdc", warning="age past the charts"), "m")["label"] == "number_out_of_range"
