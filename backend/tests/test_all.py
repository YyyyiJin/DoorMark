import sys, json, math, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from growth import growth_ref as gr
from agents.agent import GrowthAgent
from growth.baselines import baseline_forecast
from agents.tools import run_tool
from fake_client import FakeClient


def test_who_median_is_zero():
    # WHO boys, 12 months, length median 75.7 cm (WHO length-for-age table)
    assert abs(gr.compute_zscore("male", 12, "height", 75.7488)["z"]) < 1e-3


def test_roundtrip():
    for sex in ("male", "female"):
        for age in (1, 11.5, 23.9, 24, 60.25, 150, 239):
            for m in ("height", "weight"):
                v = gr.lms(sex, m, age)[1] * 1.05
                z = gr.compute_zscore(sex, age, m, v)["z"]
                assert abs(gr.value_from_zscore(sex, age, m, z)["value"] - v) < 1e-6


def test_matches_rcpchgrowth_if_installed():
    try:
        from rcpchgrowth.global_functions import sds_for_measurement
    except ImportError:
        return
    for sex, age_y, v in (("male", 5.0, 108.0), ("female", 10.5, 140.0), ("male", 15.0, 170.0)):
        ours = gr.compute_zscore(sex, age_y * 12, "height", v)["z"]
        theirs = sds_for_measurement("cdc", age_y, "height", v, sex)
        assert abs(ours - theirs) < 0.02, (ours, theirs)


def test_tier_gating():
    txt, err = run_tool("get_reference_curve", {"sex": "male", "measure": "height", "start_month": 24, "end_month": 36}, tier=1)
    assert err
    txt, err = run_tool("compute_zscore", {"sex": "dog", "age_months": 24, "measure": "height", "value": 90}, tier=1)
    assert err and "sex" in json.loads(txt)["error"]


HIST = [{"age_months": 36, "height_cm": 96.0, "weight_kg": 14.5}, {"age_months": 48, "height_cm": 103.5, "weight_kg": 16.4}]


def test_agent_with_tools_equals_keep_z():
    r = GrowthAgent(tier=1, client=FakeClient()).forecast("female", HIST, [54, 60])
    assert r.valid, r.error
    b = baseline_forecast("keep_z", "female", HIST, [54, 60])
    for p, q in zip(r.predictions, b["predictions"]):
        assert abs(p["height_cm"] - q["height_cm"]) < 0.01


def test_agent_invalid_outputs():
    r = GrowthAgent(tier=0, client=FakeClient("no_submit")).forecast("female", HIST, [60])
    assert not r.valid and r.nudged and r.error == "no submit_forecast call"
    r = GrowthAgent(tier=0, client=FakeClient("bad")).forecast("female", HIST, [60])
    assert not r.valid and "invalid forecast" in r.error


def test_pipeline_end_to_end():
    from evaluation.tasks import build_tasks
    from evaluation.runner import run_agent, run_baselines
    from evaluation import metrics as M
    tasks = [t for t in build_tasks() if t.split == "dev"][:20]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "pred.jsonl"
        run_baselines(tasks, p)
        for tier in (0, 1):
            run_agent(tasks, p, tier=tier, reps=2, workers=2, progress=False,
                      agent_factory=lambda t: GrowthAgent(tier=t, client=FakeClient()))
        # resume: nothing re-run
        st = run_agent(tasks, p, tier=1, reps=2, progress=False, agent_factory=lambda t: GrowthAgent(tier=t, client=FakeClient()))
        assert st["calls"] == 0
        df = M.load_predictions(p)
        s = M.summary_table(df)
        assert set(s.method) == {"keep_z", "keep_z_mean3", "z_trend", "agent_tier0", "agent_tier1"}
        c = M.paired_compare(df, "agent_tier1", "keep_z")
        assert (c.mean_diff.abs() < 1e-3).all()  # tool outputs are rounded
        assert len(M.tool_usage(Path(d) / "pred_agent_log.jsonl")) == 2


def test_ollama_agent_with_tools_equals_keep_z():
    from agents.agent import OllamaGrowthAgent
    from fake_client import FakeOllamaHttp
    r = OllamaGrowthAgent(tier=1, http=FakeOllamaHttp()).forecast("female", HIST, [54, 60])
    assert r.valid, r.error
    assert [c["name"] for c in r.tool_calls][:2] == ["compute_zscore", "compute_zscore"]
    b = baseline_forecast("keep_z", "female", HIST, [54, 60])
    for p, q in zip(r.predictions, b["predictions"]):
        assert abs(p["height_cm"] - q["height_cm"]) < 0.01
    r0 = OllamaGrowthAgent(tier=0, http=FakeOllamaHttp()).forecast("female", HIST, [60])
    assert r0.valid and not r0.tool_calls


def test_provider_switch(monkeypatch):
    from agents import agent
    monkeypatch.setenv("TINYTREND_PROVIDER", "ollama")
    monkeypatch.setenv("TINYTREND_OLLAMA_MODEL", "llama3.1:8b")
    assert agent.current_model() == "llama3.1:8b"
    assert isinstance(agent.make_agent(tier=0), agent.OllamaGrowthAgent)
    monkeypatch.setenv("TINYTREND_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert isinstance(agent.make_agent(tier=0), agent.GrowthAgent)
    monkeypatch.setenv("TINYTREND_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setenv("TINYTREND_GEMINI_MODEL", "gemini-2.5-flash")
    assert agent.current_model() == "gemini-2.5-flash" and agent.has_credentials()
    assert isinstance(agent.make_agent(tier=0), agent.GeminiGrowthAgent)


def test_infra_errors_are_retried_not_scored():
    from evaluation.tasks import build_tasks
    from evaluation.runner import run_agent
    from evaluation import metrics as M

    class Down:
        def __init__(self):
            self.beta = self
            self.messages = self

        def create(self, **kw):
            import anthropic, httpx2
            raise anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x"))

    tasks = [t for t in build_tasks() if t.split == "dev"][:8]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "pred.jsonl"
        try:
            run_agent(tasks, p, tier=1, workers=1, progress=False,
                      agent_factory=lambda t: GrowthAgent(tier=t, client=Down()))
            raise AssertionError("should stop after repeated connection errors")
        except RuntimeError as e:
            assert "in a row" in str(e)
        assert not p.exists() or p.read_text() == ""
        st = run_agent(tasks, p, tier=1, workers=2, progress=False,
                       agent_factory=lambda t: GrowthAgent(tier=t, client=FakeClient()))
        assert st["calls"] == len(tasks)
        assert M.load_predictions(p).valid.all()


def test_gemini_agent_with_tools_equals_keep_z():
    from agents.agent import GeminiGrowthAgent, RateLimiter
    from fake_client import FakeGeminiClient
    slept = []
    cl = FakeGeminiClient(fail_first=2)   # two 429s, then answers
    r = GeminiGrowthAgent(tier=1, client=cl, limiter=RateLimiter(0), sleep=slept.append).forecast("female", HIST, [54, 60])
    assert r.valid, r.error
    assert slept == [3.0, 3.0]            # server retryDelay "2s" + 1 s margin
    b = baseline_forecast("keep_z", "female", HIST, [54, 60])
    for p, q in zip(r.predictions, b["predictions"]):
        assert abs(p["height_cm"] - q["height_cm"]) < 0.01
    r0 = GeminiGrowthAgent(tier=0, client=FakeGeminiClient(), limiter=RateLimiter(0)).forecast("female", HIST, [60])
    assert r0.valid and not r0.tool_calls
    # quota never comes back: after the retries the error is an infra error (not scored, retried on the next run)
    from evaluation.runner import is_infra_error
    r1 = GeminiGrowthAgent(tier=0, client=FakeGeminiClient(fail_first=99), limiter=RateLimiter(0), retries=2,
                           sleep=lambda s: None).forecast("female", HIST, [60])
    assert not r1.valid and is_infra_error(r1.error), r1.error


def test_rate_limiter_window_and_priority():
    from agents.agent import RateLimiter
    t, waits = [0.0], []

    def sleep(s):
        waits.append(s)
        t[0] += s
    lim = RateLimiter(rpm=6, clock=lambda: t[0], sleep=sleep, reserve=2)
    for _ in range(4):          # normal calls may use 6 - 2 slots per minute at once
        lim.wait()
    assert waits == []
    lim.wait(priority=True)     # an interactive call uses a reserved slot without waiting
    lim.wait(priority=True)
    assert waits == []
    lim.wait()                  # the window is full: wait until the first call is 60 s old
    assert waits == [60.0]
    no_limit = RateLimiter(rpm=0, clock=lambda: t[0], sleep=sleep)
    for _ in range(50):
        no_limit.wait()
    assert waits == [60.0]


def test_gemini_thinking_off_falls_back_when_a_setting_is_refused():
    from types import SimpleNamespace as NS
    from google.genai import errors
    from agents.agent import GeminiGrowthAgent, RateLimiter
    from fake_client import FakeGeminiClient
    cl = FakeGeminiClient()
    real, seen = cl.models.generate_content, []

    def gen(model, contents, config):
        tc = config.thinking_config
        seen.append(None if tc is None else (tc.thinking_level, tc.thinking_budget))
        if tc is not None and tc.thinking_level is not None:   # like a 2.x model: no thinking_level
            raise errors.ClientError(400, {"error": {"code": 400, "message": "Thinking level is not supported",
                                                     "status": "INVALID_ARGUMENT"}})
        return real(model, contents, config)
    cl.models.generate_content = gen
    r = GeminiGrowthAgent(tier=0, model="gemini-flash-latest", client=cl, limiter=RateLimiter(0),
                          thinking=False).forecast("female", HIST, [60])
    assert r.valid, r.error
    assert seen[-1] == (None, 0)          # ended on thinking_budget=0
    assert GeminiGrowthAgent(tier=0, client=FakeGeminiClient(), limiter=RateLimiter(0)).config.thinking_config is None


def test_gemini_unknown_model_switches_to_available_one():
    from agents import agent
    from fake_client import FakeGeminiClient
    agent._resolved_gemini_model.clear()
    cl = FakeGeminiClient()
    cl.models.available = ["gemini-2.0-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro"]
    a = agent.GeminiGrowthAgent(tier=1, model="gemini-flash-latest", client=cl, limiter=agent.RateLimiter(0))
    r = a.forecast("female", HIST, [54, 60])
    assert r.valid, r.error
    assert a.model == "gemini-2.5-flash" and r.served_model == "gemini-2.5-flash"
    b = agent.GeminiGrowthAgent(tier=0, model="gemini-flash-latest", client=cl, limiter=agent.RateLimiter(0))
    assert b.model == "gemini-2.5-flash"   # later agents reuse the choice
    agent._resolved_gemini_model.clear()


# ---------------------------------------------------------------- retrieval (tier 4, knn_z)
def _a_dev_child():
    from evaluation.tasks import load_children, split_of
    kids = load_children()
    cid = next(c for c in sorted(kids) if split_of(c) == "dev")
    kid = kids[cid]
    hist = [r for r in kid["records"] if r["age_months"] <= 72]
    return cid, kid["sex"], hist


def test_retrieval_tier_gating():
    args = {"sex": "female", "measure": "height", "history": HIST, "target_ages": [54, 60]}
    txt, err = run_tool("find_similar_children", args, tier=2)
    assert err and "not available" in txt
    txt, err = run_tool("find_similar_children", args, tier=4)
    assert not err, txt
    r = json.loads(txt)
    assert 1 <= len(r["neighbors"]) <= 5 and r["summary"][0]["n"] == len(r["neighbors"])
    assert [n["distance"] for n in r["neighbors"]] == sorted(n["distance"] for n in r["neighbors"])
    txt, err = run_tool("find_similar_children", {**args, "target_ages": [40]}, tier=4)
    assert err  # a target before the last visit is rejected


def test_retrieval_pool_is_dev_only_and_leave_one_out():
    from growth import retrieval
    from evaluation.tasks import split_of
    assert retrieval._pool() and all(split_of(c["id"]) == "dev" for c in retrieval._pool())
    cid, sex, hist = _a_dev_child()
    real_same = retrieval._same_child
    try:
        retrieval._same_child = lambda q, c: False      # switch off the safety net to test the explicit exclusion
        r = retrieval.find_similar(sex, hist, "height", [78, 84])
        assert r["neighbors"][0]["distance"] < 1e-9      # the child finds itself...
        with retrieval.exclude_children([cid]):
            r = retrieval.find_similar(sex, hist, "height", [78, 84])
        assert r["neighbors"][0]["distance"] > 1e-9      # ...unless it is excluded
    finally:
        retrieval._same_child = real_same
    r = retrieval.find_similar(sex, hist, "height", [78, 84])  # the safety net alone also excludes it
    assert r["neighbors"][0]["distance"] > 1e-9


def test_knn_baseline_and_fallback():
    from growth.baselines import RETRIEVAL_BASELINES
    assert RETRIEVAL_BASELINES == ("knn_z",)
    k = baseline_forecast("knn_z", "female", HIST, [54, 60])["predictions"]
    assert all(30 < p["height_cm"] < 230 and 1 < p["weight_kg"] < 250 for p in k)
    old = [{"age_months": 228, "height_cm": 165.0, "weight_kg": 58.0}]   # no pool child covers 234-240 months
    a = baseline_forecast("knn_z", "female", old, [234, 240])["predictions"]
    b = baseline_forecast("keep_z", "female", old, [234, 240])["predictions"]
    assert all(abs(p["height_cm"] - q["height_cm"]) < 1e-9 for p, q in zip(a, b))


def test_agent_tier4_runs():
    r = GrowthAgent(tier=4, client=FakeClient()).forecast("female", HIST, [54, 60])
    assert r.valid, r.error
