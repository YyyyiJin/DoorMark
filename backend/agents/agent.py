"""LLM growth-forecast agent: Claude (Anthropic), Gemini (Google) or a local Ollama model.

The agent is written once (`ForecastAgent`) and runs on any provider backend from the providers package, through the shared
`run_tool_loop()`. The same agent runs at every ablation tier. Only the tool list changes:
model, system prompt, user prompt format, loop rules and output channel (`submit_forecast`) stay fixed.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import anthropic

from agents.providers import (GEMINI_MODEL, GEMINI_RETRIES, OLLAMA_MODEL, AnthropicBackend, Backend, GeminiBackend,
                       OllamaBackend, RateLimiter, Turn, gemini_client, list_gemini_models, ollama_available,
                       pick_gemini_model, run_tool_loop, _resolved_gemini_model)
from agents.providers import _GEMINI_LIMITER  # noqa: F401  (re-exported: app.py reserves chat slots through agent)
from agents.error_codes import INVALID_FORECAST, NO_SUBMIT, run_error, tool_error, tool_error_message
from agents.tools import check_tier, run_allowed, tools_for_tier

DEFAULT_MODEL = os.environ.get("TINYTREND_MODEL", "claude-opus-5-5")
DEFAULT_EFFORT = os.environ.get("TINYTREND_EFFORT", "medium")
MAX_TURNS = 12
TARGET_TOLERANCE_M = 0.6   # a prediction answers a target age if it is within this many months of it

SYSTEM_PROMPT = """You are a pediatric growth forecasting assistant.
You receive one child's sex and past measurements (age in months, height in cm, weight in kg) and must forecast
height and weight at the requested future ages.

Background you can rely on: healthy children usually track along their own centile line; growth velocity changes
with age (fast in infancy, slower in childhood, a pubertal spurt around 10-14 years for girls and 12-16 for boys).
Under 24 months the WHO standard applies (recumbent length), from 24 months the CDC 2000 reference applies.

Use the calculation tools if any are provided; never guess a number a tool can compute exactly.
When you are done, call `submit_forecast` exactly once with one entry per requested target age.
Do not stop without calling `submit_forecast`."""


@dataclass
class AgentResult:
    valid: bool
    predictions: list[dict] = field(default_factory=list)
    explanation: str | None = None
    error: str | None = None
    tool_calls: list[dict] = field(default_factory=list)
    turns: int = 0
    nudged: bool = False
    served_model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)   # strategy-specific details (e.g. clipped percentile changes)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def format_user_prompt(sex: str, records: list[dict], target_ages: list[float], language: str = "English") -> str:
    lines = ["age_months | height_cm | weight_kg"]
    for r in sorted(records, key=lambda r: r["age_months"]):
        h = "" if r.get("height_cm") in (None, "") else f"{r['height_cm']:.1f}"
        w = "" if r.get("weight_kg") in (None, "") else f"{r['weight_kg']:.2f}"
        lines.append(f"{r['age_months']:.1f} | {h} | {w}")
    targets = ", ".join(f"{t:.1f}" for t in target_ages)
    return (f"Sex: {sex}\nMeasurement history (blank = not measured):\n" + "\n".join(lines) +
            f"\n\nForecast height_cm and weight_kg at these ages (months): {targets}.\n"
            f"Write the explanation in {language}.")


def match_target(preds: list, t: float) -> dict | None:
    """The first prediction for target age `t` (within TARGET_TOLERANCE_M months), or None."""
    return next((p for p in preds if isinstance(p, dict) and isinstance(p.get("target_age_months"), (int, float))
                 and abs(p["target_age_months"] - t) <= TARGET_TOLERANCE_M), None)


def _validate(inp: dict, target_ages: list[float]) -> tuple[list[dict] | None, str | None]:
    preds = inp.get("predictions")
    if not isinstance(preds, list) or not preds:
        return None, "no predictions"
    out = []
    for t in target_ages:
        match = match_target(preds, t)
        if match is None:
            return None, f"missing target age {t}"
        p = dict(match)
        h, w = p.get("height_cm"), p.get("weight_kg")
        if not isinstance(h, (int, float)) or not (30 <= h <= 230):
            return None, f"implausible height {h!r} at {t}"
        if not isinstance(w, (int, float)) or not (1 <= w <= 250):
            return None, f"implausible weight {w!r} at {t}"
        p["target_age_months"] = t
        out.append(p)
    return out, None


class ToolAgent:
    """What every agent run on the shared loop does the same way: start the conversation, execute the calculation
    tools the model was offered (`run_allowed`), remind it once when it stops without calling `submit_name` (a second
    time ends the run with `no_submit_code`), and record turns, tokens, tool calls and time on the result.
    Subclasses set the prompt, the tools and `submit_name`, and pass `_run()` the function that checks a submission."""

    system_prompt: str
    submit_name: str
    nudge = "Please call {submit} now with your forecast."
    no_submit_code = NO_SUBMIT
    max_turns = MAX_TURNS

    def __init__(self, backend: Backend, tools: list[dict]):
        self.backend, self.tools = backend, tools

    @property
    def model(self) -> str:
        return self.backend.model

    def call_tool(self, name: str, args: dict) -> tuple[str, bool]:
        return run_allowed(name, args, [t["name"] for t in self.tools if t["name"] != self.submit_name])

    def _run(self, prompt: str, res, on_submit):
        """Run the loop for one question. `on_submit(turn, submits)` gets the turn's calls of `submit_name`, records
        the outcome on `res` and returns None (done) or the replies to send back. Returns `res`."""
        t0 = time.time()
        conv = self.backend.start(self.system_prompt, self.tools, [{"role": "user", "content": prompt}])

        def handle(turn: Turn):
            submits = [c for c in turn.calls if c.name == self.submit_name]
            if submits:
                return on_submit(turn, submits)
            if not turn.calls:
                if res.nudged:
                    res.error = run_error(self.no_submit_code)
                    return None
                res.nudged = True
                return self.nudge.format(submit=self.submit_name)
            results = []
            for c in turn.calls:
                text, is_err = self.call_tool(c.name, c.args)
                res.tool_calls.append({"name": c.name, "input": c.args,
                                       "error": tool_error_message(text) if is_err else None})
                results.append((text, is_err))
            return results

        out = run_tool_loop(self.backend, conv, handle, self.max_turns)
        res.turns, res.served_model = out.turns, out.served_model
        res.input_tokens, res.output_tokens = out.input_tokens, out.output_tokens
        res.error = out.run_error() or res.error   # res.error: set by handle() (invalid answer, no submit)
        if res.error:
            res.valid = False
        res.seconds = round(time.time() - t0, 2)
        return res


class ForecastAgent(ToolAgent):
    """The forecast agent, identical on every provider: only `backend` differs.

    `AgentResult.error` is a run error (see error_codes.py).

    Loop rules (ToolAgent): tool calls are executed (only the tier's tools) and their results sent back; a
    `submit_forecast` call is checked by `_validate()` and ends the loop; a turn with no tool call gets one reminder,
    a second one is invalid; at most MAX_TURNS model calls.

    The hooks below (system_prompt, user_prompt, parse_submit, the tool list) are what strategies.py overrides; the
    tier agent uses them unchanged."""

    system_prompt = SYSTEM_PROMPT
    submit_name = "submit_forecast"
    max_resubmits = 0   # frozen tiers: an invalid submission ends the run. A strategy may allow fixing it once.

    def __init__(self, backend: Backend, tier: int):
        check_tier(tier)
        super().__init__(backend, tools_for_tier(tier))
        self.tier = tier

    def user_prompt(self, sex: str, records: list[dict], target_ages: list[float], language: str) -> str:
        return format_user_prompt(sex, records, target_ages, language)

    def parse_submit(self, args: dict, sex: str, records: list[dict], target_ages: list[float],
                     res: AgentResult) -> tuple[list[dict] | None, str | None]:
        return _validate(args, target_ages)

    def forecast(self, sex: str, records: list[dict], target_ages: list[float], language: str = "English") -> AgentResult:
        res = AgentResult(valid=False)

        def on_submit(turn: Turn, submits):
            submit = submits[0]
            preds, err = self.parse_submit(submit.args, sex, records, target_ages, res)
            if err and res.extra.get("resubmits", 0) < self.max_resubmits:
                res.extra["resubmits"] = res.extra.get("resubmits", 0) + 1
                res.extra.setdefault("resubmit_errors", []).append(err)
                return [tool_error(f"invalid forecast: {err}. Fix it and call {self.submit_name} again, with one "
                                   f"entry for every requested target age.") if c is submit
                        else tool_error(f"not run: call {self.submit_name} again with the corrected forecast")
                        for c in turn.calls]
            if err:
                res.error = run_error(INVALID_FORECAST, err)
            else:
                res.valid, res.predictions, res.explanation = True, preds, submit.args.get("explanation")
            return None

        return self._run(self.user_prompt(sex, records, target_ages, language), res, on_submit)


# ---------------------------------------------------------------- one class per provider (constructors only)
class GrowthAgent(ForecastAgent):
    """Claude through the Anthropic API. use_fallbacks=True turns on the server-side refusal fallback (app only; off
    in the evaluation so every scored answer comes from the model under test). thinking=False: no extended thinking
    (faster; used in the app)."""

    def __init__(self, tier: int = 2, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT,
                 use_fallbacks: bool = False, client=None, thinking: bool = True):
        check_tier(tier)   # before a client is created
        backend = AnthropicBackend(client or anthropic.Anthropic(max_retries=4), model, max_tokens=16000,
                                   effort=effort, thinking=thinking, fallbacks=use_fallbacks)
        super().__init__(backend, tier)


class OllamaGrowthAgent(ForecastAgent):
    """A local model through Ollama's /api/chat."""

    def __init__(self, tier: int = 2, model: str | None = None, host: str | None = None, http=None, **_ignored):
        check_tier(tier)   # before a client is created
        super().__init__(OllamaBackend(model=model, host=host, http=http), tier)


class GeminiGrowthAgent(ForecastAgent):
    """Gemini through the google-genai SDK (see GeminiBackend for rate limiting, retries and model fallback)."""

    def __init__(self, tier: int = 2, model: str | None = None, client=None, limiter: RateLimiter | None = None,
                 retries: int = GEMINI_RETRIES, sleep=time.sleep, thinking: bool = True, **_ignored):
        check_tier(tier)   # before a client is created
        super().__init__(GeminiBackend(model=model, client=client, limiter=limiter, retries=retries, sleep=sleep,
                                       thinking=thinking), tier)

    @property
    def config(self):
        """The request config this agent sends (system prompt, tools, current thinking setting)."""
        return self.backend.config_for(self.system_prompt, self.backend.declarations(self.tools))


# ---------------------------------------------------------------- provider selection
PROVIDERS = ("anthropic", "gemini", "ollama")


def _has_anthropic_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def _has_gemini_key() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def provider() -> str:
    """TINYTREND_PROVIDER = 'anthropic' | 'gemini' | 'ollama'. If unset: the first provider with a key
    (Anthropic, then Gemini), otherwise Ollama."""
    p = os.environ.get("TINYTREND_PROVIDER", "").lower()
    if p in PROVIDERS:
        return p
    if _has_anthropic_key():
        return "anthropic"
    if _has_gemini_key():
        return "gemini"
    return "ollama"


def has_credentials() -> bool:
    """True when the selected provider can be called (API key set, or Ollama server reachable)."""
    p = provider()
    if p == "ollama":
        return ollama_available()
    return _has_gemini_key() if p == "gemini" else _has_anthropic_key()


def current_model() -> str:
    g = os.environ.get("TINYTREND_GEMINI_MODEL", GEMINI_MODEL)
    return {"anthropic": DEFAULT_MODEL,
            "gemini": _resolved_gemini_model.get(g, g),
            "ollama": os.environ.get("TINYTREND_OLLAMA_MODEL", OLLAMA_MODEL)}[provider()]


def env_flag(name: str, default: bool) -> bool:
    v = os.environ.get(name, "").strip().lower()
    return default if not v else v in ("1", "on", "true", "yes")


def make_agent(tier: int = 2, use_fallbacks: bool = False, thinking: bool = True) -> ForecastAgent:
    """thinking=False: no extended thinking (Claude) / thinking switched off or minimal (Gemini). Ollama models
    are used as they are."""
    p = provider()
    if p == "ollama":
        return OllamaGrowthAgent(tier=tier)
    if p == "gemini":
        return GeminiGrowthAgent(tier=tier, thinking=thinking)
    return GrowthAgent(tier=tier, use_fallbacks=use_fallbacks, thinking=thinking)


if __name__ == "__main__" and "--list-models" in __import__("sys").argv:  # Gemini models this key can use
    _names = list_gemini_models(gemini_client())
    print("\n".join(sorted(_names)))
    print("\nsuggested TINYTREND_GEMINI_MODEL:", pick_gemini_model(_names))
    raise SystemExit
if __name__ == "__main__":  # quick manual check
    demo = [{"age_months": 36, "height_cm": 96.0, "weight_kg": 14.5},
            {"age_months": 48, "height_cm": 103.5, "weight_kg": 16.4}]
    r = make_agent(tier=2).forecast("female", demo, [54, 60])
    print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2, default=str))
