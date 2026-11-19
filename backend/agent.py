"""LLM growth-forecast agent: Claude (Anthropic), Gemini (Google) or a local Ollama model.

The agent is written once (`ForecastAgent`) and runs on any provider backend from providers.py, through the shared
`run_tool_loop()`. The same agent runs at every ablation tier. Only the tool list changes:
model, system prompt, user prompt format, loop rules and output channel (`submit_forecast`) stay fixed.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import anthropic

# Some of these are only re-exported: app.py, the notebook and the tests import them from `agent`.
from providers import (GEMINI_API_VERSION, GEMINI_MODEL, GEMINI_RETRIES, OLLAMA_HOST, OLLAMA_MODEL,  # noqa: F401
                       AnthropicBackend, Backend, GeminiBackend, OllamaBackend, RateLimiter, Turn, _GEMINI_LIMITER,
                       _Http, _resolved_gemini_model, gemini_client, gemini_thinking_off_options, list_gemini_models,
                       load_dotenv, ollama_available, pick_gemini_model, run_tool_loop)
from error_codes import INVALID_FORECAST, NO_SUBMIT, STOP_CODES, TOO_MANY_TURNS, run_error, tool_error_message
from tools import check_tier, run_tool, tools_for_tier

DEFAULT_MODEL = os.environ.get("TINYTREND_MODEL", "claude-opus-5-5")
DEFAULT_EFFORT = os.environ.get("TINYTREND_EFFORT", "medium")
MAX_TURNS = 12
NUDGE = "Please call submit_forecast now with your forecast."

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


def _validate(inp: dict, target_ages: list[float]) -> tuple[list[dict] | None, str | None]:
    preds = inp.get("predictions")
    if not isinstance(preds, list) or not preds:
        return None, "no predictions"
    out = []
    for t in target_ages:
        match = [p for p in preds if isinstance(p, dict) and isinstance(p.get("target_age_months"), (int, float))
                 and abs(p["target_age_months"] - t) <= 0.6]
        if not match:
            return None, f"missing target age {t}"
        p = dict(match[0])
        h, w = p.get("height_cm"), p.get("weight_kg")
        if not isinstance(h, (int, float)) or not (30 <= h <= 230):
            return None, f"implausible height {h!r} at {t}"
        if not isinstance(w, (int, float)) or not (1 <= w <= 250):
            return None, f"implausible weight {w!r} at {t}"
        p["target_age_months"] = t
        out.append(p)
    return out, None


class ForecastAgent:
    """The forecast agent, identical on every provider: only `backend` differs.

    `AgentResult.error` is a run error (see error_codes.py).

    Loop rules: tool calls are executed (only the tier's tools) and their results sent back; a `submit_forecast`
    call is checked by `_validate()` and ends the loop; a turn with no tool call gets one reminder, a second one is
    invalid; at most MAX_TURNS model calls."""

    def __init__(self, backend: Backend, tier: int):
        check_tier(tier)
        self.backend, self.tier = backend, tier
        self.tools = tools_for_tier(tier)

    @property
    def model(self) -> str:
        return self.backend.model

    def forecast(self, sex: str, records: list[dict], target_ages: list[float], language: str = "English") -> AgentResult:
        t0 = time.time()
        res = AgentResult(valid=False)
        conv = self.backend.start(SYSTEM_PROMPT, self.tools,
                                  [{"role": "user", "content": format_user_prompt(sex, records, target_ages, language)}])

        def handle(turn: Turn):
            submit = next((c for c in turn.calls if c.name == "submit_forecast"), None)
            if submit is not None:
                preds, err = _validate(submit.args, target_ages)
                if err:
                    res.error = run_error(INVALID_FORECAST, err)
                else:
                    res.valid, res.predictions, res.explanation = True, preds, submit.args.get("explanation")
                return None
            if not turn.calls:
                if res.nudged:
                    res.error = run_error(NO_SUBMIT)
                    return None
                res.nudged = True
                return NUDGE
            results = []
            for c in turn.calls:
                text, is_err = run_tool(c.name, c.args, self.tier)
                res.tool_calls.append({"name": c.name, "input": c.args,
                                       "error": tool_error_message(text) if is_err else None})
                results.append((text, is_err))
            return results

        out = run_tool_loop(self.backend, conv, handle, MAX_TURNS)
        res.turns, res.served_model = out.turns, out.served_model
        res.input_tokens, res.output_tokens = out.input_tokens, out.output_tokens
        if out.error:
            res.error = out.error
        elif out.stop:
            res.error = run_error(STOP_CODES[out.stop], out.stop_detail)
        elif out.too_many_turns:
            res.error = run_error(TOO_MANY_TURNS)
        res.seconds = round(time.time() - t0, 2)
        return res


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
        return self.backend.config_for(SYSTEM_PROMPT, self.backend.declarations(self.tools))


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
