"""LLM growth-forecast agent (Claude by default, local Ollama models optional; manual tool-use loop).

The same agent runs at every ablation tier. Only the tool list changes:
model, system prompt, user prompt format, and output channel (`submit_forecast`) stay fixed.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import anthropic

from tools import TIERS, run_tool, tools_for_tier

DEFAULT_MODEL = os.environ.get("TINYTREND_MODEL", "claude-opus-5-5")
DEFAULT_EFFORT = os.environ.get("TINYTREND_EFFORT", "medium")
MAX_TURNS = 12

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


class GrowthAgent:
    def __init__(self, tier: int = 2, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT,
                 use_fallbacks: bool = False, client=None):
        if tier not in TIERS:
            raise ValueError(f"tier must be one of {list(TIERS)}")
        self.tier, self.model, self.effort, self.use_fallbacks = tier, model, effort, use_fallbacks
        self.client = client or anthropic.Anthropic(max_retries=4)
        self.tools = tools_for_tier(tier)

    def _create(self, messages: list[dict]):
        kwargs = dict(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=self.tools,
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
        )
        if self.use_fallbacks:
            # Server-side refusal fallback: on a policy decline the API re-runs the request on another model.
            # Off in the evaluation so every scored answer comes from the model under test.
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"
        return self.client.beta.messages.create(**kwargs)

    def forecast(self, sex: str, records: list[dict], target_ages: list[float], language: str = "English") -> AgentResult:
        t0 = time.time()
        res = AgentResult(valid=False)
        messages: list[dict] = [{"role": "user", "content": format_user_prompt(sex, records, target_ages, language)}]
        try:
            for _ in range(MAX_TURNS):
                resp = self._create(messages)
                res.turns += 1
                res.served_model = getattr(resp, "model", None)
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    res.input_tokens += getattr(usage, "input_tokens", 0) or 0
                    res.output_tokens += getattr(usage, "output_tokens", 0) or 0
                if resp.stop_reason == "refusal":
                    res.error = "refusal"
                    break
                if resp.stop_reason == "max_tokens":
                    res.error = "max_tokens"
                    break
                # Keep the full assistant content (thinking blocks included) unchanged.
                messages.append({"role": "assistant", "content": resp.content})
                if resp.stop_reason == "pause_turn":
                    continue
                uses = [b for b in resp.content if b.type == "tool_use"]
                submit = next((b for b in uses if b.name == "submit_forecast"), None)
                if submit is not None:
                    preds, err = _validate(submit.input if isinstance(submit.input, dict) else {}, target_ages)
                    if err:
                        res.error = f"invalid forecast: {err}"
                    else:
                        res.valid, res.predictions = True, preds
                        res.explanation = submit.input.get("explanation")
                    break
                if not uses:
                    if res.nudged:
                        res.error = "no submit_forecast call"
                        break
                    res.nudged = True
                    messages.append({"role": "user", "content": "Please call submit_forecast now with your forecast."})
                    continue
                results = []
                for b in uses:
                    args = b.input if isinstance(b.input, dict) else {}
                    text, is_err = run_tool(b.name, args, self.tier)
                    res.tool_calls.append({"name": b.name, "input": args, "error": text if is_err else None})
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": text, "is_error": is_err})
                messages.append({"role": "user", "content": results})
            else:
                res.error = "too many turns"
        except anthropic.APIStatusError as e:
            res.error = f"api error {e.status_code}: {getattr(e, 'message', e)}"
        except anthropic.APIConnectionError as e:
            res.error = f"connection error: {e}"
        res.seconds = round(time.time() - t0, 2)
        return res


# ---------------------------------------------------------------- Ollama backend (free, local)
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("TINYTREND_OLLAMA_MODEL", "qwen2.5:7b")


class _Http:
    """Minimal JSON-over-HTTP client on the standard library (no extra dependency)."""

    class _R:
        def __init__(self, status, body):
            self.status_code, self._body = status, body

        def raise_for_status(self):
            if self.status_code >= 400:
                raise OSError(f"HTTP {self.status_code}: {self._body[:200]}")

        def json(self):
            return json.loads(self._body)

    def __init__(self, timeout: float = 600):
        self.timeout = timeout

    def _do(self, req):
        import urllib.error
        import urllib.request
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return self._R(r.status, r.read().decode())
        except urllib.error.HTTPError as e:
            return self._R(e.code, e.read().decode(errors="replace"))

    def post(self, url: str, json: dict):
        import json as js
        import urllib.request
        return self._do(urllib.request.Request(url, data=js.dumps(json).encode(),
                                               headers={"Content-Type": "application/json"}, method="POST"))

    def get(self, url: str):
        import urllib.request
        return self._do(urllib.request.Request(url, method="GET"))


class OllamaGrowthAgent:
    """Same prompts, tools, tiers, output channel and validation as GrowthAgent, through Ollama's /api/chat."""

    def __init__(self, tier: int = 2, model: str | None = None, host: str | None = None, http=None, **_ignored):
        if tier not in TIERS:
            raise ValueError(f"tier must be one of {list(TIERS)}")
        self.tier = tier
        self.model = model or os.environ.get("TINYTREND_OLLAMA_MODEL", OLLAMA_MODEL)
        self.host = (host or os.environ.get("OLLAMA_HOST", OLLAMA_HOST)).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.http = http or _Http(timeout=600)
        self.tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                         "parameters": t["input_schema"]}} for t in tools_for_tier(tier)]

    def forecast(self, sex: str, records: list[dict], target_ages: list[float], language: str = "English") -> AgentResult:
        t0 = time.time()
        res = AgentResult(valid=False, served_model=self.model)
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": format_user_prompt(sex, records, target_ages, language)}]
        try:
            for _ in range(MAX_TURNS):
                r = self.http.post(f"{self.host}/api/chat", json={
                    "model": self.model, "messages": messages, "tools": self.tools, "stream": False,
                    "options": {"num_ctx": 16384}})
                r.raise_for_status()
                data = r.json()
                res.turns += 1
                res.input_tokens += data.get("prompt_eval_count", 0) or 0
                res.output_tokens += data.get("eval_count", 0) or 0
                msg = data.get("message") or {}
                messages.append(msg)
                calls = []
                for c in msg.get("tool_calls") or []:
                    fn = c.get("function") or {}
                    args = fn.get("arguments") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    calls.append((fn.get("name"), args if isinstance(args, dict) else {}))
                submit = next((a for n, a in calls if n == "submit_forecast"), None)
                if submit is not None:
                    preds, err = _validate(submit, target_ages)
                    if err:
                        res.error = f"invalid forecast: {err}"
                    else:
                        res.valid, res.predictions, res.explanation = True, preds, submit.get("explanation")
                    break
                if not calls:
                    if res.nudged:
                        res.error = "no submit_forecast call"
                        break
                    res.nudged = True
                    messages.append({"role": "user", "content": "Please call submit_forecast now with your forecast."})
                    continue
                for name, args in calls:
                    text, is_err = run_tool(name, args, self.tier)
                    res.tool_calls.append({"name": name, "input": args, "error": text if is_err else None})
                    messages.append({"role": "tool", "tool_name": name, "content": text})
            else:
                res.error = "too many turns"
        except (OSError, ValueError) as e:  # connection problems, HTTP errors, bad JSON
            res.error = f"ollama error: {e}"
        res.seconds = round(time.time() - t0, 2)
        return res


def ollama_available(timeout: float = 1.5) -> bool:
    host = os.environ.get("OLLAMA_HOST", OLLAMA_HOST).rstrip("/")
    host = host if host.startswith("http") else "http://" + host
    try:
        return _Http(timeout=timeout).get(f"{host}/api/tags").status_code == 200
    except OSError:
        return False


# ---------------------------------------------------------------- provider selection
def provider() -> str:
    """TINYTREND_PROVIDER = 'anthropic' (default) or 'ollama'."""
    p = os.environ.get("TINYTREND_PROVIDER", "anthropic").lower()
    return p if p in ("anthropic", "ollama") else "anthropic"


def has_credentials() -> bool:
    """True when the selected provider can be called (API key set, or Ollama server reachable)."""
    if provider() == "ollama":
        return ollama_available()
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def current_model() -> str:
    if provider() == "ollama":
        return os.environ.get("TINYTREND_OLLAMA_MODEL", OLLAMA_MODEL)
    return DEFAULT_MODEL


def make_agent(tier: int = 2, use_fallbacks: bool = False):
    if provider() == "ollama":
        return OllamaGrowthAgent(tier=tier)
    return GrowthAgent(tier=tier, use_fallbacks=use_fallbacks)


if __name__ == "__main__":  # quick manual check
    demo = [{"age_months": 36, "height_cm": 96.0, "weight_kg": 14.5},
            {"age_months": 48, "height_cm": 103.5, "weight_kg": 16.4}]
    r = make_agent(tier=2).forecast("female", demo, [54, 60], "Chinese")
    print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2, default=str))
