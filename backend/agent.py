"""LLM growth-forecast agent: Claude (Anthropic), Gemini (Google) or a local Ollama model; manual tool-use loop.

The same agent runs at every ablation tier. Only the tool list changes:
model, system prompt, user prompt format, and output channel (`submit_forecast`) stay fixed.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

from pathlib import Path

import anthropic

from tools import TIERS, run_tool, tools_for_tier


def load_dotenv(path: Path = Path(__file__).resolve().parents[1] / ".env") -> None:
    """Read KEY=value lines from the repo's .env file (gitignored). Variables already set in the shell win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


load_dotenv()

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
                 use_fallbacks: bool = False, client=None, thinking: bool = True):
        if tier not in TIERS:
            raise ValueError(f"tier must be one of {list(TIERS)}")
        self.tier, self.model, self.effort, self.use_fallbacks = tier, model, effort, use_fallbacks
        self.thinking = thinking   # False: no extended thinking (faster; used in the app)
        self.client = client or anthropic.Anthropic(max_retries=4)
        self.tools = tools_for_tier(tier)

    def _create(self, messages: list[dict]):
        kwargs = dict(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=self.tools,
            messages=messages,
            output_config={"effort": self.effort},
        )
        if self.thinking:
            kwargs["thinking"] = {"type": "adaptive"}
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


# ---------------------------------------------------------------- Gemini backend (Google AI Studio key)
GEMINI_MODEL = os.environ.get("TINYTREND_GEMINI_MODEL", "gemini-flash-latest")
# Free-tier keys allow only a few requests per minute. At most GEMINI_RPM requests go out per minute, and a
# 429 / 5xx answer is retried with back-off (the server's suggested retry delay is used when it gives one).
GEMINI_RPM = float(os.environ.get("TINYTREND_GEMINI_RPM", "8"))
GEMINI_RETRIES = int(os.environ.get("TINYTREND_GEMINI_RETRIES", "6"))
RETRYABLE_CODES = {429, 500, 502, 503, 504}


class RateLimiter:
    """Thread-safe: at most `rpm` calls in any 60 s window across all threads (rpm <= 0 disables it).

    Calls go out at once while the window has room, so a short exchange (e.g. a chat message: 2-3 calls) is not
    spaced out. `wait(priority=True)` is for interactive requests: normal calls leave `reserve` slots of the window
    free for them (the app sets 2; the evaluation keeps 0), so a chat reply does not queue behind forecasts."""

    def __init__(self, rpm: float, clock=time.monotonic, sleep=time.sleep, reserve: int = 0):
        import threading
        from collections import deque
        self.rpm = int(rpm) if rpm > 0 else 0
        self.set_reserve(reserve)
        self.clock, self.sleep, self.lock, self.calls = clock, sleep, threading.Lock(), deque()

    def set_reserve(self, n: int) -> None:
        self.reserve = min(n, max(self.rpm - 1, 0))

    def wait(self, priority: bool = False) -> None:
        if not self.rpm:
            return
        cap = self.rpm if priority else self.rpm - self.reserve
        while True:
            with self.lock:
                now = self.clock()
                while self.calls and self.calls[0] <= now - 60:
                    self.calls.popleft()
                if len(self.calls) < cap:
                    self.calls.append(now)
                    return
                delay = self.calls[len(self.calls) - cap] + 60 - now   # until enough old calls leave the window
            self.sleep(max(delay, 0.05))


def _retry_delay(e, attempt: int) -> float:
    """Server hint (RetryInfo.retryDelay, e.g. '37s') if present, else exponential back-off capped at 120 s."""
    try:
        for d in (e.details or {}).get("error", {}).get("details", []):
            if str(d.get("@type", "")).endswith("RetryInfo") and d.get("retryDelay"):
                return float(str(d["retryDelay"]).rstrip("s")) + 1
    except Exception:
        pass
    return min(120.0, 5.0 * 2 ** attempt)


_GEMINI_LIMITER = RateLimiter(GEMINI_RPM)
GEMINI_API_VERSION = os.environ.get("TINYTREND_GEMINI_API_VERSION", "v1beta")  # function calling + model aliases
_resolved_gemini_model: dict[str, str] = {}   # requested name -> available model, filled after a 404


def pick_gemini_model(names: list[str]) -> str | None:
    """Choose a default from the models a key can use: newest stable 'flash' model, else any 'flash', else first."""
    names = [n.removeprefix("models/") for n in names]
    bad = ("lite", "image", "tts", "audio", "live", "embedding", "thinking", "exp", "learnlm", "gemma", "robotics")
    ok = [n for n in names if n.startswith("gemini") and not any(b in n for b in bad)]

    def version(n):
        m = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
        return float(m.group(1)) if m else 0.0
    for pool in ([n for n in ok if "flash" in n and "preview" not in n], [n for n in ok if "flash" in n], ok, names):
        if pool:
            return sorted(pool, key=lambda n: (version(n), "latest" not in n, -len(n)))[-1]
    return None


def list_gemini_models(client) -> list[str]:
    """Model names this key can call with generateContent."""
    out = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if not actions or "generateContent" in actions:
            out.append(m.name.removeprefix("models/"))
    return out


def gemini_thinking_off_options(types, model: str) -> list:
    """Ways to switch thinking off (or as low as the model allows), tried in order: Gemini 3 takes a
    thinking_level, 2.x a thinking_budget; a model that refuses all of them runs with its default (None)."""
    budget0 = types.ThinkingConfig(thinking_budget=0)
    levels = [types.ThinkingConfig(thinking_level=lv) for lv in ("minimal", "low")]
    first = [budget0, *levels] if re.search(r"gemini-[12]\.", model) else [*levels, budget0]
    return first + [None]


class GeminiGrowthAgent:
    """Same prompts, tools, tiers, output channel and validation as GrowthAgent, through the google-genai SDK.
    thinking=False asks the model not to think (faster; used in the app). The evaluation keeps the default."""

    priority = False   # True: interactive request, may use the rate limiter's reserved slots

    def __init__(self, tier: int = 2, model: str | None = None, client=None, limiter: RateLimiter | None = None,
                 retries: int = GEMINI_RETRIES, sleep=time.sleep, thinking: bool = True, **_ignored):
        if tier not in TIERS:
            raise ValueError(f"tier must be one of {list(TIERS)}")
        self.limiter = limiter or _GEMINI_LIMITER
        self.retries, self.sleep = retries, sleep
        from google import genai
        from google.genai import types
        self.types = types
        self.tier = tier
        self.model = model or os.environ.get("TINYTREND_GEMINI_MODEL", GEMINI_MODEL)
        self.client = client or genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
                                             http_options=types.HttpOptions(api_version=GEMINI_API_VERSION))
        self.model = _resolved_gemini_model.get(self.model, self.model)
        decls = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                           parameters_json_schema=t["input_schema"]) for t in tools_for_tier(tier)]
        self._think = [] if thinking else gemini_thinking_off_options(types, self.model)
        self.config = self._with_thinking(types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(function_declarations=decls)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        ))

    def _with_thinking(self, config):
        if self._think and self._think[0] is not None:
            return config.model_copy(update={"thinking_config": self._think[0]})
        return config.model_copy(update={"thinking_config": None}) if self._think else config

    def _generate(self, contents):
        from google.genai import errors
        for attempt in range(self.retries + 1):
            self.limiter.wait(priority=self.priority)
            try:
                return self.client.models.generate_content(model=self.model, contents=contents, config=self.config)
            except errors.APIError as e:
                if getattr(e, "code", None) == 404 and self._switch_model():
                    continue
                if (getattr(e, "code", None) == 400 and len(self._think) > 1
                        and "think" in str(getattr(e, "message", e)).lower()):
                    self._think.pop(0)   # this model does not accept that thinking setting: try the next one
                    self.config = self._with_thinking(self.config)
                    continue
                if getattr(e, "code", None) not in RETRYABLE_CODES or attempt == self.retries:
                    raise
                self.sleep(_retry_delay(e, attempt))

    def _switch_model(self) -> bool:
        """The configured model does not exist for this key: switch once to an available one."""
        if self.model in _resolved_gemini_model.values():
            return False
        try:
            new = pick_gemini_model(list_gemini_models(self.client))
        except Exception:
            return False
        if not new or new == self.model:
            return False
        print(f"Gemini model '{self.model}' is not available for this key; using '{new}' instead "
              f"(set TINYTREND_GEMINI_MODEL to choose; `python agent.py --list-models` lists the options)", flush=True)
        _resolved_gemini_model[self.model] = new
        self.model = new
        return True

    def forecast(self, sex: str, records: list[dict], target_ages: list[float], language: str = "English") -> AgentResult:
        from google.genai import errors
        T = self.types
        t0 = time.time()
        res = AgentResult(valid=False, served_model=self.model)
        contents = [T.Content(role="user", parts=[T.Part.from_text(text=format_user_prompt(sex, records, target_ages, language))])]
        try:
            for _ in range(MAX_TURNS):
                resp = self._generate(contents)
                res.turns += 1
                res.served_model = getattr(resp, "model_version", None) or self.model
                um = getattr(resp, "usage_metadata", None)
                if um is not None:
                    res.input_tokens += getattr(um, "prompt_token_count", 0) or 0
                    res.output_tokens += (getattr(um, "candidates_token_count", 0) or 0) + (getattr(um, "thoughts_token_count", 0) or 0)
                if not resp.candidates or resp.candidates[0].content is None:
                    res.error = f"no answer from the model ({getattr(resp, 'prompt_feedback', None)})"
                    break
                contents.append(resp.candidates[0].content)  # keep the model turn unchanged (thought signatures)
                calls = resp.function_calls or []
                submit = next((c for c in calls if c.name == "submit_forecast"), None)
                if submit is not None:
                    args = dict(submit.args or {})
                    preds, err = _validate(args, target_ages)
                    if err:
                        res.error = f"invalid forecast: {err}"
                    else:
                        res.valid, res.predictions, res.explanation = True, preds, args.get("explanation")
                    break
                if not calls:
                    if res.nudged:
                        res.error = "no submit_forecast call"
                        break
                    res.nudged = True
                    contents.append(T.Content(role="user", parts=[T.Part.from_text(
                        text="Please call submit_forecast now with your forecast.")]))
                    continue
                parts = []
                for c in calls:
                    args = dict(c.args or {})
                    text, is_err = run_tool(c.name, args, self.tier)
                    res.tool_calls.append({"name": c.name, "input": args, "error": text if is_err else None})
                    parts.append(T.Part.from_function_response(name=c.name, response=json.loads(text)))
                contents.append(T.Content(role="user", parts=parts))
            else:
                res.error = "too many turns"
        except errors.APIError as e:
            res.error = f"api error {getattr(e, 'code', '')}: {getattr(e, 'message', e)}"
        except OSError as e:
            res.error = f"connection error: {e}"
        res.seconds = round(time.time() - t0, 2)
        return res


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


def make_agent(tier: int = 2, use_fallbacks: bool = False, thinking: bool = True):
    """thinking=False: no extended thinking (Claude) / thinking switched off or minimal (Gemini). Ollama models
    are used as they are."""
    p = provider()
    if p == "ollama":
        return OllamaGrowthAgent(tier=tier)
    if p == "gemini":
        return GeminiGrowthAgent(tier=tier, thinking=thinking)
    return GrowthAgent(tier=tier, use_fallbacks=use_fallbacks, thinking=thinking)


if __name__ == "__main__" and "--list-models" in __import__("sys").argv:  # Gemini models this key can use
    from google import genai
    from google.genai import types as _t
    _c = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
                      http_options=_t.HttpOptions(api_version=GEMINI_API_VERSION))
    _names = list_gemini_models(_c)
    print("\n".join(sorted(_names)))
    print("\nsuggested TINYTREND_GEMINI_MODEL:", pick_gemini_model(_names))
    raise SystemExit
if __name__ == "__main__":  # quick manual check
    demo = [{"age_months": 36, "height_cm": 96.0, "weight_kg": 14.5},
            {"age_months": 48, "height_cm": 103.5, "weight_kg": 16.4}]
    r = make_agent(tier=2).forecast("female", demo, [54, 60])
    print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2, default=str))
