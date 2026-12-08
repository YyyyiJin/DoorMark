"""Gemini through the google-genai SDK: rate limit, retries, model fallback and thinking settings."""
from __future__ import annotations

import json
import logging
import os
import re
import time

from agents.error_codes import API_ERROR, CONNECTION_ERROR, run_error

from .loop import Backend, Conversation, ToolCall, Turn

log = logging.getLogger(__name__)


GEMINI_MODEL = os.environ.get("TINYTREND_GEMINI_MODEL", "gemini-flash-latest")
# Free-tier keys allow only a few requests per minute. At most GEMINI_RPM requests go out per minute, and a
# 429 / 5xx answer is retried with back-off (the server's suggested retry delay is used when it gives one).
GEMINI_RPM = float(os.environ.get("TINYTREND_GEMINI_RPM", "8"))
GEMINI_RETRIES = int(os.environ.get("TINYTREND_GEMINI_RETRIES", "6"))
GEMINI_API_VERSION = os.environ.get("TINYTREND_GEMINI_API_VERSION", "v1beta")  # function calling + model aliases
RETRYABLE_CODES = {429, 500, 502, 503, 504}
# With fallback models (the chat): these answers move the request to the next model at once, without waiting.
# Quotas are per model, so another model often still has room after a 429; 404: not available for this key.
FALLBACK_CODES = {404, 429, 500, 502, 503, 504}
FALLBACK_COOL_S = 300   # a model that failed is tried last for this long, so the next replies start on a working one
_cooling: dict[str, float] = {}   # model -> time.monotonic() until which it is tried last
# Gemini 3 checks the thought signatures of earlier function calls; calls made by another model carry this
# documented placeholder instead.
_SKIP_SIGNATURE = b"skip_thought_signature_validator"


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


_GEMINI_LIMITER = RateLimiter(GEMINI_RPM)     # shared by every Gemini call in the process
_resolved_gemini_model: dict[str, str] = {}   # requested name -> available model, filled after a 404


def _httpx2_transport_errors() -> tuple:
    try:
        import httpx2
    except ImportError:
        return ()
    return (httpx2.TransportError,)


def _retry_delay(e, attempt: int) -> float:
    """Server hint (RetryInfo.retryDelay, e.g. '37s') if present, else exponential back-off capped at 120 s."""
    try:
        for d in (e.details or {}).get("error", {}).get("details", []):
            if str(d.get("@type", "")).endswith("RetryInfo") and d.get("retryDelay"):
                return float(str(d["retryDelay"]).rstrip("s")) + 1
    except (AttributeError, TypeError, ValueError):   # unexpected shape of the error details: use the back-off
        pass
    return min(120.0, 5.0 * 2 ** attempt)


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


def gemini_client(timeout_s: float | None = None):
    from google import genai
    from google.genai import types
    return genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
                        http_options=types.HttpOptions(api_version=GEMINI_API_VERSION,
                                                       timeout=int(timeout_s * 1000) if timeout_s else None))


def gemini_thinking_off_options(types, model: str) -> list:
    """Ways to switch thinking off (or as low as the model allows), tried in order: Gemini 3 takes a
    thinking_level, 2.x a thinking_budget; a model that refuses all of them runs with its default (None)."""
    budget0 = types.ThinkingConfig(thinking_budget=0)
    levels = [types.ThinkingConfig(thinking_level=lv) for lv in ("minimal", "low")]
    first = [budget0, *levels] if re.search(r"gemini-[12]\.", model) else [*levels, budget0]
    return first + [None]


class GeminiBackend(Backend):
    """google-genai SDK with automatic function calling off; shared rate limit, 429/5xx retries, a one-time switch
    to an available model on 404, and thinking-off settings tried in turn until the model accepts one.
    thinking=False asks the model not to think (faster; used in the app). The evaluation keeps the default.
    priority=True: interactive request, may use the rate limiter's reserved slots (the chat).
    fallbacks: models to move to when the current one is busy, out of quota, unavailable or too slow (the chat);
    `tried` lists each model that failed and why."""

    def __init__(self, model: str | None = None, client=None, limiter: RateLimiter | None = None,
                 retries: int = GEMINI_RETRIES, sleep=time.sleep, thinking: bool = True, priority: bool = False,
                 fallbacks: tuple[str, ...] = (), clock=time.monotonic):
        import httpx
        from google.genai import errors, types
        self.types, self._api_errors = types, errors
        # APIError: the API answered with an error. TransportError: no answer (network, timeout); the SDK does not
        # wrap these, and they are not OSError. The SDK sends with httpx2 instead of httpx when it is installed
        # (it comes with the requirements), and httpx2's errors are not httpx's: uncaught, a timeout was an HTTP 500.
        self._no_answer = (httpx.TransportError, *_httpx2_transport_errors(), OSError)
        self.errors = (errors.APIError, *self._no_answer)
        self.limiter = limiter or _GEMINI_LIMITER
        self.retries, self.sleep, self.priority, self.clock = retries, sleep, priority, clock
        self.client = client or gemini_client()
        requested = model or os.environ.get("TINYTREND_GEMINI_MODEL", GEMINI_MODEL)
        chain = list(dict.fromkeys([requested, *fallbacks]))
        now = clock()
        # models that failed recently go last, in their order
        self.chain = [m for m in chain if _cooling.get(m, 0) <= now] + [m for m in chain if _cooling.get(m, 0) > now]
        self.tried: list[tuple[str, str]] = []
        self.thinking = thinking
        self._use(_resolved_gemini_model.get(self.chain[0], self.chain[0]))

    def _use(self, model: str) -> None:
        self.model = model
        self._think = [] if self.thinking else gemini_thinking_off_options(self.types, model)

    def _fall_back(self, conv: Conversation, reason: str) -> bool:
        """Move to the next fallback model; False when there is none left."""
        done = {m for m, _ in self.tried}
        if self.model not in done:   # the last model can fail again later in the same reply
            self.tried.append((self.model, reason))
            done.add(self.model)
        _cooling[self.model] = self.clock() + FALLBACK_COOL_S
        nxt = next((m for m in self.chain if m not in done), None)
        log.warning("Gemini model %s failed (%s); %s", self.model, reason,
                    f"trying {nxt}" if nxt else "no other model left to try")
        if nxt is None:
            return False
        for c in conv.messages:   # the earlier calls' signatures belong to the previous model
            for p in getattr(c, "parts", None) or []:
                if getattr(p, "function_call", None) is not None and getattr(p, "thought_signature", None):
                    p.thought_signature = _SKIP_SIGNATURE
        self._use(nxt)
        return True

    def declarations(self, tools: list[dict]) -> list:
        T = self.types
        return [T.FunctionDeclaration(name=t["name"], description=t["description"],
                                      parameters_json_schema=t["input_schema"]) for t in tools]

    def config_for(self, system: str, decls: list):
        T = self.types
        config = T.GenerateContentConfig(system_instruction=system,
                                         tools=[T.Tool(function_declarations=decls)] if decls else None,   # none: text only
                                         automatic_function_calling=T.AutomaticFunctionCallingConfig(disable=True))
        if self._think:
            config = config.model_copy(update={"thinking_config": self._think[0]})   # None: the model's default
        return config

    def _generate(self, conv: Conversation):
        # Each step below ends: fallback models, thinking settings and the 404 switch are finite, and only the
        # waits count against `retries` (once every fallback model has failed, the error is raised).
        fallback = len(self.chain) > 1
        attempt = 0
        while True:
            self.limiter.wait(priority=self.priority)
            try:
                return self.client.models.generate_content(model=self.model, contents=conv.messages,
                                                           config=self.config_for(conv.system, conv.tools))
            except self._api_errors.APIError as e:
                code = getattr(e, "code", None)
                if code == 400 and len(self._think) > 1 and "think" in str(getattr(e, "message", e)).lower():
                    self._think.pop(0)   # this model does not accept that thinking setting: try the next one
                    continue
                if fallback:
                    if code in FALLBACK_CODES and self._fall_back(conv, f"HTTP {code}"):
                        continue
                    raise
                if code == 404 and self._switch_model():
                    continue
                if code not in RETRYABLE_CODES or attempt >= self.retries:
                    raise
                self.sleep(_retry_delay(e, attempt))
                attempt += 1
            except self._no_answer as e:
                if fallback and self._fall_back(conv, "timeout" if "timeout" in type(e).__name__.lower() else "no answer"):
                    continue
                raise

    def _switch_model(self) -> bool:
        """The configured model does not exist for this key: switch once to an available one."""
        if self.model in _resolved_gemini_model.values():
            return False
        try:
            new = pick_gemini_model(list_gemini_models(self.client))
        except self.errors:   # cannot list the models either: keep the 404, which is reported as an api error
            return False
        if not new or new == self.model:
            return False
        print(f"Gemini model '{self.model}' is not available for this key; using '{new}' instead "
              f"(set TINYTREND_GEMINI_MODEL to choose; `python -m agents.agent --list-models` lists the options)", flush=True)
        _resolved_gemini_model[self.model] = new
        self.model = new
        return True

    def start(self, system, tools, history):
        T = self.types
        contents = [T.Content(role="model" if m["role"] == "assistant" else "user",
                              parts=[T.Part.from_text(text=m["content"])]) for m in history]
        return Conversation(system, self.declarations(tools), contents)

    def send(self, conv):
        resp = self._generate(conv)
        um = getattr(resp, "usage_metadata", None)
        turn = Turn(served_model=getattr(resp, "model_version", None) or self.model,
                    input_tokens=getattr(um, "prompt_token_count", 0) or 0,
                    output_tokens=(getattr(um, "candidates_token_count", 0) or 0)
                    + (getattr(um, "thoughts_token_count", 0) or 0))
        if not resp.candidates or resp.candidates[0].content is None:
            feedback = getattr(resp, "prompt_feedback", None)
            turn.stop, turn.stop_detail = "no_answer", (str(feedback) if feedback is not None else None)
            return turn
        content = resp.candidates[0].content
        conv.messages.append(content)   # keep the model turn unchanged (thought signatures)
        turn.calls = [ToolCall(c.name, dict(c.args or {})) for c in resp.function_calls or []]
        turn.text = "".join(p.text or "" for p in content.parts or [] if not getattr(p, "thought", False))
        return turn

    def add_tool_results(self, conv, calls, results):
        T = self.types
        parts = []
        for c, (text, _) in zip(calls, results):
            data = json.loads(text)
            parts.append(T.Part.from_function_response(name=c.name,
                                                       response=data if isinstance(data, dict) else {"result": data}))
        conv.messages.append(T.Content(role="user", parts=parts))

    def add_user_text(self, conv, text):
        T = self.types
        conv.messages.append(T.Content(role="user", parts=[T.Part.from_text(text=text)]))

    def describe_error(self, e):
        tried = f" (models tried: {', '.join(f'{m} {why}' for m, why in self.tried)})" if len(self.tried) > 1 else ""
        if isinstance(e, self._api_errors.APIError):
            return run_error(API_ERROR, f"HTTP {getattr(e, 'code', '?')}: {getattr(e, 'message', e)}{tried}")
        return run_error(CONNECTION_ERROR, f"{type(e).__name__}: {e}{tried}")
