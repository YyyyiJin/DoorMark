"""Model providers and the one tool-use loop that every LLM agent in tinyTrend runs on.

`run_tool_loop()` is written once. The forecast agent (agent.py) and the chat assistant (chat.py) only say what to do
with each model turn; a provider backend only knows how to talk to its API:

    start(system, tools, history) -> Conversation      provider-format messages and tool declarations
    send(conversation) -> Turn                         one model call, the reply appended to the conversation
    add_tool_results(conversation, calls, results)     the results of the turn's tool calls
    add_user_text(conversation, text)                  a plain user message (e.g. a reminder)

So the loop rules (turn limit, when the loop stops, what is sent back) cannot drift apart between providers: the
evaluation's "only the model changes" holds by construction.

Infrastructure errors (network, HTTP, quota) are caught by the loop and returned as a run error with one of the
infrastructure codes in error_codes.py (see there for the error conventions).
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import anthropic

from error_codes import API_ERROR, CONNECTION_ERROR, OLLAMA_ERROR, STOP_CODES, TOO_MANY_TURNS, run_error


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


load_dotenv()   # before the settings below are read


# ---------------------------------------------------------------- the shared loop
@dataclass
class ToolCall:
    name: str
    args: dict
    id: str | None = None   # provider's call id, when it has one (Anthropic tool_use_id)


@dataclass
class Turn:
    """One model reply, in provider-neutral form."""
    calls: list[ToolCall] = field(default_factory=list)
    text: str = ""
    stop: str | None = None      # "refusal" | "max_tokens" | "no_answer": the turn has no usable content
    stop_detail: str | None = None
    again: bool = False          # the provider paused the turn: send the conversation again unchanged
    served_model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class Conversation:
    system: str
    tools: list        # tool declarations in the provider's format
    messages: list     # messages in the provider's format


@dataclass
class LoopOutcome:
    turns: int = 0
    served_model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    stop: str | None = None          # Turn.stop of the turn that ended the loop
    stop_detail: str | None = None
    error: str | None = None         # infrastructure run error (error_codes.INFRA_CODES)
    too_many_turns: bool = False

    def run_error(self) -> str | None:
        """Why the loop ended without the handler finishing it, as a run error; None if the handler finished it."""
        if self.error:
            return self.error
        if self.stop:
            return run_error(STOP_CODES[self.stop], self.stop_detail)
        if self.too_many_turns:
            return run_error(TOO_MANY_TURNS)
        return None


class Backend:
    """A model provider. Subclasses implement the four conversation methods and list their API errors."""
    model: str
    errors: tuple = ()

    def start(self, system: str, tools: list[dict], history: list[dict]) -> Conversation:
        """`tools` are the Anthropic-style specs from tools.py / chat.py; `history` is [{"role", "content": str}]."""
        raise NotImplementedError

    def send(self, conv: Conversation) -> Turn:
        raise NotImplementedError

    def add_tool_results(self, conv: Conversation, calls: list[ToolCall], results: list[tuple[str, bool]]) -> None:
        raise NotImplementedError

    def add_user_text(self, conv: Conversation, text: str) -> None:
        raise NotImplementedError

    def describe_error(self, e: Exception) -> str:
        """A run error with one of error_codes.INFRA_CODES."""
        raise NotImplementedError


def run_tool_loop(backend: Backend, conv: Conversation, handle: Callable[[Turn], object], max_turns: int) -> LoopOutcome:
    """The tool-use loop: call the model, let `handle` decide what to send back, repeat until it says done.

    `handle(turn)` returns None when done, a str to send as a user message (e.g. a reminder), or a list with one
    (text, is_error) result per call in `turn.calls`, sent back as tool results. A turn the provider stopped
    (refusal, max_tokens, no answer) ends the loop without calling `handle`.

    Only the model call is guarded: an API error there becomes an infrastructure error. An exception from `handle`
    (our own code) is a bug and propagates, so it is never mistaken for a provider failure and silently retried."""
    out = LoopOutcome(served_model=backend.model)
    for _ in range(max_turns):
        try:
            turn = backend.send(conv)
        except backend.errors as e:
            out.error = backend.describe_error(e)
            return out
        out.turns += 1
        out.served_model = turn.served_model or out.served_model
        out.input_tokens += turn.input_tokens
        out.output_tokens += turn.output_tokens
        if turn.stop:
            out.stop, out.stop_detail = turn.stop, turn.stop_detail
            return out
        if turn.again:
            continue
        reply = handle(turn)
        if reply is None:
            return out
        if isinstance(reply, str):
            backend.add_user_text(conv, reply)
        else:
            backend.add_tool_results(conv, turn.calls, reply)
    out.too_many_turns = True
    return out


# ---------------------------------------------------------------- Anthropic
class AnthropicBackend(Backend):
    errors = (anthropic.APIError,)   # status, connection, timeout and malformed-response errors of the SDK

    def __init__(self, client, model: str, max_tokens: int, effort: str, thinking: bool, fallbacks: bool):
        self.client, self.model, self.max_tokens, self.effort = client, model, max_tokens, effort
        self.thinking = thinking     # adaptive extended thinking
        self.fallbacks = fallbacks   # server-side refusal fallback: on a policy decline the API re-runs on another model

    def start(self, system, tools, history):
        return Conversation(system, list(tools), [{"role": m["role"], "content": m["content"]} for m in history])

    def send(self, conv):
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=conv.system, tools=conv.tools,
                      messages=conv.messages, output_config={"effort": self.effort})
        if self.thinking:
            kwargs["thinking"] = {"type": "adaptive"}
        if self.fallbacks:
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"
        resp = self.client.beta.messages.create(**kwargs)
        usage = getattr(resp, "usage", None)   # getattr(None, ..., 0) is 0: no usage counts as 0 tokens
        turn = Turn(served_model=getattr(resp, "model", None),
                    input_tokens=getattr(usage, "input_tokens", 0) or 0,
                    output_tokens=getattr(usage, "output_tokens", 0) or 0)
        if resp.stop_reason in ("refusal", "max_tokens"):
            turn.stop = resp.stop_reason
            return turn
        conv.messages.append({"role": "assistant", "content": resp.content})   # unchanged, thinking blocks included
        if resp.stop_reason == "pause_turn":
            turn.again = True
            return turn
        turn.calls = [ToolCall(b.name, b.input if isinstance(b.input, dict) else {}, b.id)
                      for b in resp.content if b.type == "tool_use"]
        turn.text = "".join(b.text for b in resp.content if b.type == "text")
        return turn

    def add_tool_results(self, conv, calls, results):
        conv.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": c.id, "content": text, "is_error": is_err}
            for c, (text, is_err) in zip(calls, results)]})

    def add_user_text(self, conv, text):
        conv.messages.append({"role": "user", "content": text})

    def describe_error(self, e):
        if isinstance(e, anthropic.APIStatusError):
            return run_error(API_ERROR, f"HTTP {e.status_code}: {getattr(e, 'message', e)}")
        if isinstance(e, anthropic.APIConnectionError):   # includes timeouts
            return run_error(CONNECTION_ERROR, e)
        return run_error(API_ERROR, e)


# ---------------------------------------------------------------- Ollama (free, local)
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


def _ollama_host(host: str | None = None) -> str:
    host = (host or os.environ.get("OLLAMA_HOST", OLLAMA_HOST)).rstrip("/")
    return host if host.startswith("http") else "http://" + host


def ollama_available(timeout: float = 1.5) -> bool:
    try:
        return _Http(timeout=timeout).get(f"{_ollama_host()}/api/tags").status_code == 200
    except OSError:
        return False


class OllamaBackend(Backend):
    errors = (OSError, json.JSONDecodeError)   # connection problems and HTTP errors (_Http raises OSError), bad JSON

    def __init__(self, model: str | None = None, host: str | None = None, http=None):
        self.model = model or os.environ.get("TINYTREND_OLLAMA_MODEL", OLLAMA_MODEL)
        self.host = _ollama_host(host)
        self.http = http or _Http(timeout=600)

    def start(self, system, tools, history):
        decls = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                   "parameters": t["input_schema"]}} for t in tools]
        return Conversation(system, decls, [{"role": "system", "content": system}] + [dict(m) for m in history])

    def send(self, conv):
        r = self.http.post(f"{self.host}/api/chat", json={
            "model": self.model, "messages": conv.messages, "tools": conv.tools, "stream": False,
            "options": {"num_ctx": 16384}})
        r.raise_for_status()
        data = r.json()
        msg = data.get("message") or {}
        conv.messages.append(msg)
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append(ToolCall(fn.get("name"), args if isinstance(args, dict) else {}))
        return Turn(calls=calls, text=msg.get("content") or "", served_model=self.model,
                    input_tokens=data.get("prompt_eval_count", 0) or 0, output_tokens=data.get("eval_count", 0) or 0)

    def add_tool_results(self, conv, calls, results):
        for c, (text, _) in zip(calls, results):
            conv.messages.append({"role": "tool", "tool_name": c.name, "content": text})

    def add_user_text(self, conv, text):
        conv.messages.append({"role": "user", "content": text})

    def describe_error(self, e):
        return run_error(OLLAMA_ERROR, e)


# ---------------------------------------------------------------- Gemini (Google AI Studio key)
GEMINI_MODEL = os.environ.get("TINYTREND_GEMINI_MODEL", "gemini-flash-latest")
# Free-tier keys allow only a few requests per minute. At most GEMINI_RPM requests go out per minute, and a
# 429 / 5xx answer is retried with back-off (the server's suggested retry delay is used when it gives one).
GEMINI_RPM = float(os.environ.get("TINYTREND_GEMINI_RPM", "8"))
GEMINI_RETRIES = int(os.environ.get("TINYTREND_GEMINI_RETRIES", "6"))
GEMINI_API_VERSION = os.environ.get("TINYTREND_GEMINI_API_VERSION", "v1beta")  # function calling + model aliases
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


_GEMINI_LIMITER = RateLimiter(GEMINI_RPM)     # shared by every Gemini call in the process
_resolved_gemini_model: dict[str, str] = {}   # requested name -> available model, filled after a 404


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


def gemini_client():
    from google import genai
    from google.genai import types
    return genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
                        http_options=types.HttpOptions(api_version=GEMINI_API_VERSION))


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
    priority=True: interactive request, may use the rate limiter's reserved slots (the chat)."""

    def __init__(self, model: str | None = None, client=None, limiter: RateLimiter | None = None,
                 retries: int = GEMINI_RETRIES, sleep=time.sleep, thinking: bool = True, priority: bool = False):
        import httpx
        from google.genai import errors, types
        self.types, self._api_errors = types, errors
        # APIError: the API answered with an error. httpx.TransportError: no answer (network, timeout); the SDK
        # sends requests with httpx and does not wrap these, and they are not OSError.
        self.errors = (errors.APIError, httpx.TransportError, OSError)
        self.limiter = limiter or _GEMINI_LIMITER
        self.retries, self.sleep, self.priority = retries, sleep, priority
        self.client = client or gemini_client()
        requested = model or os.environ.get("TINYTREND_GEMINI_MODEL", GEMINI_MODEL)
        self.model = _resolved_gemini_model.get(requested, requested)
        self._think = [] if thinking else gemini_thinking_off_options(types, self.model)

    def declarations(self, tools: list[dict]) -> list:
        T = self.types
        return [T.FunctionDeclaration(name=t["name"], description=t["description"],
                                      parameters_json_schema=t["input_schema"]) for t in tools]

    def config_for(self, system: str, decls: list):
        T = self.types
        config = T.GenerateContentConfig(system_instruction=system, tools=[T.Tool(function_declarations=decls)],
                                         automatic_function_calling=T.AutomaticFunctionCallingConfig(disable=True))
        if self._think:
            config = config.model_copy(update={"thinking_config": self._think[0]})   # None: the model's default
        return config

    def _generate(self, conv: Conversation):
        for attempt in range(self.retries + 1):
            self.limiter.wait(priority=self.priority)
            try:
                return self.client.models.generate_content(model=self.model, contents=conv.messages,
                                                           config=self.config_for(conv.system, conv.tools))
            except self._api_errors.APIError as e:
                code = getattr(e, "code", None)
                if code == 404 and self._switch_model():
                    continue
                if code == 400 and len(self._think) > 1 and "think" in str(getattr(e, "message", e)).lower():
                    self._think.pop(0)   # this model does not accept that thinking setting: try the next one
                    continue
                if code not in RETRYABLE_CODES or attempt == self.retries:
                    raise
                self.sleep(_retry_delay(e, attempt))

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
              f"(set TINYTREND_GEMINI_MODEL to choose; `python agent.py --list-models` lists the options)", flush=True)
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
        if isinstance(e, self._api_errors.APIError):
            return run_error(API_ERROR, f"HTTP {getattr(e, 'code', '?')}: {getattr(e, 'message', e)}")
        return run_error(CONNECTION_ERROR, e)
