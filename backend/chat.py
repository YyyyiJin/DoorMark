"""Chat assistant: a parent talks to the app in plain language to add and look up data.

The model gets a small set of tools that call the app's own API functions (see `register_app_tools` in app.py),
so a chat action goes through exactly the same validation and per-account checks as the web forms.

Extending: register a new tool with `@chat_tool(spec)` anywhere that is imported at start-up. The handler receives
`(user, args)` and returns a JSON-serialisable dict. A handler that changes data adds an `"_action"` entry
({"title", "detail", "child_id"}); it is removed before the model sees the result and shown in the UI as a card.

The same loop runs on every provider (Anthropic, Gemini, Ollama), chosen like the forecast agent (agent.provider()).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

import anthropic

from agent import (DEFAULT_MODEL, GeminiGrowthAgent, OLLAMA_HOST, OLLAMA_MODEL, _Http, env_flag, provider)

MAX_TURNS = 8
CHAT_EFFORT = os.environ.get("TINYTREND_CHAT_EFFORT", "low")
CHAT_THINKING = env_flag("TINYTREND_CHAT_THINKING", False)   # off: replies come much faster


class ToolError(Exception):
    """Raised by a handler to give the model a readable error (e.g. 'child not found')."""


@dataclass
class ChatTool:
    spec: dict
    handler: Callable[[object, dict], dict]


TOOLS: dict[str, ChatTool] = {}


def chat_tool(spec: dict):
    """Decorator: register a handler `(user, args) -> dict` under `spec['name']`."""
    def wrap(fn):
        TOOLS[spec["name"]] = ChatTool(spec, fn)
        return fn
    return wrap


def tool_specs() -> list[dict]:
    return [t.spec for t in TOOLS.values()]


def run_chat_tool(name: str, args: dict, user) -> tuple[str, bool, dict | None]:
    """Execute a tool for this user. Returns (json_text for the model, is_error, action card or None)."""
    tool = TOOLS.get(name)
    if tool is None:
        return json.dumps({"error": f"unknown tool {name}"}), True, None
    try:
        out = tool.handler(user, args if isinstance(args, dict) else {})
    except ToolError as e:
        return json.dumps({"error": str(e)}), True, None
    except (KeyError, TypeError, ValueError) as e:
        return json.dumps({"error": f"bad arguments: {e}"}), True, None
    action = out.pop("_action", None) if isinstance(out, dict) else None
    return json.dumps(out, default=str), False, action


SYSTEM_PROMPT = """You are the assistant inside tinyTrend, a web app where parents record their children's height and
weight and see growth percentiles and forecasts. Today is {today}. {open_child}
{children}

You can look up and change this account's data only through the tools. Rules:
- The children listed above are current: use their ids directly. Never invent ids or values; call
  get_measurements when you need past measurements or record ids.
- If a request could mean several children, or a needed value (date, sex, birth date) is missing, ask one short
  question instead of guessing. If there is only one child, or the user means the open child, use it.
- Resolve relative dates ("today", "yesterday", "last Monday") from today's date and write dates as YYYY-MM-DD.
- Convert units before saving: height in cm, weight in kg (1 in = 2.54 cm, 1 lb = 0.4536 kg, 1 jin = 0.5 kg).
- You cannot delete children or measurements; tell the user to use the delete buttons in the app.
- After a change, confirm in one short sentence what was saved. Percentiles come from the tools (WHO under 2 years,
  CDC from 2 years); do not compute them yourself.
- Forecasts from get_forecast are the keep-percentile baseline; AI forecasts are added from the chart's
  "Add AI forecast" menu. Forecasts and percentiles are information, not a diagnosis: suggest a doctor for worries.
- Reply in the user's language, briefly, in plain text (no Markdown tables)."""


def _children_text(children: list[dict] | None) -> str:
    if children is None:
        return "Call list_children to see the account's children."
    if not children:
        return "This account has no children yet."
    lines = []
    for k in children:
        last = k.get("latest")
        lm = (f"last measured {last['date']}" + (f", {last['height_cm']} cm" if last.get("height_cm") else "")
              + (f", {last['weight_kg']} kg" if last.get("weight_kg") else "")) if last else "no measurements"
        lines.append(f"- id {k['id']}: {k['name']}, {k['sex']}, born {k['birth_date']}, "
                     f"{k.get('n_measurements', 0)} measurements, {lm}")
    return "Children on this account:\n" + "\n".join(lines)


def system_prompt(open_child: dict | None, children: list[dict] | None = None) -> str:
    oc = (f"The user currently has child id {open_child['id']} ({open_child['name']}) open in the app."
          if open_child else "No child is open in the app right now.")
    return SYSTEM_PROMPT.format(today=date.today().isoformat(), open_child=oc, children=_children_text(children))


@dataclass
class ChatResult:
    reply: str = ""
    actions: list[dict] = field(default_factory=list)
    error: str | None = None
    served_model: str | None = None
    tool_calls: int = 0
    seconds: float = 0.0

    def memo(self) -> str:
        """The assistant turn as it is sent back in later requests, so the model remembers what it did."""
        if not self.actions:
            return self.reply
        done = "; ".join(f"{a['title']}: {a['detail']}" for a in self.actions)
        return f"{self.reply}\n[Done: {done}]"


def _call_tools(calls, user, res: ChatResult) -> list[tuple[str, str, bool]]:
    out = []
    for name, args in calls:
        text, is_err, action = run_chat_tool(name, args, user)
        res.tool_calls += 1
        if action:
            res.actions.append(action)
        out.append((name, text, is_err))
    return out


# ---------------------------------------------------------------- Anthropic
class AnthropicChat:
    def __init__(self, model: str = DEFAULT_MODEL, client=None, thinking: bool = CHAT_THINKING):
        self.model, self.thinking = model, thinking
        self.client = client or anthropic.Anthropic(max_retries=4)

    def run(self, history: list[dict], user, system: str) -> ChatResult:
        res = ChatResult()
        messages = [{"role": m["role"], "content": m["content"]} for m in history]
        try:
            for _ in range(MAX_TURNS):
                extra = {"thinking": {"type": "adaptive"}} if self.thinking else {}
                resp = self.client.beta.messages.create(
                    model=self.model, max_tokens=8000, system=system, tools=tool_specs(), messages=messages,
                    output_config={"effort": CHAT_EFFORT}, betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default", **extra)
                res.served_model = getattr(resp, "model", None)
                if resp.stop_reason == "refusal":
                    res.error = "the model declined to answer"
                    break
                messages.append({"role": "assistant", "content": resp.content})
                if resp.stop_reason == "pause_turn":
                    continue
                uses = [b for b in resp.content if b.type == "tool_use"]
                if not uses:
                    res.reply = "".join(b.text for b in resp.content if b.type == "text").strip()
                    break
                done = _call_tools([(b.name, b.input) for b in uses], user, res)
                messages.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": b.id, "content": text, "is_error": err}
                    for b, (_, text, err) in zip(uses, done)]})
            else:
                res.error = "too many steps"
        except anthropic.APIStatusError as e:
            res.error = f"api error {e.status_code}: {getattr(e, 'message', e)}"
        except anthropic.APIConnectionError as e:
            res.error = f"connection error: {e}"
        return res


# ---------------------------------------------------------------- Gemini
class GeminiChat(GeminiGrowthAgent):
    """Reuses the forecast agent's Gemini client, rate limiter, retries and model fallback; only the tools differ.
    Chat calls have priority in the shared rate limiter, so a reply does not wait behind running forecasts."""

    priority = True

    def __init__(self, client=None, thinking: bool = CHAT_THINKING, **kw):
        super().__init__(tier=0, client=client, thinking=thinking, **kw)
        T = self.types
        self._decls = [T.FunctionDeclaration(name=t["name"], description=t["description"],
                                             parameters_json_schema=t["input_schema"]) for t in tool_specs()]

    def run(self, history: list[dict], user, system: str) -> ChatResult:
        from google.genai import errors
        T = self.types
        self.config = self._with_thinking(T.GenerateContentConfig(
            system_instruction=system, tools=[T.Tool(function_declarations=self._decls)],
            automatic_function_calling=T.AutomaticFunctionCallingConfig(disable=True)))
        res = ChatResult(served_model=self.model)
        contents = [T.Content(role="model" if m["role"] == "assistant" else "user",
                              parts=[T.Part.from_text(text=m["content"])]) for m in history]
        try:
            for _ in range(MAX_TURNS):
                resp = self._generate(contents)
                res.served_model = getattr(resp, "model_version", None) or self.model
                if not resp.candidates or resp.candidates[0].content is None:
                    res.error = "no answer from the model"
                    break
                contents.append(resp.candidates[0].content)
                calls = resp.function_calls or []
                if not calls:
                    res.reply = "".join(p.text or "" for p in resp.candidates[0].content.parts or []
                                        if not getattr(p, "thought", False)).strip()
                    break
                done = _call_tools([(c.name, dict(c.args or {})) for c in calls], user, res)
                parts = []
                for name, text, _ in done:
                    data = json.loads(text)
                    parts.append(T.Part.from_function_response(
                        name=name, response=data if isinstance(data, dict) else {"result": data}))
                contents.append(T.Content(role="user", parts=parts))
            else:
                res.error = "too many steps"
        except errors.APIError as e:
            res.error = f"api error {getattr(e, 'code', '')}: {getattr(e, 'message', e)}"
        except OSError as e:
            res.error = f"connection error: {e}"
        return res


# ---------------------------------------------------------------- Ollama
class OllamaChat:
    def __init__(self, model: str | None = None, host: str | None = None, http=None):
        self.model = model or os.environ.get("TINYTREND_OLLAMA_MODEL", OLLAMA_MODEL)
        self.host = (host or os.environ.get("OLLAMA_HOST", OLLAMA_HOST)).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.http = http or _Http(timeout=600)

    def run(self, history: list[dict], user, system: str) -> ChatResult:
        res = ChatResult(served_model=self.model)
        tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                   "parameters": t["input_schema"]}} for t in tool_specs()]
        messages = [{"role": "system", "content": system}] + [dict(m) for m in history]
        try:
            for _ in range(MAX_TURNS):
                r = self.http.post(f"{self.host}/api/chat", json={
                    "model": self.model, "messages": messages, "tools": tools, "stream": False,
                    "options": {"num_ctx": 16384}})
                r.raise_for_status()
                msg = r.json().get("message") or {}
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
                if not calls:
                    res.reply = (msg.get("content") or "").strip()
                    break
                for name, text, _ in _call_tools(calls, user, res):
                    messages.append({"role": "tool", "tool_name": name, "content": text})
            else:
                res.error = "too many steps"
        except (OSError, ValueError) as e:
            res.error = f"ollama error: {e}"
        return res


def make_chat():
    p = provider()
    if p == "ollama":
        return OllamaChat()
    if p == "gemini":
        return GeminiChat()
    return AnthropicChat()


def chat(history: list[dict], user, open_child: dict | None = None, runner=None,
         children: list[dict] | None = None) -> ChatResult:
    t0 = time.time()
    while history and history[0]["role"] != "user":   # providers need the conversation to start with the user
        history = history[1:]
    res = (runner or make_chat()).run(history, user, system_prompt(open_child, children))
    if not res.reply and not res.error:
        res.reply = "Done." if res.actions else ""
    res.seconds = round(time.time() - t0, 2)
    return res
