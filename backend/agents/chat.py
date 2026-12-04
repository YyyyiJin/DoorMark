"""Chat assistant: a parent talks to the app in plain language to add and look up data.

The model gets a small set of tools that call the app's own API functions (registered in chat_api.py),
so a chat action goes through exactly the same validation and per-account checks as the web forms.

Extending: register a new tool with `@chat_tool(spec)` anywhere that is imported at start-up. The handler receives
`(user, args)` and returns a JSON-serialisable dict. A handler that changes data adds an `"_action"` entry
({"title", "detail", "child_id"}); it is removed before the model sees the result and shown in the UI as a card.

The assistant is written once (`ChatAgent`) and runs on every provider (Anthropic, Gemini, Ollama) through the shared
`providers.run_tool_loop()`, chosen like the forecast agent (agent.provider()).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

import anthropic

from agents.agent import DEFAULT_MODEL, env_flag, provider
from agents.error_codes import bad_arguments, tool_error
from agents.providers import (GEMINI_RETRIES, AnthropicBackend, Backend, GeminiBackend, OllamaBackend, RateLimiter, Turn,
                       run_tool_loop)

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
        return (*tool_error(f"unknown tool {name}"), None)
    try:
        out = tool.handler(user, args if isinstance(args, dict) else {})
    except ToolError as e:
        return (*tool_error(str(e)), None)
    except (KeyError, TypeError, ValueError) as e:
        return (*bad_arguments(e), None)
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
- Pass measurements with the unit the user gave (cm, m, in, feet and inches, kg, g, lb, lb and oz, jin); the app
  converts them. Never convert units yourself.
- If saving fails because a value jumps from the previous visit, tell the user the app's reason and ask whether the
  value is right; only after they confirm, save it again with confirm: true.
- You cannot delete children or measurements; tell the user to use the delete buttons in the app.
- After a change, confirm in one short sentence what was saved. Percentiles come from the tools (WHO under 2 years,
  CDC from 2 years); do not compute them yourself.
- get_forecast returns the app's forecast (the validated method) with its likely range, the same as the forecast card.
  It is the only forecast: never estimate, adjust or extrapolate future height or weight yourself. Forecasts and percentiles are information, not a diagnosis: suggest a doctor for worries.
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


class ChatAgent:
    """The chat assistant, identical on every provider: only `backend` differs. A turn with tool calls runs them
    for this user and sends the results back; a turn without tool calls is the reply. At most MAX_TURNS model calls.
    `ChatResult.error` is a run error (error_codes.py); the app shows it with `error_codes.user_message()`."""

    def __init__(self, backend: Backend):
        self.backend = backend

    @property
    def model(self) -> str:
        return self.backend.model

    def run(self, history: list[dict], user, system: str) -> ChatResult:
        res = ChatResult()
        conv = self.backend.start(system, tool_specs(), history)

        def handle(turn: Turn):
            if not turn.calls:
                res.reply = turn.text.strip()
                return None
            results = []
            for c in turn.calls:
                text, is_err, action = run_chat_tool(c.name, c.args, user)
                res.tool_calls += 1
                if action:
                    res.actions.append(action)
                results.append((text, is_err))
            return results

        out = run_tool_loop(self.backend, conv, handle, MAX_TURNS)
        res.served_model, res.error = out.served_model, out.run_error()
        return res


# ---------------------------------------------------------------- one class per provider (constructors only)
class AnthropicChat(ChatAgent):
    def __init__(self, model: str = DEFAULT_MODEL, client=None, thinking: bool = CHAT_THINKING):
        super().__init__(AnthropicBackend(client or anthropic.Anthropic(max_retries=4), model, max_tokens=8000,
                                          effort=CHAT_EFFORT, thinking=thinking, fallbacks=True))


class GeminiChat(ChatAgent):
    """Shares the forecast agent's Gemini rate limiter, retries and model fallback (GeminiBackend). Chat calls have
    priority in the shared rate limiter, so a reply does not wait behind running forecasts."""

    def __init__(self, client=None, thinking: bool = CHAT_THINKING, model: str | None = None,
                 limiter: RateLimiter | None = None, retries: int = GEMINI_RETRIES, sleep=time.sleep):
        super().__init__(GeminiBackend(model=model, client=client, limiter=limiter, retries=retries, sleep=sleep,
                                       thinking=thinking, priority=True))


class OllamaChat(ChatAgent):
    def __init__(self, model: str | None = None, host: str | None = None, http=None):
        super().__init__(OllamaBackend(model=model, host=host, http=http))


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
