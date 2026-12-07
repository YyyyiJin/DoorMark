"""Chat assistant: a parent talks to the app in plain language to add and look up data.

The model gets a small set of tools that call the app's own API functions (registered in chat_api.py),
so a chat action goes through exactly the same validation and per-account checks as the web forms.

Extending: register a new tool with `@chat_tool(spec)` anywhere that is imported at start-up. The handler receives
`(user, args)` and returns a JSON-serialisable dict. A handler that changes data adds an `"_action"` entry
({"title", "detail", "child_id"}); it is removed before the model sees the result and shown in the UI as a card.

The assistant is written once (`ChatAgent`) and runs on every provider (Anthropic, Gemini, Ollama) through the shared
`providers.run_tool_loop()`, chosen like the forecast agent (agent.provider()).

A reply (`chat()`): classify the parent's message into intents (chat_intents.py), build the prompt from the base and
the intents' sections plus the memory summary and the children's facts (chat_prompts.py), then run the tool loop
with only the tools the intents need. Long conversations are compressed into a summary (chat_memory.py).
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

import anthropic

from agents import chat_intents, chat_memory
from agents.agent import DEFAULT_MODEL, env_flag, provider
from agents.chat_prompts import system_prompt  # noqa: F401  (re-exported: tests and tools build prompts here)
from agents.error_codes import bad_arguments, tool_error
from agents.providers import (AnthropicBackend, Backend, GeminiBackend, OllamaBackend, RateLimiter, Turn,
                       gemini_client, run_tool_loop)

MAX_TURNS = 8
CHAT_EFFORT = os.environ.get("TINYTREND_CHAT_EFFORT", "low")
CHAT_THINKING = env_flag("TINYTREND_CHAT_THINKING", False)   # off: replies come much faster

# Chat on Gemini: a fast model, and fail within seconds instead of the evaluation's minutes of retries and back-off.
CHAT_GEMINI_MODEL = os.environ.get("TINYTREND_CHAT_GEMINI_MODEL", "gemini-flash-lite-latest")
CHAT_GEMINI_TIMEOUT_S = 15
CHAT_GEMINI_RETRIES = 1
CHAT_GEMINI_MAX_WAIT_S = 3
# Gemini's quotas are per model, so the chat's model gets its own limit, apart from TINYTREND_GEMINI_RPM.
_CHAT_LIMITER = RateLimiter(float(os.environ.get("TINYTREND_CHAT_GEMINI_RPM", "15")))


def _short_sleep(seconds: float) -> None:
    time.sleep(min(seconds, CHAT_GEMINI_MAX_WAIT_S))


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


@dataclass
class ChatResult:
    reply: str = ""
    actions: list[dict] = field(default_factory=list)
    error: str | None = None
    served_model: str | None = None
    tool_calls: int = 0
    seconds: float = 0.0
    intents: list[str] | None = None   # None: the classification failed and the full prompt was used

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

    def classify(self, history: list[dict]) -> list[str] | None:
        return chat_intents.classify(self.backend, history)

    def summarise(self, summary: str | None, messages: list[dict]) -> str | None:
        return chat_memory.summarise(self.backend, summary, messages)

    def run(self, history: list[dict], user, system: str, tools: list[dict] | None = None) -> ChatResult:
        """`tools`: the specs offered (default all; [] for a reply without tools)."""
        res = ChatResult()
        conv = self.backend.start(system, tool_specs() if tools is None else tools, history)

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
    """GeminiBackend with a faster model, its own rate limiter (a reply never waits behind evaluation or forecast
    calls), a request timeout and short retries, so a parent gets a reply or an error instead of a long wait."""

    def __init__(self, client=None, thinking: bool = CHAT_THINKING, model: str | None = None,
                 limiter: RateLimiter | None = None, retries: int = CHAT_GEMINI_RETRIES, sleep=_short_sleep):
        super().__init__(GeminiBackend(model=model or CHAT_GEMINI_MODEL,
                                       client=client or gemini_client(CHAT_GEMINI_TIMEOUT_S),
                                       limiter=limiter or _CHAT_LIMITER, retries=retries, sleep=sleep,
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


_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")


def plain_text(text: str) -> str:
    """The reply as plain text: models still write Markdown and emoji now and then (small models ignore the prompt),
    and the chat shows text, not HTML."""
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = _EMOJI.sub("", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"(?m)^#{1,6}\s+", "", text).strip()


def chat(history: list[dict], user, open_child: dict | None = None, runner=None,
         children: list[dict] | None = None, memory: str | None = None) -> ChatResult:
    """One reply. `history`: the recent messages word for word, ending with the parent's new one; `memory`: the
    summary of older ones; `children`: the account's children with their saved facts."""
    t0 = time.time()
    while history and history[0]["role"] != "user":   # providers need the conversation to start with the user
        history = history[1:]
    agent = runner or make_chat()
    intents = agent.classify(history)
    tools = chat_intents.needs_tools(intents)
    system = system_prompt(open_child, children, intents, tools, memory)
    res = agent.run(history, user, system, None if tools else [])
    res.intents = intents
    res.reply = plain_text(res.reply)
    if not res.reply and not res.error:
        res.reply = "Done." if res.actions else ""
    res.seconds = round(time.time() - t0, 2)
    return res
