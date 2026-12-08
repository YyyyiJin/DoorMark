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
from agents.error_codes import TOO_SLOW, bad_arguments, run_error, tool_error
from agents.providers import (AnthropicBackend, Backend, GeminiBackend, OllamaBackend, RateLimiter, Turn,
                       gemini_client, run_tool_loop)

MAX_TURNS = 8
# A reply that says something was saved while no tool ran (small models do this with thinking off) gets one reminder.
# If it claims it again, the parent is told honestly that nothing was saved (NOT_SAVED), never a false "saved".
CLAIMS_SAVED = re.compile(r"\b(saved|added|recorded|updated|stored|noted down|will remember|I'll remember|"
                          r"called the \w+ tool|will (?:now )?(?:save|record|add|store)|tool call)\b", re.I)
UNSAVED_REMINDER = ("Your reply says something was saved, but you made no tool call, so nothing was saved. If the "
                    "parent asked to record something, make the tool call now (add_measurement, add_child, "
                    "update_child, update_measurement or save_child_fact) instead of writing about it. Otherwise "
                    "answer again without saying anything was saved.")
# Measurements are saved only with numbers the parent wrote: a small model sometimes copies the last saved
# measurement from the prompt instead (checked in code, before the tool runs).
MEASUREMENT_TOOLS = ("add_measurement", "update_measurement")
PARENT_MESSAGES_CHECKED = 3
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def numbers_in(texts: list[str]) -> list[float]:
    return [float(n.replace(",", ".")) for t in texts for n in _NUMBER.findall(t or "")]


def unwritten_values(args: dict, written: list[float]) -> list[float]:
    """The numbers of a measurement tool call that the parent did not write (feet, inches, ounces included)."""
    out = []
    for key in ("height", "weight"):
        v = args.get(key)
        if not isinstance(v, dict):
            continue
        for part in ("value", "feet", "ounces"):
            x = v.get(part)
            if isinstance(x, (int, float)) and x and not any(abs(float(x) - w) < 1e-6 for w in written):
                out.append(float(x))
    return out


NOT_SAVED = ("Sorry, I could not save that just now, so nothing was changed. Please try again, or add it in the app "
             "with the forms on the child's page.")
# A reply always ends: every model call has a timeout, and a reply stops calling the model after CHAT_DEADLINE_S
# (the chat panel shows an error instead of "Thinking..." for ever).
CHAT_DEADLINE_S = float(os.environ.get("TINYTREND_CHAT_DEADLINE_S", "120"))
CHAT_CALL_TIMEOUT_S = float(os.environ.get("TINYTREND_CHAT_CALL_TIMEOUT_S", "60"))
CHAT_OLLAMA_MAX_TOKENS = 1024
CHAT_EFFORT = os.environ.get("TINYTREND_CHAT_EFFORT", "low")
CHAT_THINKING = env_flag("TINYTREND_CHAT_THINKING", False)   # off: replies come much faster

# Chat on Gemini: a fast model, and fail within seconds instead of the evaluation's minutes of retries and back-off.
CHAT_GEMINI_MODEL = os.environ.get("TINYTREND_CHAT_GEMINI_MODEL", "gemini-flash-lite-latest")
# Tried in turn when a model is busy (503), out of free quota (429, counted per model), too slow (504) or not
# available for the key (404); quotas and load are per model. gemini-flash-lite-latest is gemini-3.5-flash-lite
# (December 2026), so that one is not listed again.
CHAT_GEMINI_FALLBACKS = tuple(m.strip() for m in os.environ.get(
    "TINYTREND_CHAT_GEMINI_FALLBACKS", "gemini-3.1-flash-lite,gemini-flash-latest,gemini-3.5-flash").split(",")
    if m.strip())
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

    def careful(self, on: bool) -> None:
        """Think before this reply (Ollama: thinking on). Used when the reply saves data: without thinking, small
        local models often describe a tool call instead of making it. Other providers: nothing to change."""

    def classify(self, history: list[dict]) -> list[str] | None:
        return chat_intents.classify(self.backend, history)

    def summarise(self, summary: str | None, messages: list[dict]) -> str | None:
        return chat_memory.summarise(self.backend, summary, messages)

    def run(self, history: list[dict], user, system: str, tools: list[dict] | None = None,
            deadline: float | None = None, saving: bool = True) -> ChatResult:
        """`tools`: the specs offered (default all; [] for a reply without tools). `deadline` (time.time()): no new
        model call after it; the reply ends with a TOO_SLOW error (changes already made stay, with their cards).
        `saving`: the parent asked to record something, so a reply that claims a save without a tool call is checked
        (off for other intents: "her last measurement was recorded in July" is not a claim)."""
        res = ChatResult()
        conv = self.backend.start(system, tool_specs() if tools is None else tools, history)
        late, reminded = [], []
        written = numbers_in([m["content"] for m in history if m["role"] == "user"][-PARENT_MESSAGES_CHECKED:])

        def handle(turn: Turn):
            if not turn.calls:
                if saving and conv.tools and not res.tool_calls and CLAIMS_SAVED.search(turn.text or ""):
                    if not reminded:
                        reminded.append(True)
                        return UNSAVED_REMINDER
                    res.reply = NOT_SAVED   # claimed a save twice without one: never tell the parent it was saved
                    return None
                res.reply = turn.text.strip()
                return None
            if deadline is not None and time.time() > deadline:
                late.append(True)
                return None
            results = []
            for c in turn.calls:
                bad = unwritten_values(c.args or {}, written) if c.name in MEASUREMENT_TOOLS else []
                if bad:
                    text, is_err, action = (*tool_error(
                        f"not saved: {', '.join(f'{x:g}' for x in bad)} is not a number the parent wrote. Use only "
                        f"the parent's numbers ({', '.join(f'{x:g}' for x in written) or 'none'}), with their unit, "
                        f"and call the tool again; if a number is missing, ask the parent."), None)
                else:
                    text, is_err, action = run_chat_tool(c.name, c.args, user)
                res.tool_calls += 1
                if action:
                    res.actions.append(action)
                results.append((text, is_err))
            if deadline is not None and time.time() > deadline:   # the tools ran; no time to ask the model again
                late.append(True)
                return None
            return results

        out = run_tool_loop(self.backend, conv, handle, MAX_TURNS)
        res.served_model, res.error = out.served_model, out.run_error()
        if late and not res.error:
            res.error = run_error(TOO_SLOW, f"no reply within {CHAT_DEADLINE_S:.0f} s")
        return res


# ---------------------------------------------------------------- one class per provider (constructors only)
class AnthropicChat(ChatAgent):
    def __init__(self, model: str = DEFAULT_MODEL, client=None, thinking: bool = CHAT_THINKING):
        super().__init__(AnthropicBackend(client or anthropic.Anthropic(max_retries=2, timeout=CHAT_CALL_TIMEOUT_S),
                                          model, max_tokens=8000,
                                          effort=CHAT_EFFORT, thinking=thinking, fallbacks=True))


class GeminiChat(ChatAgent):
    """GeminiBackend with a faster model, its own rate limiter (a reply never waits behind evaluation or forecast
    calls), a request timeout, and other models to move to at once when one fails, so a parent gets a reply or an
    error instead of a long wait."""

    def __init__(self, client=None, thinking: bool = CHAT_THINKING, model: str | None = None,
                 limiter: RateLimiter | None = None, retries: int = CHAT_GEMINI_RETRIES, sleep=_short_sleep,
                 fallbacks: tuple[str, ...] = CHAT_GEMINI_FALLBACKS):
        super().__init__(GeminiBackend(model=model or CHAT_GEMINI_MODEL,
                                       client=client or gemini_client(CHAT_GEMINI_TIMEOUT_S),
                                       limiter=limiter or _CHAT_LIMITER, retries=retries, sleep=sleep,
                                       thinking=thinking, priority=True, fallbacks=fallbacks))


class OllamaChat(ChatAgent):
    """Thinking off and a short output limit: with thinking on, qwen3 on a laptop without a GPU takes minutes per
    call, and a reply needs several calls (intent, tools, answer)."""

    def __init__(self, model: str | None = None, host: str | None = None, http=None):
        super().__init__(OllamaBackend(model=model, host=host, http=http, timeout=CHAT_CALL_TIMEOUT_S * 2,
                                       think=CHAT_THINKING, num_predict=CHAT_OLLAMA_MAX_TOKENS))

    def careful(self, on: bool) -> None:
        if self.backend.think is not None:   # None: the model has no thinking switch
            self.backend.think = True if on else CHAT_THINKING
            self.backend.num_predict = CHAT_OLLAMA_MAX_TOKENS * (4 if on else 1)   # room for the thinking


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
    deadline = t0 + CHAT_DEADLINE_S
    intents = agent.classify(history)
    tools = chat_intents.needs_tools(intents)
    saving = intents is None or "record_data" in intents
    if hasattr(agent, "careful"):
        agent.careful(saving)
    system = system_prompt(open_child, children, intents, tools, memory)
    if time.time() > deadline:   # the intent call alone used up the time: say so now instead of waiting longer
        res = ChatResult(error=run_error(TOO_SLOW, f"no reply within {CHAT_DEADLINE_S:.0f} s"))
    else:
        res = agent.run(history, user, system, None if tools else [], deadline=deadline, saving=saving)
    res.intents = intents
    res.reply = plain_text(res.reply)
    if not res.reply and not res.error:
        res.reply = "Done." if res.actions else ""
    res.seconds = round(time.time() - t0, 2)
    return res
