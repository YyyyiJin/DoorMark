"""The shared tool-use loop, the provider-neutral data it passes around, and the Backend interface."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from agents.error_codes import STOP_CODES, TOO_MANY_TURNS, run_error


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
class ForcedAnswer:
    """Asks the next model call for the final answer only: `note` is added as a user message, no tools are offered and
    the reply must be JSON matching `schema`; the backend returns it as one call of tool `name`."""
    name: str
    schema: dict
    note: str


@dataclass
class Conversation:
    system: str
    tools: list        # tool declarations in the provider's format
    messages: list     # messages in the provider's format
    force: ForcedAnswer | None = None   # set by the agent for the next send() only (backends with forced_answers)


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
    forced_answers = False   # True: send() honours Conversation.force (constrained JSON output)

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
    (text, is_error) result per call in `turn.calls`, sent back as tool results (an empty list for a turn without
    calls: call the model again, e.g. after setting `conv.force`). A turn the provider stopped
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
