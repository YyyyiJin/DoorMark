"""Claude through the Anthropic SDK."""
from __future__ import annotations

import anthropic

from agents.error_codes import API_ERROR, CONNECTION_ERROR, run_error

from .loop import Backend, Conversation, ToolCall, Turn


class AnthropicBackend(Backend):
    errors = (anthropic.APIError,)   # status, connection, timeout and malformed-response errors of the SDK

    def __init__(self, client, model: str, max_tokens: int, effort: str, thinking: bool, fallbacks: bool):
        self.client, self.model, self.max_tokens, self.effort = client, model, max_tokens, effort
        self.thinking = thinking     # adaptive extended thinking
        self.fallbacks = fallbacks   # server-side refusal fallback: on a policy decline the API re-runs on another model

    def start(self, system, tools, history):
        return Conversation(system, list(tools), [{"role": m["role"], "content": m["content"]} for m in history])

    def send(self, conv):
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=conv.system,
                      messages=conv.messages, output_config={"effort": self.effort})
        if conv.tools:   # a call without tools (chat small talk, summaries) sends none
            kwargs["tools"] = conv.tools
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
