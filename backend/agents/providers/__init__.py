"""Model providers and the one tool-use loop that every LLM agent in Door Mark runs on.

`run_tool_loop()` is written once. The forecast agent (agent.py) and the chat assistant (chat.py) only say what to do
with each model turn; a provider backend only knows how to talk to its API:

    start(system, tools, history) -> Conversation      provider-format messages and tool declarations
    send(conversation) -> Turn                         one model call, the reply appended to the conversation
    add_tool_results(conversation, calls, results)     the results of the turn's tool calls
    add_user_text(conversation, text)                  a plain user message (e.g. a reminder)

So the loop rules (turn limit, when the loop stops, what is sent back) cannot drift apart between providers: the
evaluation's "only the model changes" holds by construction.

Modules: loop.py (run_tool_loop, Turn, Backend), anthropic_backend.py, gemini_backend.py (with the rate limiter),
ollama_backend.py, env.py (.env loading). Import everything from `providers`.

Infrastructure errors (network, HTTP, quota) are caught by the loop and returned as a run error with one of the
infrastructure codes in error_codes.py (see there for the error conventions).
"""
from __future__ import annotations

from .env import load_dotenv

load_dotenv()   # before any backend module reads its settings

from .loop import Backend, Conversation, ForcedAnswer, LoopOutcome, ToolCall, Turn, run_tool_loop  # noqa: E402
from .anthropic_backend import AnthropicBackend  # noqa: E402
from .ollama_backend import OLLAMA_HOST, OLLAMA_MODEL, OllamaBackend, _Http, ollama_available, ollama_digest  # noqa: E402
from .gemini_backend import (GEMINI_API_VERSION, GEMINI_MODEL, GEMINI_RETRIES, GEMINI_RPM, RETRYABLE_CODES,  # noqa: E402
                             GeminiBackend, RateLimiter, _GEMINI_LIMITER, _resolved_gemini_model, gemini_client,
                             gemini_thinking_off_options, list_gemini_models, pick_gemini_model)

__all__ = ["load_dotenv", "Backend", "Conversation", "ForcedAnswer", "LoopOutcome", "ToolCall", "Turn", "run_tool_loop",
           "AnthropicBackend", "OLLAMA_HOST", "OLLAMA_MODEL", "OllamaBackend", "ollama_available",
           "GEMINI_API_VERSION", "GEMINI_MODEL", "GEMINI_RETRIES", "GEMINI_RPM", "RETRYABLE_CODES", "GeminiBackend",
           "RateLimiter", "gemini_client", "gemini_thinking_off_options", "list_gemini_models", "pick_gemini_model"]
