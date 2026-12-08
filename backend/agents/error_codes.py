"""Error conventions: every error text the agents produce, and how it is classified, is defined here.

There are three kinds of errors, each with one format:

1. Tool errors: what the model sees after a failed tool call. The result text is JSON `{"error": "<message>"}`,
   sent with is_error=True. Build it with `tool_error(message)` or, for bad arguments, `bad_arguments(exc)`.
   Logs (`AgentResult.tool_calls[i]["error"]`) keep only the message (`tool_error_message()`).

2. Run errors: `AgentResult.error` and `ChatResult.error`, also stored in the evaluation's result files. The text is
   `"<code>"` or `"<code>: <detail>"`, where code is one of the constants below; build it with `run_error()` and read
   it back with `error_code()`. The codes come in two groups:
   - INFRA_CODES: the API, network or server failed, so the model is not at fault. The evaluation does not score
     these runs and retries them on the next run (`is_infra_error()`).
   - every other code: the model's output was invalid. These runs count toward the invalid output rate.
   Codes are stored in result files, so never rename one; add a new one instead.

3. HTTP errors (app API): `HTTPException(status, detail)` with a plain-text `detail` (lower case, no final full
   stop), which the front end shows. Text that shows a run error to a person goes through `user_message()`.

Programming errors (an unknown tier or baseline method, a missing data file) are ordinary exceptions
(ValueError, RuntimeError) and are not run errors: they should stop the program, not be scored.
"""
from __future__ import annotations

import json

# ---- infrastructure codes (not the model's fault: not scored, retried)
API_ERROR = "api error"                 # the provider answered with an HTTP error (quota, 5xx, bad request)
CONNECTION_ERROR = "connection error"   # no answer from the provider (network, timeout)
OLLAMA_ERROR = "ollama error"           # the local Ollama server failed or is not running
TOO_SLOW = "too slow"                   # chat: the reply's time limit (chat.CHAT_DEADLINE_S) ran out
INFRA_CODES = (API_ERROR, CONNECTION_ERROR, OLLAMA_ERROR, TOO_SLOW)

# ---- model codes (invalid output: counted in the invalid output rate)
INVALID_FORECAST = "invalid forecast"   # submit_forecast was called but failed validation
NO_SUBMIT = "no submit_forecast call"   # the model stopped twice without submitting
TOO_MANY_TURNS = "too many turns"       # the turn limit was reached
REFUSAL = "refusal"                     # the model declined
MAX_TOKENS = "max_tokens"               # the reply hit the output token limit
NO_ANSWER = "no answer from the model"  # the provider returned no content (e.g. blocked by a safety filter)
INVALID_PERCENTILE = "invalid percentile answer"   # Study B: submit_percentile was called but failed validation
NO_SUBMIT_PERCENTILE = "no submit_percentile call"  # Study B: the model stopped twice without submitting

MODEL_CODES = (INVALID_FORECAST, NO_SUBMIT, TOO_MANY_TURNS, REFUSAL, MAX_TOKENS, NO_ANSWER, INVALID_PERCENTILE,
               NO_SUBMIT_PERCENTILE)
_ALL_CODES = sorted(INFRA_CODES + MODEL_CODES, key=len, reverse=True)   # longest first, so a prefix never wins

# Turn.stop (providers/loop.py) -> code
STOP_CODES = {"refusal": REFUSAL, "max_tokens": MAX_TOKENS, "no_answer": NO_ANSWER}


def run_error(code: str, detail: object = None) -> str:
    """`code` or `code: detail`."""
    assert code in INFRA_CODES or code in MODEL_CODES, code
    detail = "" if detail is None else str(detail).strip()
    return f"{code}: {detail}" if detail else code


def error_code(err: str | None) -> str | None:
    """The code at the start of a run error, or None. Also reads older texts such as 'api error 429: ...'."""
    if not isinstance(err, str):
        return None
    return next((c for c in _ALL_CODES if err.startswith(c)), None)


def is_infra_error(err: str | None) -> bool:
    return error_code(err) in INFRA_CODES


# What the chat panel shows a parent for a model code. Other errors are shown as they are.
_USER_MESSAGES = {
    REFUSAL: "the model declined to answer",
    MAX_TOKENS: "the reply was too long and was cut off",
    NO_ANSWER: "no answer from the model",
    TOO_MANY_TURNS: "the request needed too many steps; try asking for one thing at a time",
    TOO_SLOW: "the AI model took too long to answer. A local model can be very slow without a GPU: try again, "
              "ask for one thing at a time, or set a GEMINI_API_KEY in .env for a fast cloud model",
    OLLAMA_ERROR: "the local AI model (Ollama) did not answer in time or is not running; check that Ollama is "
                  "running and the model is pulled, or set a GEMINI_API_KEY in .env",
}


def user_message(err: str | None) -> str | None:
    if err is None:
        return None
    return _USER_MESSAGES.get(error_code(err), err)


# ---- tool errors
def tool_error(message: str) -> tuple[str, bool]:
    """A failed tool call: (result text for the model, is_error=True)."""
    return json.dumps({"error": message}), True


def tool_error_message(text: str) -> str:
    """The message of a tool error result (the text itself if it is not one)."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return text
    return str(data["error"]) if isinstance(data, dict) and "error" in data else text


def bad_arguments(e: Exception) -> tuple[str, bool]:
    """A tool called with missing or malformed arguments."""
    if isinstance(e, KeyError):
        return tool_error(f"missing argument: {e.args[0] if e.args else e}")
    return tool_error(f"bad arguments: {e}")
