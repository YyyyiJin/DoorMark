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
import re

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


# What the chat panel shows for an API answer, by HTTP status. The raw error goes along as the details.
_API_MESSAGES = (
    ((429,), "the AI service's free quota is used up for now (it allows only so many requests per minute and per "
             "day). Wait a minute and try again; the daily quota resets at midnight Pacific time"),
    ((500, 502, 503, 529), "the AI service is overloaded right now. This is on the provider's side, not in this "
                           "app; try again in a minute"),
    ((504,), "the AI service took too long to answer; try again in a minute"),
    ((401, 403), "the API key was rejected; check GEMINI_API_KEY (or ANTHROPIC_API_KEY) in .env"),
    ((404,), "the AI model is not available for this API key; set another model in .env"),
)
_BAD_KEY = re.compile(r"api[ _]key", re.I)
_WHY = {429: "out of free quota", 500: "busy", 502: "busy", 503: "busy", 504: "too slow", 404: "not available"}


def _why(reason: str) -> str:
    """'HTTP 503' / 'timeout' / 'no answer' (GeminiBackend.tried) -> a few words."""
    m = re.match(r"HTTP (\d{3})", reason)
    if m:
        return _WHY.get(int(m.group(1)), f"error {m.group(1)}")
    return "too slow" if reason == "timeout" else reason


def user_message(err: str | None) -> str | None:
    """Why a reply failed, in words a parent understands (the raw error is shown as details)."""
    if err is None:
        return None
    code = error_code(err)
    tried = re.search(r"\(models tried: (.+)\)\s*$", err)
    if tried:   # the chat moved through several models (Gemini) and every one failed
        reasons = [_why(r.split(" ", 1)[-1]) for r in tried.group(1).split(", ")]
        if set(reasons) == {_WHY[429]}:
            return _API_MESSAGES[0][1]
        counts = ", ".join(f"{reasons.count(r)} {r}" for r in dict.fromkeys(reasons))
        return (f"none of the {len(reasons)} AI models this app can use answered ({counts}). This is on the "
                "provider's side, not in this app; try again in a minute")
    if code == API_ERROR:
        status = re.search(r"HTTP (\d{3})", err)
        status = int(status.group(1)) if status else None
        if status == 400 and _BAD_KEY.search(err):
            return _API_MESSAGES[3][1]
        msg = next((m for codes, m in _API_MESSAGES if status in codes), None)
        if msg:
            return msg
        return "the AI service returned an error" + (f" (HTTP {status})" if status else "")
    if code == CONNECTION_ERROR:
        if re.search(r"time.?out", err, re.I):
            return "the AI service did not answer in time; try again in a minute"
        return "could not reach the AI service; check the internet connection and try again"
    return _USER_MESSAGES.get(code, err)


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
