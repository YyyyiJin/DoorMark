"""The Gemini chat moves to another model when one is busy, out of quota, unavailable or too slow, and a failed
reply says why in words a parent understands."""
import tempfile
from types import SimpleNamespace as NS

import httpx
from google.genai import errors
from google.genai import types as T
from starlette.testclient import TestClient

from agents import chat
from agents.agent import RateLimiter
from agents.error_codes import user_message
from agents.providers import gemini_backend as gb
from tests.test_chat import _fresh_app


def _err(code, message):
    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"code": code, "message": message, "status": "X"}})


class _Models:
    """Fails with `failures[model]` (an exception, or a list of them used in turn); otherwise answers 'hi'."""

    def __init__(self, failures):
        self.failures, self.calls = failures, []

    def generate_content(self, model, contents, config):
        self.calls.append((model, contents))
        f = self.failures.get(model)
        if isinstance(f, list):
            f = f.pop(0) if f else None
        if f is not None:
            raise f
        content = T.Content(role="model", parts=[T.Part.from_text(text="hi")])
        return NS(candidates=[NS(content=content)], function_calls=None, model_version=model, usage_metadata=None)


def _backend(models, fallbacks=("b", "c"), clock=lambda: 1000.0):
    return gb.GeminiBackend(model="a", client=NS(models=models), limiter=RateLimiter(0), retries=1,
                            sleep=lambda s: None, thinking=True, priority=True, fallbacks=fallbacks, clock=clock)


def setup_function():
    gb._cooling.clear()


def test_busy_model_moves_to_the_next_at_once_and_is_tried_last_next_time():
    models = _Models({"a": _err(503, "high demand"), "b": _err(429, "quota")})
    b = _backend(models)
    turn = b.send(b.start("sys", [], [{"role": "user", "content": "x"}]))
    assert turn.text == "hi" and turn.served_model == "c"
    assert [m for m, _ in models.calls] == ["a", "b", "c"]
    assert b.tried == [("a", "HTTP 503"), ("b", "HTTP 429")]
    assert _backend(_Models({})).chain == ["c", "a", "b"]   # the next reply starts on the model that worked
    assert _backend(_Models({}), clock=lambda: 1000.0 + gb.FALLBACK_COOL_S + 1).chain == ["a", "b", "c"]


def test_timeout_and_unavailable_model_also_move_on():
    models = _Models({"a": httpx.ReadTimeout("timed out"), "b": _err(404, "not found")})
    b = _backend(models)
    assert b.send(b.start("sys", [], [{"role": "user", "content": "x"}])).served_model == "c"
    assert b.tried == [("a", "timeout"), ("b", "HTTP 404")]


def test_every_model_failing_says_which_were_tried():
    models = _Models({m: _err(503, "high demand") for m in "abc"})
    b = _backend(models)
    try:
        b.send(b.start("sys", [], [{"role": "user", "content": "x"}]))
        raise AssertionError("expected an error")
    except errors.APIError as e:
        text = b.describe_error(e)
    assert len(models.calls) == 3   # no waiting and retrying once every model has failed
    assert text.startswith("api error: HTTP 503") and "models tried: a HTTP 503, b HTTP 503, c HTTP 503" in text
    assert user_message(text).startswith("none of the 3 AI models this app can use answered (3 busy)")


def test_mixed_failures_are_summed_up_and_quota_alone_says_quota():
    text = ("api error: HTTP 429: quota (models tried: a HTTP 503, b HTTP 503, c HTTP 504, d timeout, "
            "e HTTP 429)")
    assert "(2 busy, 2 too slow, 1 out of free quota)" in user_message(text)
    assert "free quota is used up" in user_message("api error: HTTP 429: q (models tried: a HTTP 429, b HTTP 429)")


def test_httpx2_timeout_is_caught_and_moves_on():
    """google-genai sends with httpx2 when it is installed; its timeout must not crash the request."""
    import httpx2
    models = _Models({"a": httpx2.ReadTimeout("The read operation timed out")})
    b = _backend(models)
    assert b.send(b.start("sys", [], [{"role": "user", "content": "x"}])).served_model == "b"
    lone = gb.GeminiBackend(model="a", client=NS(models=_Models({"a": httpx2.ReadTimeout("t")})),
                            limiter=RateLimiter(0), retries=0)
    assert any(isinstance(httpx2.ReadTimeout("t"), e) for e in lone.errors)   # the loop turns it into an error


def test_earlier_signatures_are_replaced_after_a_switch():
    models = _Models({"a": _err(503, "busy")})
    b = _backend(models)
    conv = b.start("sys", [], [{"role": "user", "content": "x"}])
    fc = T.Part(function_call=T.FunctionCall(name="list_children", args={}), thought_signature=b"from-a")
    conv.messages.append(T.Content(role="model", parts=[fc]))
    b.send(conv)
    assert fc.thought_signature == gb._SKIP_SIGNATURE


def test_without_fallbacks_the_evaluation_still_waits_and_retries():
    models = _Models({"a": [_err(503, "busy")]})
    waits = []
    b = gb.GeminiBackend(model="a", client=NS(models=models), limiter=RateLimiter(0), retries=1, sleep=waits.append)
    assert b.send(b.start("sys", [], [{"role": "user", "content": "x"}])).text == "hi"
    assert len(waits) == 1 and [m for m, _ in models.calls] == ["a", "a"]


def test_chat_uses_the_fallback_models_by_default():
    b = chat.GeminiChat(client=object()).backend
    assert b.chain == [chat.CHAT_GEMINI_MODEL, *chat.CHAT_GEMINI_FALLBACKS]


def test_failure_reasons_for_parents():
    assert "quota" in user_message("api error: HTTP 429: You exceeded your current quota")
    assert "overloaded" in user_message("api error: HTTP 503: This model is currently experiencing high demand")
    assert "too long" in user_message("api error: HTTP 504: Deadline expired")
    assert "API key" in user_message("api error: HTTP 400: API key not valid. Please pass a valid API key.")
    assert "API key" in user_message("api error: HTTP 403: permission denied")
    assert "not available" in user_message("api error: HTTP 404: model not found")
    assert "in time" in user_message("connection error: ReadTimeout: timed out")
    assert "internet" in user_message("connection error: ConnectError: [Errno 11001] getaddrinfo failed")
    assert user_message("api error: HTTP 418: teapot") == "the AI service returned an error (HTTP 418)"


def test_chat_panel_gets_the_reason_and_the_details():
    with tempfile.TemporaryDirectory() as tmp:
        mod = _fresh_app(tmp)
        c = TestClient(mod.app)
        c.post("/api/auth/signup", json={"username": "ann", "password": "secret-pass"})
        mod.chat_api.has_credentials = lambda: True
        models = _Models({m: _err(503, "high demand") for m in ("a", "b")})
        mod.chatmod.make_chat = lambda: chat.GeminiChat(client=NS(models=models), model="a", fallbacks=("b",),
                                                        limiter=RateLimiter(0))
        body = c.post("/api/chat", json={"messages": [{"role": "user", "content": "Hi"}]}).json()
        assert body["reply"] == "" or body["reply"] is None
        assert "none of the 2 AI models" in body["error"]
        assert "HTTP 503" in body["error_detail"] and "models tried" in body["error_detail"]
