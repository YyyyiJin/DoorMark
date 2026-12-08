"""A local model through Ollama's /api/chat, over the standard library's HTTP client (no extra dependency)."""
from __future__ import annotations

import json
import os
import re

from agents.error_codes import OLLAMA_ERROR, run_error

from .loop import Backend, Conversation, ToolCall, Turn


OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("TINYTREND_OLLAMA_MODEL", "qwen3:8b")


class _Http:
    """Minimal JSON-over-HTTP client on the standard library (no extra dependency)."""

    class _R:
        def __init__(self, status, body):
            self.status_code, self._body = status, body

        def raise_for_status(self):
            if self.status_code >= 400:
                raise OSError(f"HTTP {self.status_code}: {self._body[:200]}")

        def json(self):
            return json.loads(self._body)

    def __init__(self, timeout: float = 600):
        self.timeout = timeout

    def _do(self, req):
        import urllib.error
        import urllib.request
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return self._R(r.status, r.read().decode())
        except urllib.error.HTTPError as e:
            return self._R(e.code, e.read().decode(errors="replace"))

    def post(self, url: str, json: dict):
        import json as js
        import urllib.request
        return self._do(urllib.request.Request(url, data=js.dumps(json).encode(),
                                               headers={"Content-Type": "application/json"}, method="POST"))

    def get(self, url: str):
        import urllib.request
        return self._do(urllib.request.Request(url, method="GET"))


def _ollama_host(host: str | None = None) -> str:
    host = (host or os.environ.get("OLLAMA_HOST", OLLAMA_HOST)).rstrip("/")
    return host if host.startswith("http") else "http://" + host


def ollama_digest(model: str, timeout: float = 3.0, http=None) -> str | None:
    """The model's ID as `ollama list` shows it (first 12 characters of the digest), or None if unknown."""
    try:
        r = (http or _Http(timeout=timeout)).get(f"{_ollama_host()}/api/tags")
        r.raise_for_status()
        for m in r.json().get("models") or []:
            if model in (m.get("name"), m.get("model")):
                return (m.get("digest") or "")[:12] or None
    except (OSError, ValueError):
        return None
    return None


def ollama_available(timeout: float = 1.5) -> bool:
    try:
        return _Http(timeout=timeout).get(f"{_ollama_host()}/api/tags").status_code == 200
    except OSError:
        return False


def json_answer(text: str) -> dict | None:
    """The JSON object in a constrained reply; any <think> block before it is dropped. None if there is none."""
    text = re.sub(r"(?s)<think>.*?</think>", "", text or "").strip()
    i, j = text.find("{"), text.rfind("}")
    try:
        v = json.loads(text[i:j + 1]) if 0 <= i < j else None
    except json.JSONDecodeError:
        return None
    return v if isinstance(v, dict) else None


class OllamaBackend(Backend):
    """Conversation.force is sent as Ollama's `format` (a JSON schema the reply is constrained to) with no tools."""
    errors = (OSError, json.JSONDecodeError)   # connection problems and HTTP errors (_Http raises OSError), bad JSON
    forced_answers = True

    def __init__(self, model: str | None = None, host: str | None = None, http=None, timeout: float = 600,
                 think: bool | None = None, num_predict: int | None = None):
        """`think`: Ollama's thinking switch for thinking models (qwen3...); None leaves the model's default (on).
        `num_predict`: at most this many output tokens per call, so a runaway generation ends."""
        self.model = model or os.environ.get("TINYTREND_OLLAMA_MODEL", OLLAMA_MODEL)
        self.host = _ollama_host(host)
        self.http = http or _Http(timeout=timeout)
        self.think, self.num_predict = think, num_predict

    def start(self, system, tools, history):
        decls = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                   "parameters": t["input_schema"]}} for t in tools]
        return Conversation(system, decls, [{"role": "system", "content": system}] + [dict(m) for m in history])

    def send(self, conv):
        body = {"model": self.model, "messages": conv.messages, "stream": False, "options": {"num_ctx": 16384}}
        if conv.tools:
            body["tools"] = conv.tools
        if self.num_predict:
            body["options"]["num_predict"] = self.num_predict
        if self.think is not None:
            body["think"] = self.think
        force = conv.force
        if force:
            conv.messages.append({"role": "user", "content": force.note})
            body = {**{k: v for k, v in body.items() if k != "tools"}, "format": force.schema}
        r = self.http.post(f"{self.host}/api/chat", json=body)
        if "think" in body and getattr(r, "status_code", 200) == 400 and "think" in str(getattr(r, "_body", "")):
            self.think = None   # a model without a thinking switch: send without it from now on
            r = self.http.post(f"{self.host}/api/chat", json={k: v for k, v in body.items() if k != "think"})
        r.raise_for_status()
        data = r.json()
        msg = data.get("message") or {}
        conv.messages.append(msg)
        calls = []
        if force:   # the answer is the reply's text; unreadable JSON gives a turn without calls
            args = json_answer(msg.get("content") or "")
            calls = [ToolCall(force.name, args)] if args is not None else []
        for c in [] if force else msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append(ToolCall(fn.get("name"), args if isinstance(args, dict) else {}))
        return Turn(calls=calls, text=msg.get("content") or "", served_model=self.model,
                    input_tokens=data.get("prompt_eval_count", 0) or 0, output_tokens=data.get("eval_count", 0) or 0)

    def add_tool_results(self, conv, calls, results):
        for c, (text, _) in zip(calls, results):
            conv.messages.append({"role": "tool", "tool_name": c.name, "content": text})

    def add_user_text(self, conv, text):
        conv.messages.append({"role": "user", "content": text})

    def describe_error(self, e):
        return run_error(OLLAMA_ERROR, e)
