"""The local-model connection the studies run on. A timeout or a server error must come back as an infra error (not
scored, retried on the next run), never as an invalid answer that would count against the model."""
import json
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agents.agent import OllamaGrowthAgent
from agents.error_codes import is_infra_error
from agents.providers import env
from agents.providers.ollama_backend import OllamaBackend, _Http, _ollama_host, ollama_digest

HIST = [{"age_months": 36.0, "height_cm": 96.0, "weight_kg": 14.5},
        {"age_months": 48.0, "height_cm": 103.5, "weight_kg": 16.4}]


@pytest.fixture
def server():
    """A local stand-in for Ollama: answers each request with the next (delay seconds, status, body)."""
    script = []

    class H(BaseHTTPRequestHandler):
        def _answer(self):
            if self.command == "POST":
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
            delay, status, body = script.pop(0) if script else (0, 200, "{}")
            time.sleep(delay)
            try:
                self.send_response(status)
                self.end_headers()
                self.wfile.write(body.encode())
            except OSError:   # the client gave up (timeout): nothing to send to
                pass

        do_GET = do_POST = _answer

        def log_message(self, *a):
            pass

    class Server(ThreadingHTTPServer):
        def server_bind(self):   # skip HTTPServer's host-name lookup (slow on some Macs)
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = "127.0.0.1", self.server_address[1]

    srv = Server(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", script
    srv.shutdown()
    srv.server_close()


def test_a_slow_model_is_an_infra_error_not_an_invalid_answer(server):
    host, script = server
    script.append((1.0, 200, "{}"))
    r = OllamaGrowthAgent(tier=1, host=host, http=_Http(timeout=0.2)).forecast("female", HIST, [60.0])
    assert not r.valid and r.error.startswith("ollama error") and "timed out" in r.error
    assert is_infra_error(r.error)   # the run skips it and the next run retries it (as on Dec 1)


def test_a_server_error_is_an_infra_error_with_its_status(server):
    host, script = server
    script.append((0, 500, '{"error": "model runner crashed"}'))
    r = OllamaGrowthAgent(tier=1, host=host, http=_Http(timeout=5)).forecast("female", HIST, [60.0])
    assert is_infra_error(r.error) and "HTTP 500" in r.error and "model runner crashed" in r.error


def test_no_server_at_all_is_an_infra_error():
    r = OllamaGrowthAgent(tier=1, host="http://127.0.0.1:9", http=_Http(timeout=1)).forecast("female", HIST, [60.0])
    assert not r.valid and is_infra_error(r.error)


class _OneReply:
    def __init__(self, message, **extra):
        self.reply, self.sent = {"message": message, **extra}, []

    def post(self, url, json):
        self.sent.append((url, json))
        reply = self.reply

        class R:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self):
                return reply
        return R()


def test_send_reads_tool_calls_in_every_shape_ollama_returns():
    msg = {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "compute_zscore", "arguments": {"sex": "male", "age_months": 48}}},
        {"function": {"name": "compute_zscore", "arguments": '{"sex": "female"}'}},   # JSON as text
        {"function": {"name": "submit_forecast", "arguments": "{not json"}},           # broken text: no arguments
        {"function": {"name": "submit_forecast", "arguments": ["a", "list"]}},
    ]}
    http = _OneReply(msg, prompt_eval_count=120, eval_count=None)
    b = OllamaBackend(model="qwen3:8b", host="localhost:11434", http=http)
    conv = b.start("system text", [{"name": "compute_zscore", "description": "d", "input_schema": {}}],
                   [{"role": "user", "content": "hi"}])
    turn = b.send(conv)
    assert [c.args for c in turn.calls] == [{"sex": "male", "age_months": 48}, {"sex": "female"}, {}, {}]
    assert (turn.input_tokens, turn.output_tokens, turn.served_model) == (120, 0, "qwen3:8b")
    url, body = http.sent[0]
    assert url == "http://localhost:11434/api/chat" and body["options"] == {"num_ctx": 16384}
    assert body["stream"] is False and body["messages"][0] == {"role": "system", "content": "system text"}
    assert conv.messages[-1] is msg   # the reply is kept for the next turn


def test_model_id_lookup(server, monkeypatch):
    host, script = server
    monkeypatch.setenv("OLLAMA_HOST", host)
    tags = {"models": [{"name": "qwen2.5:7b", "digest": "845dbda0ea48aa"},
                       {"name": "qwen3:8b", "model": "qwen3:8b", "digest": "500a1f067a9f1234"}]}
    script += [(0, 200, json.dumps(tags)), (0, 200, json.dumps(tags)), (0, 404, "no"), (0, 200, "not json")]
    assert ollama_digest("qwen3:8b") == "500a1f067a9f"
    assert ollama_digest("llama3:8b") is None
    assert ollama_digest("qwen3:8b") is None   # HTTP error
    assert ollama_digest("qwen3:8b") is None   # unreadable reply


def test_host_gets_a_scheme_and_loses_a_trailing_slash(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:11434/")
    assert _ollama_host() == "http://0.0.0.0:11434"
    assert _ollama_host("https://box:1/") == "https://box:1"


def test_dotenv_reads_keys_but_the_shell_wins(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# a comment\n\nexport TT_A=one\nTT_B = 'two'\nTT_C=\"three\"\nTT_EMPTY=\nnot a line\nTT_SHELL=file\n", encoding="utf-8")
    for k in ("TT_A", "TT_B", "TT_C", "TT_EMPTY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("TT_SHELL", "shell")
    env.load_dotenv(f)
    import os
    assert (os.environ["TT_A"], os.environ["TT_B"], os.environ["TT_C"]) == ("one", "two", "three")
    assert "TT_EMPTY" not in os.environ and os.environ["TT_SHELL"] == "shell"
    for k in ("TT_A", "TT_B", "TT_C"):
        monkeypatch.delenv(k)
    env.load_dotenv(tmp_path / "missing.env")   # no file: nothing happens


def test_a_forced_answer_is_sent_as_format_without_tools():
    from agents.providers.loop import ForcedAnswer
    from agents.providers.ollama_backend import json_answer
    schema = {"type": "object", "properties": {"z": {"type": "number"}}, "required": ["z"]}
    http = _OneReply({"role": "assistant", "content": '<think>hmm {not this}</think>\n{"z": 0.5}'})
    b = OllamaBackend(model="qwen3:8b", host="localhost:11434", http=http)
    conv = b.start("system text", [{"name": "compute_zscore", "description": "d", "input_schema": {}}],
                   [{"role": "user", "content": "hi"}])
    conv.force = ForcedAnswer("submit_x", schema, "answer now")
    turn = b.send(conv)
    _, body = http.sent[0]
    assert body["format"] == schema and "tools" not in body
    assert conv.messages[-2] == {"role": "user", "content": "answer now"}   # the note, then the reply
    assert [(c.name, c.args) for c in turn.calls] == [("submit_x", {"z": 0.5})]
    conv.force = None
    b.send(conv)
    assert "tools" in http.sent[1][1] and "format" not in http.sent[1][1]   # only the next call is forced
    assert json_answer("no json here") is None and json_answer("[1, 2]") is None and json_answer('{"a": 1') is None
