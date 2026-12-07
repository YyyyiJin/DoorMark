"""Chat assistant: tools act on the logged-in account through the app's own API; the loop works on every provider."""
import importlib
import json
import os
import sys
import tempfile
from types import SimpleNamespace as NS

from starlette.testclient import TestClient

from test_accounts import query_one


def _fresh_app(tmp):
    os.environ["TINYTREND_DB"] = os.path.join(tmp, "app.db")
    try:
        for m in ("app", "web", "web.storage", "web.accounts", "web.api", "web.chat_store", "web.chat_api"):   # storage reads TINYTREND_DB at import; drop the "web" package too, or "from web import storage" returns the old module
            sys.modules.pop(m, None)
        return importlib.import_module("app")
    finally:
        os.environ.pop("TINYTREND_DB")


# Script shared by the fake providers: list children, add a measurement to the first one, then answer.
def _next_step(n_done, last_result):
    if n_done == 0:
        return [("list_children", {})]
    if n_done == 1:
        kid = last_result["children"][0]
        return [("add_measurement", {"child_id": kid["id"], "date": "2023-06-01", "height": {"value": 98.5, "unit": "cm"}, "weight": {"value": 15.2, "unit": "kg"}})]
    return "Saved: 98.5 cm and 15.2 kg on 2023-06-01."


INTENT = {"intents": ["record_data"]}   # what the fakes answer to the intent classifier


def _is_classifier(names):
    return "classify_intent" in names


class FakeAnthropic:
    def __init__(self):
        self.calls = []
        self.beta = NS(messages=self)

    def create(self, **kw):
        self.calls.append(kw)
        if _is_classifier({t["name"] for t in kw.get("tools", [])}):
            return NS(content=[NS(type="tool_use", name="classify_intent", input=INTENT, id="c0")],
                      stop_reason="tool_use", model=kw["model"])
        msgs = kw["messages"]
        n = sum(1 for m in msgs if m["role"] == "assistant" and isinstance(m["content"], list))
        last = json.loads(msgs[-1]["content"][0]["content"]) if n else None
        step = _next_step(n, last)
        if isinstance(step, str):
            return NS(content=[NS(type="text", text=step)], stop_reason="end_turn", model=kw["model"])
        return NS(content=[NS(type="tool_use", name=a, input=b, id=f"t{n}") for a, b in step],
                  stop_reason="tool_use", model=kw["model"])


class FakeOllamaHttp:
    def post(self, url, json=None):
        import json as js
        if "format" in json:   # the intent classifier asks for constrained JSON
            return NS(raise_for_status=lambda: None, json=lambda: {"message": {"role": "assistant",
                                                                               "content": js.dumps(INTENT)}})
        msgs = json["messages"]
        tool_msgs = [m for m in msgs if m["role"] == "tool"]
        step = _next_step(len(tool_msgs), js.loads(tool_msgs[-1]["content"]) if tool_msgs else None)
        msg = ({"role": "assistant", "content": step} if isinstance(step, str) else
               {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": a, "arguments": js.dumps(b)}}
                                                                    for a, b in step]})
        return NS(raise_for_status=lambda: None, json=lambda: {"message": msg})


class FakeGeminiModels:
    def generate_content(self, model, contents, config):
        from google.genai import types as T
        names = {d.name for t in config.tools or [] for d in t.function_declarations}
        if _is_classifier(names):
            fc = T.FunctionCall(name="classify_intent", args=INTENT)
            content = T.Content(role="model", parts=[T.Part(function_call=fc)])
            return NS(candidates=[NS(content=content)], function_calls=[fc], model_version=model)
        assert "list_children" in names
        n = sum(1 for c in contents if c.role == "model" and any(p.function_call for p in c.parts))
        last = contents[-1].parts[0].function_response.response if n else None
        step = _next_step(n, last)
        if isinstance(step, str):
            content = T.Content(role="model", parts=[T.Part.from_text(text=step)])
            return NS(candidates=[NS(content=content)], function_calls=None, model_version=model)
        fcs = [T.FunctionCall(name=a, args=b) for a, b in step]
        content = T.Content(role="model", parts=[T.Part(function_call=fc) for fc in fcs])
        return NS(candidates=[NS(content=content)], function_calls=fcs, model_version=model)


def _setup(tmp):
    mod = _fresh_app(tmp)
    c = TestClient(mod.app)
    c.post("/api/auth/signup", json={"username": "ann", "password": "secret-pass"})
    kid = c.post("/api/children", json={"name": "Emma", "sex": "female", "birth_date": "2020-01-01"}).json()
    return mod, c, kid


def test_chat_adds_measurement_on_every_provider():
    from agents import chat
    from agents.agent import RateLimiter
    runners = {
        "anthropic": lambda: chat.AnthropicChat(client=FakeAnthropic()),
        "ollama": lambda: chat.OllamaChat(http=FakeOllamaHttp()),
        "gemini": lambda: chat.GeminiChat(client=NS(models=FakeGeminiModels()), limiter=RateLimiter(0)),
    }
    for name, make in runners.items():
        with tempfile.TemporaryDirectory() as tmp:
            mod, c, kid = _setup(tmp)
            mod.chat_api.has_credentials = lambda: True
            mod.chatmod.make_chat = make
            r = c.post("/api/chat", json={"messages": [{"role": "user", "content": "Emma is 98.5 cm and 15.2 kg"}],
                                          "child_id": kid["id"]})
            assert r.status_code == 200, (name, r.text)
            body = r.json()
            assert body["error"] is None, name
            assert body["intents"] == ["record_data"], name
            assert body["reply"].startswith("Saved"), name
            assert body["changed_children"] == [kid["id"]]
            assert body["actions"][0]["title"] == "Measurement added"
            assert "98.5 cm" in body["actions"][0]["detail"] and "[Done:" in body["memo"]
            recs = c.get(f"/api/children/{kid['id']}/records").json()
            assert [(x["height_cm"], x["weight_kg"]) for x in recs] == [(98.5, 15.2)]


def test_chat_tools_are_per_account_and_validated():
    from agents import chat
    with tempfile.TemporaryDirectory() as tmp:
        mod, c, kid = _setup(tmp)
        ann = query_one(mod, "SELECT * FROM users WHERE username='ann'")
        bob_c = TestClient(mod.app)
        bob_c.post("/api/auth/signup", json={"username": "bob", "password": "bob-pass-1"})
        bob = query_one(mod, "SELECT * FROM users WHERE username='bob'")
        # bob's chat cannot see or change ann's child
        assert json.loads(chat.run_chat_tool("list_children", {}, bob)[0]) == {"children": []}
        text, err, action = chat.run_chat_tool("add_measurement", {"child_id": kid["id"], "date": "2023-01-01",
                                                                   "height": {"value": 95, "unit": "cm"}}, bob)
        assert err and "not found" in text and action is None
        # the API's validation applies: before birth, implausible values, unknown tools
        text, err, _ = chat.run_chat_tool("add_measurement", {"child_id": kid["id"], "date": "2019-01-01",
                                                              "height": {"value": 95, "unit": "cm"}}, ann)
        assert err and "before the birth date" in text
        text, err, _ = chat.run_chat_tool("add_measurement", {"child_id": kid["id"], "date": "2023-01-01",
                                                              "height": {"value": 900, "unit": "cm"}}, ann)
        assert err and "height_cm" in text
        assert chat.run_chat_tool("delete_child", {"child_id": kid["id"]}, ann)[1]
        # a correction keeps the fields that were not given
        _, _, a = chat.run_chat_tool("add_measurement", {"child_id": kid["id"], "date": "2023-01-01",
                                                         "height": {"value": 95, "unit": "cm"}, "weight": {"value": 14, "unit": "kg"}}, ann)
        rid = query_one(mod, "SELECT id FROM records")[0]
        text, err, a = chat.run_chat_tool("update_measurement", {"record_id": rid, "height": {"value": 95.5, "unit": "cm"}}, ann)
        assert not err and a["title"] == "Measurement updated"
        assert json.loads(text)["saved"]["weight_kg"] == 14
        assert not chat.run_chat_tool("get_forecast", {"child_id": kid["id"]}, ann)[1]
        _, err, a = chat.run_chat_tool("update_child", {"child_id": kid["id"], "name": "Emmy"}, ann)
        assert not err and a["detail"].startswith("Emmy · girl")


def test_chat_endpoint_needs_login_and_model():
    with tempfile.TemporaryDirectory() as tmp:
        mod, c, kid = _setup(tmp)
        msg = {"messages": [{"role": "user", "content": "hi"}]}
        assert TestClient(mod.app).post("/api/chat", json=msg).status_code == 401
        mod.chat_api.has_credentials = lambda: False
        assert c.post("/api/chat", json=msg).status_code == 503
        mod.chat_api.has_credentials = lambda: True
        bad = {"messages": [{"role": "assistant", "content": "hi"}]}
        assert c.post("/api/chat", json=bad).status_code == 422


def test_chat_prompt_lists_children_and_thinking_is_off():
    from agents import chat
    with tempfile.TemporaryDirectory() as tmp:
        mod, c, kid = _setup(tmp)
        mod.chat_api.has_credentials = lambda: True
        fake = FakeAnthropic()
        mod.chatmod.make_chat = lambda: chat.AnthropicChat(client=fake, thinking=False)
        c.post("/api/chat", json={"messages": [{"role": "user", "content": "add 98.5 cm"}]})
        first = fake.calls[1]   # calls[0] is the intent classifier
        assert fake.calls[0]["tools"][0]["name"] == "classify_intent"
        assert f"id {kid['id']}: Emma, female, born 2020-01-01" in first["system"]
        assert "thinking" not in first


def test_gemini_chat_is_fast_by_default():
    """The chat uses its own model, rate limit and short retries, not the evaluation's minutes of back-off."""
    from agents import chat
    waits = []
    b = chat.GeminiChat(client=object()).backend
    assert b.model == chat.CHAT_GEMINI_MODEL and b.retries == 1 and b.limiter is chat._CHAT_LIMITER
    real, chat.time.sleep = chat.time.sleep, waits.append
    try:
        b.sleep(120)
    finally:
        chat.time.sleep = real
    assert waits == [chat.CHAT_GEMINI_MAX_WAIT_S]
