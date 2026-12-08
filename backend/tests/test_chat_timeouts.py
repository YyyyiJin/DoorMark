"""A chat reply always ends: thinking off and an output limit on Ollama, and a time limit for the whole reply."""
from agents import chat
from agents.error_codes import TOO_SLOW, error_code, user_message
from agents.providers import Backend, ToolCall, Turn
from agents.providers.ollama_backend import OllamaBackend, _Http


class _Http400ThenOk:
    """Answers 400 'does not support thinking' while `think` is sent, like Ollama for a model without the switch."""

    def __init__(self):
        self.bodies = []

    def post(self, url, json=None):
        self.bodies.append(json)
        if "think" in json:
            return _Http._R(400, '{"error":"\\"llama3\\" does not support thinking"}')
        return _Http._R(200, '{"message": {"role": "assistant", "content": "hi"}}')


class _HttpOk:
    def __init__(self):
        self.bodies = []

    def post(self, url, json=None):
        self.bodies.append(json)
        return _Http._R(200, '{"message": {"role": "assistant", "content": "hi"}}')


def test_ollama_chat_turns_thinking_off_and_limits_output():
    http = _HttpOk()
    agent = chat.OllamaChat(http=http)
    conv = agent.backend.start("sys", [], [{"role": "user", "content": "hi"}])
    assert agent.backend.send(conv).text == "hi"
    body = http.bodies[0]
    assert body["think"] is False and body["options"]["num_predict"] == chat.CHAT_OLLAMA_MAX_TOKENS
    assert "tools" not in body


def test_ollama_model_without_thinking_switch_is_retried_without_it():
    http = _Http400ThenOk()
    b = OllamaBackend(model="llama3", http=http, think=False)
    assert b.send(b.start("sys", [], [{"role": "user", "content": "hi"}])).text == "hi"
    assert "think" in http.bodies[0] and "think" not in http.bodies[1] and b.think is None
    b.send(b.start("sys", [], [{"role": "user", "content": "again"}]))
    assert len(http.bodies) == 3   # remembered: no second 400


def test_forecast_agent_keeps_the_model_default():
    http = _HttpOk()
    b = OllamaBackend(http=http)
    b.send(b.start("sys", [], [{"role": "user", "content": "hi"}]))
    assert "think" not in http.bodies[0] and "num_predict" not in http.bodies[0]["options"]


class _SlowBackend(Backend):
    """Every call takes `step` seconds on a fake clock and asks for list_children."""
    model, errors, forced_answers = "slow", (OSError,), False

    def __init__(self, clock, step):
        self.clock, self.step, self.calls = clock, step, 0

    def start(self, system, tools, history):
        from agents.providers import Conversation
        return Conversation(system, tools, list(history))

    def send(self, conv):
        self.calls += 1
        self.clock[0] += self.step
        if conv.tools and conv.tools[0]["name"] == "classify_intent":
            return Turn(calls=[ToolCall("classify_intent", {"intents": ["growth_status"]})])
        return Turn(calls=[ToolCall("list_children", {})])

    def add_tool_results(self, conv, calls, results):
        conv.messages.append({"role": "user", "content": "results"})


def _fake_clock(monkeypatch, start=1000.0):
    clock = [start]
    monkeypatch.setattr(chat.time, "time", lambda: clock[0])
    return clock


def test_a_slow_model_gets_an_error_instead_of_thinking_for_ever(monkeypatch):
    clock = _fake_clock(monkeypatch)
    backend = _SlowBackend(clock, step=chat.CHAT_DEADLINE_S / 3 + 1)
    monkeypatch.setitem(chat.TOOLS, "list_children",
                        chat.ChatTool({"name": "list_children", "description": "", "input_schema": {}},
                                      lambda user, args: {"children": []}))
    res = chat.chat([{"role": "user", "content": "how is Emma?"}], {"id": 1}, runner=chat.ChatAgent(backend))
    assert error_code(res.error) == TOO_SLOW and "GEMINI_API_KEY" in user_message(res.error)
    assert backend.calls <= 3 < chat.MAX_TURNS   # stopped at the time limit, not at the turn limit


def test_the_intent_call_alone_can_use_up_the_time(monkeypatch):
    clock = _fake_clock(monkeypatch)
    backend = _SlowBackend(clock, step=chat.CHAT_DEADLINE_S + 1)
    res = chat.chat([{"role": "user", "content": "hi"}], {"id": 1}, runner=chat.ChatAgent(backend))
    assert error_code(res.error) == TOO_SLOW and backend.calls == 1


def test_ollama_errors_explain_what_to_check():
    assert "Ollama" in user_message("ollama error: timed out")


_SPEC = {"name": "save_child_fact", "description": "", "input_schema": {}}   # any offered tool


class _ClaimingBackend(_SlowBackend):
    """Says it saved something without a tool call; after the reminder it calls save_child_fact, then answers."""

    def __init__(self, clock):
        super().__init__(clock, step=0)
        self.seen = []

    def send(self, conv):
        self.calls += 1
        self.seen.append(list(conv.messages))
        if self.calls == 1:
            return Turn(text="I've saved that Emma was born at 34 weeks.")
        if self.calls == 2:
            return Turn(calls=[ToolCall("save_child_fact", {"child_id": 1, "kind": "birth", "text": "born at 34 weeks"})])
        return Turn(text="Saved: born at 34 weeks.")

    def add_user_text(self, conv, text):
        conv.messages.append({"role": "user", "content": text})


def test_a_reply_that_claims_a_save_without_a_tool_call_is_reminded_once(monkeypatch):
    saved = []
    monkeypatch.setitem(chat.TOOLS, "save_child_fact", chat.ChatTool(
        {"name": "save_child_fact", "description": "", "input_schema": {}},
        lambda user, args: saved.append(args) or {"saved": args, "_action": {"title": "Remembered", "detail": "x"}}))
    b = _ClaimingBackend([0.0])
    res = chat.ChatAgent(b).run([{"role": "user", "content": "Emma was born at 34 weeks"}], {"id": 1}, "sys",
                                tools=[_SPEC])
    assert b.calls == 3 and saved and res.actions[0]["title"] == "Remembered"
    assert b.seen[1][-1]["content"] == chat.UNSAVED_REMINDER
    # no tools offered (small talk): never reminded
    b2 = _ClaimingBackend([0.0])
    assert chat.ChatAgent(b2).run([{"role": "user", "content": "hi"}], {"id": 1}, "sys", tools=[]).reply.startswith("I've")
    assert b2.calls == 1


def test_feet_get_a_message_the_model_can_act_on():
    import pytest
    from web import units
    with pytest.raises(ValueError, match="feet: 3"):
        units.height_cm(3, "ft", 3)
    assert units.height_cm(1, "in", 3) == 94.0


class _LyingBackend(_ClaimingBackend):
    def send(self, conv):
        self.calls += 1
        return Turn(text="I called the save_child_fact tool and saved it.")


def test_a_second_false_claim_becomes_an_honest_not_saved():
    b = _LyingBackend([0.0])
    res = chat.ChatAgent(b).run([{"role": "user", "content": "Emma was born at 34 weeks"}], {"id": 1}, "sys",
                                tools=[_SPEC])
    assert b.calls == 2 and res.reply == chat.NOT_SAVED and not res.actions


def test_a_measurement_must_use_the_parents_numbers():
    written = chat.numbers_in(["Leo was 3 ft 1 in and 31 lb", "and 15,2 kg"])
    assert written == [3, 1, 31, 15.2]
    assert chat.unwritten_values({"height": {"value": 1, "unit": "in", "feet": 3},
                                  "weight": {"value": 31, "unit": "lb", "ounces": 0}}, written) == []
    assert chat.unwritten_values({"height": {"value": 105.2, "unit": "cm"}}, written) == [105.2]


class _CopyingBackend(_ClaimingBackend):
    """Copies an old measurement first; after the tool error, uses the parent's numbers."""

    def send(self, conv):
        self.calls += 1
        self.seen.append(list(conv.messages))
        if self.calls == 1:
            return Turn(calls=[ToolCall("add_measurement", {"child_id": 1, "date": "2024-01-01",
                                                            "height": {"value": 105.2, "unit": "cm"}})])
        if self.calls == 2:
            return Turn(calls=[ToolCall("add_measurement", {"child_id": 1, "date": "2024-01-01",
                                                            "height": {"value": 108, "unit": "cm"}})])
        return Turn(text="Saved 108 cm.")


def test_a_copied_old_measurement_is_refused_before_the_tool_runs(monkeypatch):
    ran = []
    monkeypatch.setitem(chat.TOOLS, "add_measurement", chat.ChatTool(
        {"name": "add_measurement", "description": "", "input_schema": {}},
        lambda user, args: ran.append(args["height"]["value"]) or {"saved": args}))
    results = []
    b = _CopyingBackend([0.0])
    b.add_tool_results = lambda conv, calls, res: results.append(res)
    res = chat.ChatAgent(b).run([{"role": "user", "content": "Emma was 108 cm today"}], {"id": 1}, "sys")
    assert ran == [108] and res.reply == "Saved 108 cm."
    assert results[0][0][1] and "105.2 is not a number the parent wrote" in results[0][0][0]


def test_ollama_thinks_only_when_the_reply_saves_data():
    agent = chat.OllamaChat(http=_HttpOk())
    agent.careful(True)
    assert agent.backend.think is True and agent.backend.num_predict == 4 * chat.CHAT_OLLAMA_MAX_TOKENS
    agent.careful(False)
    assert agent.backend.think is False and agent.backend.num_predict == chat.CHAT_OLLAMA_MAX_TOKENS
