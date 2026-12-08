"""Chat intents (which prompt and tools a reply gets) and chat memory (summary, recent messages, child facts)."""
import json
import tempfile
from types import SimpleNamespace as NS

from starlette.testclient import TestClient

from agents import chat, chat_intents as CI, chat_memory as CM
from agents.chat_prompts import DATA_RULES, NO_TOOLS, SECTIONS, system_prompt
from agents.providers import Backend, ToolCall, Turn
from test_accounts import query_one
from test_chat import _setup


# ------------------------------------------------------------------ intents
def test_parse_reads_the_tool_call_or_names_in_text():
    call = ToolCall("classify_intent", {"intents": ["worried", "growth_status", "small_talk"]})
    assert CI.parse([call], "") == ["worried", "growth_status"]               # at most two
    assert CI.parse([ToolCall("classify_intent", {"intents": "off_topic"})], "") == ["off_topic"]
    assert CI.parse([], "<think>maybe small_talk</think> health_symptoms, worried") == ["health_symptoms", "worried"]
    assert CI.parse([ToolCall("classify_intent", {"intents": ["nonsense"]})], "") is None
    assert CI.parse([], "I am not sure") is None


class _Backend(Backend):
    model, errors = "fake", (OSError,)

    def __init__(self, turn=None, fail=False, forced=False):
        self.turn, self.fail, self.forced_answers, self.seen = turn, fail, forced, []

    def start(self, system, tools, history):
        return NS(system=system, tools=tools, messages=list(history), force=None)

    def send(self, conv):
        self.seen.append(conv)
        if self.fail:
            raise OSError("down")
        return self.turn


def test_classify_sends_the_context_and_falls_back_on_errors():
    b = _Backend(Turn(calls=[ToolCall("classify_intent", {"intents": ["record_data"]})]))
    hist = [{"role": "user", "content": "Add Emma"}, {"role": "assistant", "content": "What height?\n[Done: x]"},
            {"role": "user", "content": "98 cm"}]
    assert CI.classify(b, hist) == ["record_data"]
    text = b.seen[0].messages[0]["content"]
    assert "Assistant: What height?" in text and "[Done" not in text and text.index("98 cm") > text.index("What")
    assert b.seen[0].force is None and b.seen[0].tools[0]["name"] == "classify_intent"
    forced = _Backend(Turn(calls=[ToolCall("classify_intent", {"intents": ["worried"]})]), forced=True)
    assert CI.classify(forced, hist) == ["worried"] and forced.seen[0].force.schema["required"] == ["intents"]
    assert CI.classify(_Backend(fail=True), hist) is None


def test_prompt_and_tools_follow_the_intents():
    kids = [{"id": 1, "name": "Emma", "sex": "female", "birth_date": "2020-01-01", "n_measurements": 0,
             "latest": None, "facts": [{"id": 7, "kind": "parents_height", "text": "mother 158 cm"}]}]
    hello = system_prompt(None, kids, ["small_talk"], tools=False, memory="The parent asked about sleep.")
    assert SECTIONS["small_talk"] in hello and NO_TOOLS in hello and DATA_RULES not in hello
    assert SECTIONS["worried"] not in hello
    assert "fact 7 (parents_height): mother 158 cm" in hello and "The parent asked about sleep." in hello
    worried = system_prompt(None, kids, ["worried", "health_symptoms"])
    assert SECTIONS["worried"] in worried and SECTIONS["health_symptoms"] in worried and DATA_RULES in worried
    assert SECTIONS["forecast_question"] not in worried
    full = system_prompt(None, kids, None)   # classification failed: every section that uses tools
    assert all(SECTIONS[n] in full for n in ("record_data", "forecast_question", "worried", "health_symptoms"))
    assert SECTIONS["small_talk"] not in full
    assert not CI.needs_tools(["small_talk"]) and not CI.needs_tools(["off_topic", "app_help"])
    assert CI.needs_tools(["small_talk", "record_data"]) and CI.needs_tools(None)


class FakeAgent:
    """Stands in for ChatAgent: a fixed intent, records what each reply got, answers with a scripted text."""

    def __init__(self, intents=("growth_status",), reply="Hello **there**", tool_call=None, summary="S1"):
        self.intents, self.reply, self.tool_call, self.summary = intents, reply, tool_call, summary
        self.runs, self.summaries = [], []

    def classify(self, history):
        return list(self.intents) if self.intents else None

    def run(self, history, user, system, tools=None, deadline=None, saving=True):
        self.runs.append({"history": history, "system": system, "tools": tools})
        res = chat.ChatResult(reply=self.reply)
        if self.tool_call:
            text, err, action = chat.run_chat_tool(*self.tool_call, user)
            res.tool_calls, res.actions = 1, [action] if action else []
        return res

    def summarise(self, summary, messages):
        self.summaries.append((summary, messages))
        return self.summary


def test_small_talk_gets_no_tools_and_markdown_is_removed():
    a = FakeAgent(intents=["small_talk"])
    res = chat.chat([{"role": "user", "content": "hi"}], {"id": 1}, runner=a, children=[])
    assert a.runs[0]["tools"] == [] and res.intents == ["small_talk"] and res.reply == "Hello there"
    assert chat.plain_text("Great news 😊! Keep going 🌱\nok ✨") == "Great news ! Keep going\nok"
    zh = FakeAgent(intents=["worried"])
    chat.chat([{"role": "user", "content": "我很担心她长不高"}], {"id": 1}, runner=zh, children=[])
    assert "English" not in zh.runs[0]["system"] and "language" not in zh.runs[0]["system"]   # English by default
    b = FakeAgent(intents=None)
    assert chat.chat([{"role": "user", "content": "hi"}], {"id": 1}, runner=b).intents is None
    assert b.runs[0]["tools"] is None   # unknown: all tools


# ------------------------------------------------------------------ memory
def _app(tmp, agent):
    mod, c, kid = _setup(tmp)
    mod.chat_api.has_credentials = lambda: True
    mod.chatmod.make_chat = lambda: agent
    return mod, c, kid


def _say(c, text, kid=None):
    r = c.post("/api/chat", json={"messages": [{"role": "user", "content": text}], "child_id": kid})
    assert r.status_code == 200, r.text
    return r.json()


def test_the_server_remembers_the_conversation():
    agent = FakeAgent()
    with tempfile.TemporaryDirectory() as tmp:
        mod, c, kid = _app(tmp, agent)
        assert _say(c, "How tall is Emma?")["intents"] == ["growth_status"]
        _say(c, "And her weight?")
        assert [m["content"] for m in agent.runs[1]["history"]] == ["How tall is Emma?", "Hello there",
                                                                     "And her weight?"]
        shown = c.get("/api/chat/history").json()["messages"]
        assert [m.get("text") or m.get("reply") for m in shown] == ["How tall is Emma?", "Hello there",
                                                                    "And her weight?", "Hello there"]
        # another account has its own, empty memory
        bob = TestClient(mod.app)
        bob.post("/api/auth/signup", json={"username": "bob", "password": "bob-pass-1"})
        assert bob.get("/api/chat/history").json()["messages"] == []
        assert TestClient(mod.app).get("/api/chat/history").status_code == 401


def test_twenty_rounds_are_compressed_and_child_facts_are_not(monkeypatch):
    monkeypatch.setattr(CM, "COMPRESS_AT_ROUNDS", 4)
    agent = FakeAgent()
    with tempfile.TemporaryDirectory() as tmp:
        mod, c, kid = _app(tmp, agent)
        ann = query_one(mod, "SELECT * FROM users WHERE username='ann'")
        text, err, action = chat.run_chat_tool("save_child_fact", {"child_id": kid["id"], "kind": "parents_height",
                                                                   "text": "mother 158 cm, father 172 cm"}, ann)
        assert not err and action["title"] == "Remembered"
        for i in range(3):
            _say(c, f"question {i}")
        assert agent.summaries == []                      # 3 rounds: nothing compressed yet
        _say(c, "question 3")                             # the 4th round: all but the last KEEP_ROUNDS are folded
        old_summary, folded = agent.summaries[0]
        assert old_summary == "" and [m["content"] for m in folded if m["role"] == "user"] == ["question 0", "question 1"]
        _say(c, "question 4")
        last = agent.runs[-1]
        assert "S1" in last["system"] and "mother 158 cm, father 172 cm" in last["system"]
        assert [m["content"] for m in last["history"] if m["role"] == "user"] == ["question 2", "question 3", "question 4"]
        # the panel still shows the whole conversation; New conversation empties it and folds the rest
        assert len(c.get("/api/chat/history").json()["messages"]) == 10
        agent.summary = "S2"
        assert c.post("/api/chat/new").json() == {"ok": True}
        assert c.get("/api/chat/history").json()["messages"] == []
        assert agent.summaries[-1][0] == "S1"
        _say(c, "hello again")
        assert "S2" in agent.runs[-1]["system"] and agent.runs[-1]["history"] == [{"role": "user", "content": "hello again"}]
        assert "mother 158 cm" in agent.runs[-1]["system"]   # facts survive every compression


def test_a_failed_summary_keeps_the_messages(monkeypatch):
    monkeypatch.setattr(CM, "COMPRESS_AT_ROUNDS", 2)
    agent = FakeAgent(summary=None)
    with tempfile.TemporaryDirectory() as tmp:
        mod, c, kid = _app(tmp, agent)
        for i in range(3):
            _say(c, f"q{i}")
        assert agent.summaries and [m["content"] for m in agent.runs[-1]["history"] if m["role"] == "user"] == \
            ["q0", "q1", "q2"]


def test_child_fact_tools_are_per_account():
    with tempfile.TemporaryDirectory() as tmp:
        mod, c, kid = _setup(tmp)
        ann = query_one(mod, "SELECT * FROM users WHERE username='ann'")
        TestClient(mod.app).post("/api/auth/signup", json={"username": "bob", "password": "bob-pass-1"})
        bob = query_one(mod, "SELECT * FROM users WHERE username='bob'")
        text, err, _ = chat.run_chat_tool("save_child_fact", {"child_id": kid["id"], "kind": "birth",
                                                              "text": "born at 34 weeks"}, ann)
        fid = json.loads(text)["saved"]["id"]
        kids = json.loads(chat.run_chat_tool("list_children", {}, ann)[0])["children"]
        assert kids[0]["facts"] == [{"id": fid, "kind": "birth", "text": "born at 34 weeks"}]
        assert chat.run_chat_tool("save_child_fact", {"child_id": kid["id"], "kind": "birth", "text": "x"}, bob)[1]
        assert chat.run_chat_tool("save_child_fact", {"child_id": kid["id"], "kind": "gossip", "text": "x"}, ann)[1]
        text, err, _ = chat.run_chat_tool("forget_child_fact", {"fact_id": fid}, bob)
        assert err and "not found" in text
        assert not chat.run_chat_tool("forget_child_fact", {"fact_id": fid}, ann)[1]
        assert json.loads(chat.run_chat_tool("list_children", {}, ann)[0])["children"][0]["facts"] == []
