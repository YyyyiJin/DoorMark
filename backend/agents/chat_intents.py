"""Intent recognition for the chat: what the parent's latest message is about, decided before the reply.

One short model call classifies the message into at most two intents (`classify`). The reply then gets the base
prompt plus only the instructions for those intents (chat_prompts.py) and only the tools they need (`tools_for`):
small talk and off-topic questions get no tools at all, so the model cannot wander into the child's data.

If the classification fails (an API error, no usable answer, an unknown name), `classify` returns None and the reply
uses every section and every tool, exactly as before intents existed.
"""
from __future__ import annotations

import re

from agents.providers import Backend, ForcedAnswer

# name -> (what it covers, for the classifier; whether the reply gets tools)
INTENTS: dict[str, tuple[str, bool]] = {
    "small_talk": ("greetings, thanks, goodbyes, 'are you there', chit-chat with no request", False),
    "off_topic": ("anything not about the parent's children, their family's growth or this app: weather, news, "
                  "homework, coding, recipes", False),
    "app_help": ("how to use tinyTrend: what a page, chart, button or tab does, what the app can do", False),
    "record_data": ("add or correct a child or a measurement, give a new height or weight, or share a lasting fact "
                    "about a child (parents' heights, premature birth, a diagnosis, a medicine)", True),
    "growth_status": ("a neutral question about a child's measurements or percentiles now or in the past", True),
    "forecast_question": ("future height or weight, the forecast, why the forecast says what it says, how sure "
                          "it is", True),
    "worried": ("the parent sounds worried, anxious, guilty or upset about growth, a percentile, a forecast or a "
                "comparison with other children", True),
    "health_symptoms": ("illness, symptoms or health problems: fever, not eating, tiredness, pain, weight loss, "
                        "medicines, delayed development", True),
}
NAMES = list(INTENTS)
MAX_INTENTS = 2
CONTEXT_MESSAGES = 4      # the latest messages the classifier reads (a "yes" needs the question before it)
CLIP = 600                # characters per message

_SCHEMA = {"type": "object", "properties": {"intents": {
    "type": "array", "items": {"type": "string", "enum": NAMES}, "minItems": 1, "maxItems": MAX_INTENTS}},
    "required": ["intents"], "additionalProperties": False}
SPEC = {"name": "classify_intent", "description": "Report the intents of the parent's last message.",
        "input_schema": _SCHEMA}

SYSTEM = ("You route messages in tinyTrend, an app where parents record their children's height and weight and see "
          "growth percentiles and forecasts. Classify the parent's LAST message into one or, only if it clearly has "
          "two parts, two of these intents:\n"
          + "\n".join(f"- {n}: {d}" for n, (d, _) in INTENTS.items())
          + "\nRules: a fact about the family or the child's history (the parents' heights, birth, an illness, "
            "a medicine, what a doctor said) is record_data, never off_topic or small_talk, even said in passing; "
            "a question about what the parent told the assistant before is growth_status; worry beats a neutral question (a worried parent asking a percentile is worried, maybe with "
            "growth_status); any symptom or illness adds health_symptoms; a short reply such as 'yes' or a number "
            "continues the assistant's last question, so classify it by that question. Call classify_intent once; "
            "do not answer the parent.")


def _transcript(history: list[dict]) -> str:
    lines = []
    for m in history[-CONTEXT_MESSAGES:]:
        who = "Parent" if m["role"] == "user" else "Assistant"
        text = str(m["content"]).split("\n[Done:")[0]          # the memo's action list is not part of the words
        lines.append(f"{who}: {text[:CLIP]}")
    return "Conversation (latest last):\n" + "\n".join(lines) + "\n\nClassify the parent's last message."


def parse(calls, text: str) -> list[str] | None:
    """The intents from a classify_intent call, else from names written in the text; None if there are none."""
    found: list = []
    for c in calls or []:
        if c.name == SPEC["name"] and isinstance(c.args, dict):
            v = c.args.get("intents")
            found = [v] if isinstance(v, str) else list(v or [])
            break
    else:
        text = re.sub(r"(?s)<think>.*?</think>", "", text or "")
        found = sorted((n for n in NAMES if re.search(rf"\b{n}\b", text)), key=text.find)
    out = []
    for n in found:
        if n in INTENTS and n not in out:
            out.append(n)
    return out[:MAX_INTENTS] or None


def classify(backend: Backend, history: list[dict]) -> list[str] | None:
    """One model call; None if it fails, so the reply falls back to the full prompt."""
    conv = backend.start(SYSTEM, [SPEC], [{"role": "user", "content": _transcript(history)}])
    if backend.forced_answers:   # Ollama: constrain the reply to the schema, small models often skip a tool call
        conv.force = ForcedAnswer(SPEC["name"], _SCHEMA, "Answer with the JSON only.")
    try:
        turn = backend.send(conv)
    except backend.errors:
        return None
    return parse(turn.calls, turn.text)


def needs_tools(intents: list[str] | None) -> bool:
    """Small talk, off-topic and app questions are answered without tools; anything else (or unknown) gets them."""
    return intents is None or any(INTENTS[n][1] for n in intents)
