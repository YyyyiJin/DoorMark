"""The chat's long-term memory, model side: compressing old conversation into a summary.

Three kinds of memory, kept apart on purpose (storage: web/chat_store.py):
- the recent messages, sent to the model word for word;
- a summary of everything older: once COMPRESS_AT_ROUNDS rounds (a parent message and the reply) are waiting, all
  but the last KEEP_ROUNDS are folded into the summary by one model call (`summarise`);
- the children's key facts (measurements in their table, and the facts the parent shared, child_facts), which are
  never compressed: they go into every prompt in full, so a summary can neither lose nor distort them.
"""
from __future__ import annotations

import re

from agents.providers import Backend

COMPRESS_AT_ROUNDS = 20
KEEP_ROUNDS = 2            # the latest rounds stay word for word, so the next reply still has the thread
MAX_SUMMARY_CHARS = 2500

SYSTEM = """You keep the memory of Door Mark's chat assistant, which helps parents with their children's growth.
Write the updated summary of the conversation with this parent: the earlier summary (if any) merged with the new
messages. Keep what the assistant will need later: what the parent asked about and for which child, the worries they
raised and how they were answered, advice given (for example to book a pediatrician visit or to measure again), and
anything left open. Leave out measurements, percentiles and forecasts (the app stores them), facts already saved
about a child, greetings and small talk. Plain text, third person ("The parent ..."), at most 200 words.
Do not add anything that is not in the messages. Reply with the summary only."""


def transcript(summary: str | None, messages: list[dict]) -> str:
    head = f"Earlier summary:\n{summary.strip()}\n\n" if summary else "Earlier summary: (none)\n\n"
    lines = [f"{'Parent' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in messages]
    return head + "New messages:\n" + "\n".join(lines)


def summarise(backend: Backend, summary: str | None, messages: list[dict]) -> str | None:
    """The new summary, or None if the call failed (the messages then stay as they are and are tried again later)."""
    conv = backend.start(SYSTEM, [], [{"role": "user", "content": transcript(summary, messages)}])
    try:
        turn = backend.send(conv)
    except backend.errors:
        return None
    text = re.sub(r"(?s)<think>.*?</think>", "", turn.text or "").replace("**", "").strip()
    if turn.stop or not text:
        return None
    return text[:MAX_SUMMARY_CHARS]


def split_for_compression(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """(to fold into the summary, to keep) once COMPRESS_AT_ROUNDS rounds are waiting; ([], messages) before."""
    users = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if len(users) < COMPRESS_AT_ROUNDS:
        return [], messages
    cut = users[-KEEP_ROUNDS] if KEEP_ROUNDS else len(messages)
    return messages[:cut], messages[cut:]
