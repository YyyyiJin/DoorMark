"""Chat memory, storage side (tables in storage.init_db; the model side is agents/chat_memory.py).

chat_messages   every message of the account's chat. `content` is what the model gets back (the assistant's memo,
                with the list of changes it made); `shown` is what the chat panel shows (reply and action cards).
                `summarized` = 1 once the message is folded into the summary: it is no longer sent to the model.
chat_memory     per account: the summary of the summarized messages, and `shown_from`, the first message id the
                panel shows (the New conversation button moves it on).
child_facts     lasting facts about a child the parent shared (parents' heights, premature birth, a diagnosis, what a
                doctor said...). Never summarized: they go into every prompt in full.
"""
from __future__ import annotations

import json
import threading
from contextlib import closing

from web import storage

FACT_KINDS = ("parents_height", "birth", "health", "doctor_advice", "concern", "other")
MAX_FACTS_PER_CHILD = 30
SHOWN_MESSAGES = 60

_locks: dict[int, threading.Lock] = {}
_locks_guard = threading.Lock()


def user_lock(uid: int) -> threading.Lock:
    """One compression at a time per account (it runs after the reply, in the background)."""
    with _locks_guard:
        return _locks.setdefault(uid, threading.Lock())


def _memory_row(con, uid: int):
    con.execute("INSERT OR IGNORE INTO chat_memory (user_id) VALUES (?)", (uid,))
    return con.execute("SELECT * FROM chat_memory WHERE user_id = ?", (uid,)).fetchone()


def load(uid: int) -> tuple[str, list[dict]]:
    """(summary, the messages not yet summarized, oldest first, as {id, role, content})."""
    with closing(storage.db()) as con, con:
        summary = _memory_row(con, uid)["summary"]
        rows = con.execute("SELECT id, role, content FROM chat_messages WHERE user_id = ? AND summarized = 0 "
                           "ORDER BY id", (uid,)).fetchall()
    return summary, [dict(r) for r in rows]


def add_turn(uid: int, user_text: str, memo: str, reply: str, actions: list[dict]) -> None:
    with closing(storage.db()) as con, con:
        con.execute("INSERT INTO chat_messages (user_id, role, content, shown) VALUES (?, 'user', ?, ?)",
                    (uid, user_text, json.dumps({"text": user_text})))
        con.execute("INSERT INTO chat_messages (user_id, role, content, shown) VALUES (?, 'assistant', ?, ?)",
                    (uid, memo, json.dumps({"reply": reply, "actions": actions})))


def shown(uid: int) -> list[dict]:
    """The messages the chat panel shows after a reload: those since the last New conversation."""
    with closing(storage.db()) as con, con:
        start = _memory_row(con, uid)["shown_from"]
        rows = con.execute("SELECT id, role, shown FROM chat_messages WHERE user_id = ? AND id >= ? "
                           "ORDER BY id DESC LIMIT ?", (uid, start, SHOWN_MESSAGES)).fetchall()
    return [{"role": r["role"], **json.loads(r["shown"] or "{}")} for r in reversed(rows)]


def new_conversation(uid: int) -> None:
    """The panel starts empty; the model keeps the old conversation only through the summary (see compress)."""
    with closing(storage.db()) as con, con:
        _memory_row(con, uid)
        top = con.execute("SELECT COALESCE(MAX(id), 0) FROM chat_messages WHERE user_id = ?", (uid,)).fetchone()[0]
        con.execute("UPDATE chat_memory SET shown_from = ? WHERE user_id = ?", (top + 1, uid))


def save_summary(uid: int, summary: str, upto_id: int) -> None:
    """Store the new summary and mark the messages it covers (ids <= upto_id) as summarized."""
    with closing(storage.db()) as con, con:
        _memory_row(con, uid)
        con.execute("UPDATE chat_memory SET summary = ?, updated = datetime('now') WHERE user_id = ?", (summary, uid))
        con.execute("UPDATE chat_messages SET summarized = 1 WHERE user_id = ? AND id <= ?", (uid, upto_id))


# ------------------------------------------------------------------------- child facts
def facts(con, child_id: int) -> list[dict]:
    rows = con.execute("SELECT id, kind, text, created FROM child_facts WHERE child_id = ? ORDER BY id",
                       (child_id,)).fetchall()
    return [dict(r) for r in rows]


def add_fact(con, child_id: int, kind: str, text: str) -> dict:
    """The caller checks that the child belongs to the account (storage.owned_child)."""
    n = con.execute("SELECT COUNT(*) FROM child_facts WHERE child_id = ?", (child_id,)).fetchone()[0]
    if n >= MAX_FACTS_PER_CHILD:
        raise ValueError(f"this child already has {n} saved facts; forget an old one first")
    cur = con.execute("INSERT INTO child_facts (child_id, kind, text) VALUES (?, ?, ?)", (child_id, kind, text))
    return {"id": cur.lastrowid, "kind": kind, "text": text}


def delete_fact(con, fact_id: int, uid: int) -> dict | None:
    """The fact, deleted, if it belongs to one of this account's children; None otherwise."""
    row = con.execute("SELECT f.id, f.kind, f.text, f.child_id FROM child_facts f JOIN children c ON c.id = f.child_id "
                      "WHERE f.id = ? AND c.user_id = ?", (fact_id, uid)).fetchone()
    if row:
        con.execute("DELETE FROM child_facts WHERE id = ?", (fact_id,))
    return dict(row) if row else None
