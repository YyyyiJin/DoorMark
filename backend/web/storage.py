"""SQLite storage: the connection, the schema, and the queries that only return the logged-in account's rows."""
from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

from fastapi import HTTPException

from growth import growth_ref as gr

DB = Path(os.environ.get("TINYTREND_DB") or Path(__file__).resolve().parents[1] / "data" / "app.db")
DAYS_PER_MONTH = 30.4375


def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_db() -> None:
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(db()) as con, con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE, pw_salt TEXT NOT NULL, pw_hash TEXT NOT NULL,
            created TEXT NOT NULL DEFAULT (datetime('now')));
        CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            expires TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS children (
            id INTEGER PRIMARY KEY, name TEXT NOT NULL, sex TEXT NOT NULL CHECK (sex IN ('male','female')),
            birth_date TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY, child_id INTEGER NOT NULL REFERENCES children(id) ON DELETE CASCADE,
            date TEXT NOT NULL, height_cm REAL, weight_kg REAL);
        -- chat memory (web/chat_store.py): the messages, the summary of compressed ones, and the children's facts
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            role TEXT NOT NULL CHECK (role IN ('user','assistant')), content TEXT NOT NULL, shown TEXT,
            summarized INTEGER NOT NULL DEFAULT 0, created TEXT NOT NULL DEFAULT (datetime('now')));
        CREATE TABLE IF NOT EXISTS chat_memory (
            user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE, summary TEXT NOT NULL DEFAULT '',
            shown_from INTEGER NOT NULL DEFAULT 0, updated TEXT NOT NULL DEFAULT (datetime('now')));
        CREATE TABLE IF NOT EXISTS child_facts (
            id INTEGER PRIMARY KEY, child_id INTEGER NOT NULL REFERENCES children(id) ON DELETE CASCADE,
            kind TEXT NOT NULL, text TEXT NOT NULL, created TEXT NOT NULL DEFAULT (datetime('now')));
        """)
        cols = {r["name"] for r in con.execute("PRAGMA table_info(children)")}
        if "user_id" not in cols:  # databases from before accounts existed
            con.execute("ALTER TABLE children ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE CASCADE")
        con.execute("DELETE FROM sessions WHERE expires < datetime('now')")


def owned_child(con, cid: int, user) -> sqlite3.Row:
    row = con.execute("SELECT * FROM children WHERE id = ? AND user_id = ?", (cid, user["id"])).fetchone()
    if not row:
        raise HTTPException(404, "child not found")
    return row


def owned_record(con, rid: int, user) -> sqlite3.Row:
    row = con.execute("SELECT r.* FROM records r JOIN children c ON c.id = r.child_id "
                      "WHERE r.id = ? AND c.user_id = ?", (rid, user["id"])).fetchone()
    if not row:
        raise HTTPException(404, "measurement not found")
    return row


def age_months(birth: str, d: str) -> float:
    return round((date.fromisoformat(d) - date.fromisoformat(birth)).days / DAYS_PER_MONTH, 2)


def child_records(con, child: sqlite3.Row) -> list[dict]:
    rows = con.execute("SELECT * FROM records WHERE child_id = ? ORDER BY date", (child["id"],)).fetchall()
    out = []
    for r in rows:
        rec = dict(r)
        rec["age_months"] = age_months(child["birth_date"], r["date"])
        for m, key in gr.MEASURE_KEY.items():
            v = r[key]
            rec[f"{m}_percentile"] = None
            if v and 0 <= rec["age_months"] <= gr.MAX_AGE_M:
                rec[f"{m}_percentile"] = round(gr.compute_zscore(child["sex"], rec["age_months"], m, v)["percentile"], 1)
        out.append(rec)
    return out
