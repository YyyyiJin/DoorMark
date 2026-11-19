"""Accounts: sign-up, log-in, sessions (cookie with a hashed token in the database) and account changes."""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
from contextlib import closing

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from web.storage import db

SESSION_COOKIE = "tt_session"
SESSION_DAYS = 30

router = APIRouter()


class AuthIn(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=8, max_length=200)


def _hash_pw(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32).hex()


def _password_ok(user_row: sqlite3.Row, password: str) -> bool:
    return hmac.compare_digest(user_row["pw_hash"], _hash_pw(password, bytes.fromhex(user_row["pw_salt"])))


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _start_session(con, user_id: int, response: Response) -> None:
    token = secrets.token_urlsafe(32)
    con.execute("INSERT INTO sessions (token_hash, user_id, expires) VALUES (?, ?, datetime('now', ?))",
                (_token_hash(token), user_id, f"+{SESSION_DAYS} days"))
    response.set_cookie(SESSION_COOKIE, token, max_age=SESSION_DAYS * 86400, httponly=True, samesite="lax")


def current_user(request: Request) -> sqlite3.Row:
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        with closing(db()) as con:
            row = con.execute("SELECT u.id, u.username FROM sessions s JOIN users u ON u.id = s.user_id "
                              "WHERE s.token_hash = ? AND s.expires > datetime('now')", (_token_hash(token),)).fetchone()
            if row:
                return row
    raise HTTPException(401, "please log in")


def _clean_username(name: str) -> str:
    name = name.strip().lower()
    if not re.fullmatch(r"[a-z0-9_.@-]{3,32}", name):
        raise HTTPException(422, "username: 3-32 characters, letters, digits and _ . @ - only")
    return name


@router.post("/api/auth/signup")
def signup(a: AuthIn, response: Response):
    name = _clean_username(a.username)
    salt = secrets.token_bytes(16)
    with closing(db()) as con, con:
        if con.execute("SELECT 1 FROM users WHERE username = ?", (name,)).fetchone():
            raise HTTPException(409, "this username is taken")
        uid = con.execute("INSERT INTO users (username, pw_salt, pw_hash) VALUES (?,?,?)",
                          (name, salt.hex(), _hash_pw(a.password, salt))).lastrowid
        if con.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1:
            # the first account keeps the children entered before accounts existed
            con.execute("UPDATE children SET user_id = ? WHERE user_id IS NULL", (uid,))
        _start_session(con, uid, response)
    return {"username": name}


@router.post("/api/auth/login")
def login(a: AuthIn, response: Response):
    name = a.username.strip().lower()
    with closing(db()) as con, con:
        u = con.execute("SELECT * FROM users WHERE username = ?", (name,)).fetchone()
        if not u or not _password_ok(u, a.password):
            raise HTTPException(401, "wrong username or password")
        _start_session(con, u["id"], response)
    return {"username": u["username"]}


@router.post("/api/auth/logout")
def logout(request: Request, response: Response):
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        with closing(db()) as con, con:
            con.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))
    response.delete_cookie(SESSION_COOKIE)
    return {"ok": True}


@router.get("/api/auth/me")
def me(user=Depends(current_user)):
    return {"username": user["username"]}


class AccountIn(BaseModel):
    current_password: str = Field(min_length=1, max_length=200)
    username: str | None = Field(default=None, min_length=3, max_length=32)
    new_password: str | None = Field(default=None, min_length=8, max_length=200)


@router.patch("/api/auth/me")
def update_account(a: AccountIn, request: Request, user=Depends(current_user)):
    """Change username and/or password. Needs the current password; a new password logs out other devices."""
    with closing(db()) as con, con:
        u = con.execute("SELECT * FROM users WHERE id = ?", (user["id"],)).fetchone()
        if not _password_ok(u, a.current_password):
            raise HTTPException(403, "current password is wrong")
        name = u["username"]
        if a.username is not None and a.username.strip().lower() != name:
            name = _clean_username(a.username)
            if con.execute("SELECT 1 FROM users WHERE username = ?", (name,)).fetchone():
                raise HTTPException(409, "this username is taken")
            con.execute("UPDATE users SET username = ? WHERE id = ?", (name, u["id"]))
        if a.new_password:
            salt = secrets.token_bytes(16)
            con.execute("UPDATE users SET pw_salt = ?, pw_hash = ? WHERE id = ?",
                        (salt.hex(), _hash_pw(a.new_password, salt), u["id"]))
            con.execute("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?",
                        (u["id"], _token_hash(request.cookies.get(SESSION_COOKIE, ""))))
    return {"username": name}
