"""Accounts: sign-up, log-in, and each account only sees its own children and measurements."""
import importlib
import os
import sys
import tempfile
from contextlib import closing

import pytest
from pydantic import ValidationError
from starlette.testclient import TestClient


def _fresh_app(tmp):
    os.environ["TINYTREND_DB"] = os.path.join(tmp, "app.db")
    try:
        for m in ("app", "web", "web.storage", "web.accounts", "web.api", "web.chat_store", "web.chat_api"):   # storage reads TINYTREND_DB at import; drop the "web" package too, or "from web import storage" returns the old module
            sys.modules.pop(m, None)
        return importlib.import_module("app")
    finally:
        os.environ.pop("TINYTREND_DB")


def query_one(mod, sql: str):
    """One row from the app's database, closing the connection (an open one leaks a ResourceWarning)."""
    with closing(mod.db()) as con:
        return con.execute(sql).fetchone()


def test_accounts_and_isolation():
    with tempfile.TemporaryDirectory() as tmp:
        mod = _fresh_app(tmp)
        a, b = TestClient(mod.app), TestClient(mod.app)
        assert a.get("/api/children").status_code == 401
        assert a.post("/api/auth/signup", json={"username": "Ann", "password": "short"}).status_code == 422
        assert a.post("/api/auth/signup", json={"username": "Ann", "password": "secret-pass"}).json() == {"username": "ann"}
        assert b.post("/api/auth/signup", json={"username": "ann", "password": "other-pass"}).status_code == 409
        assert b.post("/api/auth/signup", json={"username": "bob", "password": "bob-pass-1"}).status_code == 200

        kid = a.post("/api/children", json={"name": "Emma", "sex": "female", "birth_date": "2020-01-01"}).json()
        recs = a.post(f"/api/children/{kid['id']}/records", json={"date": "2023-01-01", "height_cm": 95.0}).json()
        assert len(recs) == 1
        # bob cannot see, read, change or delete ann's data
        assert b.get("/api/children").json() == []
        assert b.get(f"/api/children/{kid['id']}/records").status_code == 404
        assert b.post(f"/api/children/{kid['id']}/records", json={"date": "2023-02-01", "height_cm": 96.0}).status_code == 404
        b.delete(f"/api/records/{recs[0]['id']}")
        assert b.delete(f"/api/children/{kid['id']}").status_code == 404
        assert len(a.get(f"/api/children/{kid['id']}/records").json()) == 1

        # saved across log-out / log-in, wrong password refused
        a.post("/api/auth/logout")
        assert a.get("/api/children").status_code == 401
        assert a.post("/api/auth/login", json={"username": "ann", "password": "wrong-pass"}).status_code == 401
        assert a.post("/api/auth/login", json={"username": "ANN", "password": "secret-pass"}).status_code == 200
        assert [k["name"] for k in a.get("/api/children").json()] == ["Emma"]
        assert a.get("/api/auth/me").json() == {"username": "ann"}
        # passwords are stored hashed
        import sqlite3
        with closing(sqlite3.connect(os.path.join(tmp, "app.db"))) as con:
            assert "secret-pass" not in str(con.execute("SELECT * FROM users").fetchall())


def test_old_database_is_migrated():
    import sqlite3
    with tempfile.TemporaryDirectory() as tmp:
        con = sqlite3.connect(os.path.join(tmp, "app.db"))
        con.executescript("""CREATE TABLE children (id INTEGER PRIMARY KEY, name TEXT NOT NULL, sex TEXT NOT NULL,
                             birth_date TEXT NOT NULL);
                             INSERT INTO children (name, sex, birth_date) VALUES ('Old kid', 'male', '2019-05-01');""")
        con.commit(); con.close()
        c = TestClient(_fresh_app(tmp).app)
        c.post("/api/auth/signup", json={"username": "first", "password": "first-pass"})
        assert [k["name"] for k in c.get("/api/children").json()] == ["Old kid"]   # first account keeps old data


def test_edit_account_child_and_records():
    with tempfile.TemporaryDirectory() as tmp:
        mod = _fresh_app(tmp)
        a, a2, b = TestClient(mod.app), TestClient(mod.app), TestClient(mod.app)
        a.post("/api/auth/signup", json={"username": "ann", "password": "secret-pass"})
        a2.post("/api/auth/login", json={"username": "ann", "password": "secret-pass"})   # second device
        b.post("/api/auth/signup", json={"username": "bob", "password": "bob-pass-1"})

        # account: needs the current password; username must be free; new password logs out other devices
        assert a.patch("/api/auth/me", json={"current_password": "nope", "username": "anna"}).status_code == 403
        assert a.patch("/api/auth/me", json={"current_password": "secret-pass", "username": "bob"}).status_code == 409
        r = a.patch("/api/auth/me", json={"current_password": "secret-pass", "username": "Anna", "new_password": "new-pass-1"})
        assert r.json() == {"username": "anna"}
        assert a.get("/api/auth/me").json() == {"username": "anna"}
        assert a2.get("/api/auth/me").status_code == 401
        assert a2.post("/api/auth/login", json={"username": "anna", "password": "new-pass-1"}).status_code == 200

        # child: edit name/sex/birth date; birth date after a measurement is refused; others get 404
        kid = a.post("/api/children", json={"name": "Emma", "sex": "female", "birth_date": "2020-01-01"}).json()
        rec = a.post(f"/api/children/{kid['id']}/records", json={"date": "2023-01-01", "height_cm": 95.0}).json()[0]
        upd = a.put(f"/api/children/{kid['id']}", json={"name": "Emily", "sex": "female", "birth_date": "2020-02-01"})
        assert upd.json()["name"] == "Emily" and upd.json()["birth_date"] == "2020-02-01"
        assert a.put(f"/api/children/{kid['id']}", json={"name": "E", "sex": "female", "birth_date": "2024-01-01"}).status_code == 422
        assert b.put(f"/api/children/{kid['id']}", json={"name": "X", "sex": "male", "birth_date": "2020-01-01"}).status_code == 404

        # measurement: edit; others get 404
        recs = a.put(f"/api/records/{rec['id']}", json={"date": "2023-02-01", "height_cm": 96.5, "weight_kg": 14.2}).json()
        assert (recs[0]["date"], recs[0]["height_cm"], recs[0]["weight_kg"]) == ("2023-02-01", 96.5, 14.2)
        assert b.put(f"/api/records/{rec['id']}", json={"date": "2023-02-01", "height_cm": 50.0}).status_code == 404
        assert a.put(f"/api/records/{rec['id']}", json={"date": "2019-01-01", "height_cm": 50.0}).status_code == 422


def test_child_name_is_trimmed_before_validation():
    from web.api import ChildIn

    fields = {"sex": "female", "birth_date": "2020-01-01"}
    with pytest.raises(ValidationError, match="at least 1"):
        ChildIn(name="   ", **fields)

    assert ChildIn(name="  Emma  ", **fields).name == "Emma"


def test_blank_name_cannot_replace_a_child_name(tmp_path):
    app = _fresh_app(tmp_path)
    with TestClient(app.app) as client:
        assert client.post("/api/auth/signup", json={"username": "ann", "password": "secret-pass"}).status_code == 200
        fields = {"sex": "female", "birth_date": "2020-01-01"}
        created = client.post("/api/children", json={**fields, "name": "Emma"})
        assert created.status_code == 200
        child = created.json()

        for response in (
            client.post("/api/children", json={**fields, "name": "   "}),
            client.put(f"/api/children/{child['id']}", json={**fields, "name": "   "}),
        ):
            assert response.status_code == 422
            assert response.json()["detail"][0]["loc"] == ["body", "name"]
        assert client.get("/api/children").json() == [child]


def test_expired_session_cannot_access_children_even_with_a_cookie(tmp_path):
    app = _fresh_app(tmp_path)
    credentials = {"username": "ann", "password": "secret-pass"}
    with TestClient(app.app) as client:
        assert client.post("/api/auth/signup", json=credentials).status_code == 200
        assert client.get("/api/children").status_code == 200
        assert client.cookies.get("tt_session")

        with closing(app.db()) as con, con:
            con.execute("UPDATE sessions SET expires = '2000-01-01 00:00:00'")

        assert client.get("/api/children").status_code == 401
        assert client.post("/api/auth/login", json=credentials).status_code == 200
        assert client.get("/api/children").status_code == 200
