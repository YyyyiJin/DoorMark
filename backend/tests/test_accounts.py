"""Accounts: sign-up, log-in, and each account only sees its own children and measurements."""
import importlib
import os
import sys
import tempfile

from starlette.testclient import TestClient


def _fresh_app(tmp):
    os.environ["TINYTREND_DB"] = os.path.join(tmp, "app.db")
    try:
        sys.modules.pop("app", None)
        return importlib.import_module("app")
    finally:
        os.environ.pop("TINYTREND_DB")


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
        con = sqlite3.connect(os.path.join(tmp, "app.db"))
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
