"""Door Mark app server (FastAPI + SQLite). Serves the web app in ../frontend.

Run:  cd backend && uvicorn app:app --reload
Then open http://localhost:8000

The parts are in web/: storage.py (database), accounts.py (log-in, sessions), api.py (children, measurements,
forecasts) and chat_api.py (chat assistant tools, /api/chat). This file only puts them together and serves the
front end.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from agents import agent as agentmod
from agents import chat as chatmod  # noqa: F401  (tests replace chatmod.make_chat)
from web import accounts, api, chat_api, storage
from web.storage import db  # noqa: F401  (tests query the database through app.db())

ROOT = Path(__file__).resolve().parents[1]

storage.init_db()
agentmod._GEMINI_LIMITER.set_reserve(2)   # keep 2 Gemini calls per minute free for chat replies

app = FastAPI(title="Door Mark")
for module in (accounts, api, chat_api):
    app.include_router(module.router)


# ------------------------------------------------------------------ frontend
FRONT = ROOT / "frontend"
app.mount("/static", StaticFiles(directory=FRONT), name="static")


@app.middleware("http")
async def no_stale_assets(request: Request, call_next):
    """Browsers must re-check the app's files on each load, so an update is never mixed with a cached old script."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
def index():
    html = (FRONT / "index.html").read_text(encoding="utf-8")
    for name in ("app.js", "style.css"):   # version each file by its modification time
        html = html.replace(f"/static/{name}\"", f"/static/{name}?v={int((FRONT / name).stat().st_mtime)}\"")
    return HTMLResponse(html)


@app.get("/manifest.webmanifest")
def manifest():
    return FileResponse(FRONT / "manifest.webmanifest", media_type="application/manifest+json")
