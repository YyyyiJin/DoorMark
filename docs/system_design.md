# tinyTrend system design

tinyTrend has two front doors that share one backend: a **web app** for parents (enter measurements, see the
forecast) and an **evaluation notebook** for measuring accuracy. Both import the same `backend/` modules, so the
notebook measures exactly the agent the app runs.

```mermaid
flowchart LR
  subgraph Browser
    UI[Web app<br/>frontend/: HTML, CSS, JS, Chart.js]
  end
  subgraph Server["backend/app.py (FastAPI)"]
    AUTH[accounts.py<br/>sign-up, log-in, sessions]
    API[api.py<br/>children / measurements / forecast /<br/>reference / accuracy / demo]
    CHATAPI[chat_api.py<br/>/api/chat + chat tools]
  end
  CHAT[chat.py<br/>chat assistant]
  DB[(storage.py: SQLite<br/>backend/data/app.db)]
  AGENT[agent.py<br/>forecast agent]
  PROV[providers/<br/>run_tool_loop + backends]
  TOOLS[tools.py<br/>tool schemas, tiers 0-4, run_tool]
  RET[retrieval.py<br/>similar-trajectory search]
  GR[growth_ref.py<br/>WHO / CDC LMS z-scores]
  BASE[baselines.py<br/>keep percentile]
  DATA[backend/data/<br/>berkeley.csv, lms_tables.json]
  LLM{{Model provider<br/>Gemini / Claude / Ollama}}
  NB[notebooks/evaluation.ipynb<br/>+ evaluation/]
  RES[results/&lt;run&gt;/<br/>latest_summary.json]

  UI -- JSON over HTTP + session cookie --> AUTH
  UI --> API
  UI -- conversation --> CHATAPI
  CHATAPI --> CHAT
  CHAT --> PROV
  CHAT -- tools call the same endpoint functions --> API
  AUTH --> DB
  API --> DB
  API --> AGENT
  API --> BASE
  API -- demo data --> NB
  AGENT --> TOOLS
  AGENT --> PROV
  PROV <--> LLM
  TOOLS --> GR
  TOOLS --> RET
  BASE --> RET
  RET --> GR
  RET --> DATA
  BASE --> GR
  GR --> DATA
  NB --> AGENT
  NB --> BASE
  NB --> DATA
  NB --> RES
  API -- reads --> RES
```

## Components

| Component | File(s) | Role |
|---|---|---|
| Web UI | `frontend/index.html`, `app.js`, `style.css` | Login screen, child list, measurement table, forecast cards above the growth chart, accuracy page, chat assistant panel. No build step; installable as a PWA. |
| App server | `backend/app.py` + `backend/web/` (`storage.py`, `accounts.py`, `api.py`, `chat_api.py`) | FastAPI. Serves the UI and a JSON API (one router per module). Stores accounts, children and measurements in SQLite (`storage.py`). |
| Agent | `backend/agents/agent.py` | One forecast agent (`ForecastAgent`) that runs on any provider backend (Claude, Gemini, Ollama) from `backend/agents/providers/` through the shared `run_tool_loop()`, so prompts, tools, tiers, loop rules and output validation are the same by construction. The answer must come through the strict `submit_forecast` tool; anything else is an invalid output. |
| Chat assistant | `backend/agents/chat.py` (+ chat tools in `chat_api.py`) | One chat agent (`ChatAgent`) on the same loop and backends that lets a parent add and look up data in plain language. Its tools call the app's own endpoint functions. See "Chat assistant" below. |
| Growth tools | `backend/agents/tools.py` | Tool schemas for the agent, grouped into tiers 0-4 for the ablation, and `run_tool()`, which rejects tools outside the agent's tier. No tool returns a forecast. |
| Growth maths | `backend/growth/growth_ref.py` | The only z-score implementation: LMS maths on WHO 2006 (0-24 months) and CDC 2000 (24-240 months) tables from `backend/data/lms_tables.json`. Both the tools and the baselines call it. |
| Retrieval | `backend/growth/retrieval.py` | Finds the k children in the Berkeley dev split whose z-score history is most like this child's around the current age and reports how their z-scores changed up to each target age. Used by the tier 4 tool `find_similar_children` and the `knn_z` baseline. The pool is the dev split only, and the evaluation runner excludes the child being forecast, so retrieval never sees test children or the answer. |
| Baselines | `backend/growth/baselines.py` | `keep_z` (stay on the same percentile) and two variants, plus the retrieval baseline `knn_z` (last z + neighbours' mean z change, no LLM). The app falls back to `keep_z` when no model is available or the agent's answer is invalid, and says so. |
| Evaluation | `backend/evaluation/`, `notebooks/evaluation.ipynb` | Hidden-future tasks on the Berkeley Growth Study (`backend/data/berkeley.csv`), resumable runs, metrics with child-level bootstrap CIs. Writes `results/<run>/` and `results/latest_summary.json`, which the app's Accuracy page shows. The app's "load demo data" button also reads two children through `evaluation/tasks.py`. |

## Accounts and data storage

**Storage.** One SQLite file, `backend/data/app.db` (override with `TINYTREND_DB`). It is created on first start and
is gitignored, so personal data never goes to GitHub.

| Table | Columns | Notes |
|---|---|---|
| `users` | id, username (unique, lower-case), pw_salt, pw_hash, created | |
| `sessions` | token_hash, user_id, expires | Expired sessions are deleted at start-up. |
| `children` | id, user_id, name, sex, birth_date | Belongs to one account. |
| `records` | id, child_id, date, height_cm, weight_kg | Deleted with their child (`ON DELETE CASCADE`). |

Age in months and WHO/CDC percentiles are not stored; they are computed from the birth date and measurement date each
time records are read, so a change to the reference tables applies to old data too.

**Sign-up and log-in.**
- Usernames: 3-32 characters (letters, digits, `_ . @ -`), case-insensitive. Passwords: at least 8 characters.
- Passwords are never stored. The server stores a random 16-byte salt and a scrypt hash (n = 2^14, r = 8, p = 1), and
  compares hashes in constant time at log-in.
- A successful sign-up or log-in creates a random session token (32 bytes). The browser keeps it in an `HttpOnly`,
  `SameSite=Lax` cookie valid for 30 days; the database keeps only its SHA-256 hash. Log-out deletes the session.
- `PATCH /api/auth/me` changes the username and/or password. It needs the current password (403 if wrong, 409 if the
  new username is taken). A new password deletes the account's other sessions, so other devices are logged out.

**Measurements.** A measurement date cannot be before the birth date, and age cannot exceed 240 months (the end of the
reference tables). Height must be 30-230 cm and weight 0.5-250 kg.

**Per-account data.** Every children, measurement and forecast endpoint requires a valid session and filters by the
account's `user_id`. A request for another account's child returns 404, so ids of other accounts' data are not
revealed. Measurements are written to SQLite immediately, so they stay saved across log-outs and server restarts.

**Migration.** A database created before accounts existed gets a `user_id` column added at start-up; those children
are assigned to the first account that signs up.

**Scope.** This is designed for a local or small classroom deployment over plain HTTP on a home network. For a
public deployment, add HTTPS (and the cookie's `Secure` flag), log-in rate limiting, and password reset.

## API keys and model providers

- Keys live only on the machine that runs the server or notebook: in `.env` in the repository root (gitignored; copy
  from `.env.example`) or in shell environment variables, which take precedence. They are never sent to the browser
  and never written to the database, logs or notebook outputs.
- `TINYTREND_PROVIDER` picks `gemini`, `anthropic` or `ollama`. If it is empty, Anthropic is used when it has a key,
  then Gemini when it has a key, otherwise Ollama (which counts as available only if its server answers).
- At most `TINYTREND_GEMINI_RPM` Gemini requests go out in any minute (in the app, 2 of them kept for chat replies), and
  requests are retried on HTTP 429/5xx with the server's suggested delay. The app runs its AI forecasts and the chat
  without extended thinking for speed (`TINYTREND_APP_THINKING`, `TINYTREND_CHAT_THINKING`); the evaluation keeps
  thinking on. In the evaluation, failures caused by the API or server are not scored; they are retried on the next
  run, and a run stops after 5 in a row, keeping finished work.

## Forecast request flow

1. When a child is opened, the browser requests the keep-percentile baseline forecast
   (`POST /api/children/{id}/forecast`), which needs no model and returns at once. AI versions (agent at tool tiers
   0, 1, 2 and 4) and the no-AI similar-children forecast (`knn_z`) are added from a dropdown: ticking one sends its own request and adds its coloured dashed line; earlier
   lines stay. A line disappears only when it is unticked or hidden by clicking its legend item. While a method is
   running, its dropdown row, the menu button and a status line under the chart controls show "working…" with the
   elapsed seconds, then ✓ or "failed". The forecast cards (6 and 12 months, one row per method) sit above the chart.
2. The server checks the session and that the child belongs to the account, loads its measurements, and sets the
   targets at last age + 6 and + 12 months. A target beyond 240 months returns 422.
3. The agent (in the app: without extended thinking, `TINYTREND_APP_THINKING`) receives sex and history, may call the growth tools of its tier, and must answer through
   `submit_forecast`. The answer is validated: one entry per target age, height 30-230 cm, weight 1-250 kg.
4. If no model is available or the answer is invalid, the server answers with the keep-percentile baseline and a
   notice saying so; the UI then shows that agent as failed, with the reason, instead of drawing a duplicate line.

## Chat assistant

A side panel lets a parent add data and ask questions in plain language. It uses the same provider and keys as the
forecast agent and adds no storage: the browser keeps the conversation and sends it with each message.

1. The browser posts the conversation (last 20 messages are used) and the open child's id to `POST /api/chat`.
2. `backend/agents/chat.py` runs the shared tool-use loop from `backend/agents/providers/` (at most 8 model calls). Its tools are registered in `chat_api.py` and call the
   same endpoint functions as the web forms, so every chat action is validated and limited to the logged-in account
   exactly like the forms. There are no delete tools.
3. The response holds the reply text and one action card per change (e.g. "Measurement added"); the browser shows the
   cards and reloads the changed children, so the chart and table update at once.
4. Speed: the account's children are in the system prompt, so saving a measurement takes 2 model calls; thinking is
   off (`TINYTREND_CHAT_THINKING`); with Gemini, chat calls may use the 2 per-minute slots the app keeps free in the
   shared rate limiter, so a reply does not wait behind running forecasts.
5. New tools (for example retrieval over growth guidelines) are added with the `@chat_tool` decorator; see
   `docs/DEVELOPMENT.md` section 5.7.
