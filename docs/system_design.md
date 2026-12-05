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
    CHATAPI[chat_api.py<br/>/api/chat + chat tools<br/>chat_store.py: memory]
  end
  CHAT[chat.py<br/>chat assistant<br/>intents, prompts, memory]
  DB[(storage.py: SQLite<br/>backend/data/app.db)]
  AGENT[agent.py<br/>forecast agent]
  PROV[providers/<br/>run_tool_loop + backends]
  TOOLS[tools.py<br/>tool schemas, tiers 0-3, run_tool]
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
| App server | `backend/app.py` + `backend/web/` (`storage.py`, `accounts.py`, `api.py`, `chat_api.py`) | FastAPI. Serves the UI and a JSON API (one router per module). Stores accounts, children, measurements and the chat memory in SQLite (`storage.py`). |
| Agent | `backend/agents/agent.py` | One forecast agent (`ForecastAgent`) that runs on any provider backend (Claude, Gemini, Ollama) from `backend/agents/providers/` through the shared `run_tool_loop()`, so prompts, tools, tiers, loop rules and output validation are the same by construction. The answer must come through the strict `submit_forecast` tool; anything else is an invalid output. |
| Chat assistant | `backend/agents/chat.py`, `chat_intents.py`, `chat_prompts.py`, `chat_memory.py` (+ chat tools in `chat_api.py`, memory tables in `web/chat_store.py`) | One chat agent (`ChatAgent`) on the same loop and backends that lets a parent add and look up data, ask why the forecast is what it is and talk about worries in plain language. Each message is first classified into intents that choose the prompt sections and tools; the server remembers the conversation (summary every 20 rounds, children's facts kept in full). Its tools call the app's own endpoint functions. See "Chat assistant" below. |
| Growth tools | `backend/agents/tools.py` | Tool schemas for the agent, grouped into tiers 0-3 for the ablation, and `run_tool()`, which rejects tools outside the agent's tier. No tool returns a forecast. |
| Growth maths | `backend/growth/growth_ref.py` | The only z-score implementation: LMS maths on WHO 2006 (0-24 months) and CDC 2000 (24-240 months) tables from `backend/data/lms_tables.json`. Both the tools and the baselines call it. |
| Baselines | `backend/growth/baselines.py` | `keep_z` (stay on the same percentile) and two variants. The app falls back to `keep_z` when no model is available or the agent's answer is invalid, and says so. |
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
  requests are retried on HTTP 429/5xx with the server's suggested delay. The app's only model use is the chat
  assistant, run without extended thinking for speed (`TINYTREND_CHAT_THINKING`); the evaluation keeps thinking on. In the evaluation, failures caused by the API or server are not scored; they are retried on the next
  run, and a run stops after 5 in a row, keeping finished work.

## Forecast request flow

The app serves **one forecast: the validated method** named in `results/recommendation.json` (written by
`scripts/make_recommendation.py` from the study's results). No AI tier or strategy beat keep-percentile on the
held-out test children, so the app never runs the AI agent for a forecast; the agents stay in the research code and
their results are shown only on the Accuracy page.

1. When a child is opened, the browser requests the forecast (`POST /api/children/{id}/forecast`, body `{}`), which
   needs no model and returns at once. The forecast cards (6 and 12 months, with the "likely" range) sit above the
   chart, and the chart shows the forecast as a dashed line with its range shaded. Any other `method` is refused (422).
2. The server checks the session and that the child belongs to the account, loads its measurements, and sets the
   targets at last age + 6 and + 12 months. A target beyond 240 months returns 422.
3. `web/recommendation.py` (`recommended_forecast`) picks the configured method for the child's age
   (`servable_method`; only `keep_z` or `ridge_z` can be served, anything else becomes `keep_z`: keep_z under 9 years,
   ridge_z from 9 in the current config). If the config's swing rule applies (10-18 years and a height percentile that
   moved 10+ points over the last 12 months), the height values come from `z_trend` instead and the height range from
   z_trend's own test errors on those children; this rule was chosen post hoc on test. It then computes the forecast and adds the measured error range, the
   evidence behind it and a template explanation. Without the config file the app uses `keep_z` with no range and
   says why. The MCP server's `forecast_growth` and the chat assistant's `get_forecast` return the same forecast.

## Chat assistant

A side panel (open by default on a wide screen) lets a parent add data, ask why the forecast is what it is, and
talk about worries in plain language. It uses the same provider and keys as the forecast agent.

1. The browser posts the parent's new message and the open child's id to `POST /api/chat`. The server keeps the
   conversation per account: recent messages word for word, older ones as a summary (compressed every 20 rounds, in
   the background), and the children's key facts (measurements and the facts the parent shared, such as parents'
   heights or a diagnosis) in full in every prompt; facts are never compressed.
2. Intent recognition (`chat_intents.py`): one short model call classifies the message (small talk, off-topic, app
   help, recording data, growth status, a forecast question, a worried parent, health symptoms). The reply gets the
   base prompt plus only those intents' instructions (`chat_prompts.py`); small talk, off-topic and app questions get
   no tools. If the classification fails, the reply gets every instruction and tool.
3. `backend/agents/chat.py` runs the shared tool-use loop from `backend/agents/providers/` (at most 8 model calls). Its tools are registered in `chat_api.py` and call the
   same endpoint functions as the web forms, so every chat action is validated and limited to the logged-in account
   exactly like the forms. There are no delete tools.
4. The response holds the reply text and one action card per change (e.g. "Measurement added"); the browser shows the
   cards and reloads the changed children, so the chart and table update at once.
5. Explaining and reassuring: the numbers and judgements come from code (`web/growth_facts.py`: why the forecast
   follows its method, and whether anything is worth a doctor's look); the model only puts them into words, starts a
   worried parent's answer with their feeling, and never diagnoses.
6. Speed: the account's children are in the system prompt, so saving a measurement takes 3 model calls (intent,
   tool, reply); thinking is
   off (`TINYTREND_CHAT_THINKING`); with Gemini, chat calls may use the 2 per-minute slots the app keeps free in the
   shared rate limiter, so a reply does not wait behind running forecasts.
7. New tools (for example retrieval over growth guidelines) are added with the `@chat_tool` decorator; see
   `docs/DEVELOPMENT.md` section 5.7.
