# DoorMark developer guide

This guide is for anyone who continues work on DoorMark: how to run the project, how the code is organised, how the
modules fit together, and what to watch out for when changing them. The architecture diagram, accounts and data
storage, and API-key handling are described in [system_design.md](system_design.md); this guide links there instead of
repeating it. For the project's purpose and the evaluation design, see the [README](../README.md).

> Every command here was checked with Python 3.13 and the pinned `requirements.txt` (all 239 tests pass in about 20 s).

---

## 1. The project in one paragraph

An LLM agent forecasts a child's height and weight 6 and 12 months ahead. It has two entry points that share the same
`backend/` code:

- **Web app** (FastAPI + plain JS, installable on a phone): parents enter measurements and see WHO/CDC percentile
  charts with the forecast.
- **Evaluation notebook** (`evaluation/evaluation.ipynb`): measures the agent's accuracy on the Berkeley Growth Study
  and compares it with simple baselines.

Because both import the same modules, the notebook measures exactly the agent the app runs.

---

## 2. Setup

```bash
git clone https://github.com/YyyyiJin/DoorMark
cd DoorMark
python3.13 -m venv .venv && source .venv/bin/activate   # a virtual environment is recommended; results were made with 3.13
pip install -r requirements.txt
cp .env.example .env                                    # then put your API key in .env
```

- Versions in `requirements.txt` are pinned (the ones used for the committed results). Run the tests before upgrading
  any dependency.
- `.env` is in `.gitignore`: **never commit it**. The app and the notebook read `.env` in the repository root;
  variables already exported in the shell win over `.env` (see `load_dotenv()` in `backend/agents/providers/env.py`).
- You can develop without any key: the app falls back to the keep-percentile baseline, and the tests use fake clients
  with no network access.

### 2.1 Environment variables

| Variable | Default | Purpose | Read in |
|---|---|---|---|
| `TINYTREND_PROVIDER` | empty | `anthropic` / `gemini` / `ollama`. If empty: Anthropic if it has a key, else Gemini if it has a key, else Ollama | `agent.provider()` |
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | – | Gemini key from https://aistudio.google.com/apikey; the free tier works | `agent.py` |
| `TINYTREND_GEMINI_MODEL` | `gemini-flash-latest` | Gemini model. If the key cannot use it, an available flash model is picked automatically and a message is printed | `GeminiBackend` |
| `TINYTREND_GEMINI_RPM` | `8` | Maximum requests in any 60 s window (free keys have a low limit; a paid key can use e.g. 60). Requests go out at once while there is room. `<= 0` disables the limit | `RateLimiter` |
| `TINYTREND_GEMINI_RETRIES` | `6` | Retries on HTTP 429/5xx | `GeminiBackend` |
| `TINYTREND_CHAT_GEMINI_MODEL` | `gemini-flash-lite-latest` | The chat assistant's Gemini model (fast); the chat also uses a 15 s request timeout and moves to the fallback models below when it fails | `agents/chat.py` |
| `TINYTREND_CHAT_GEMINI_FALLBACKS` | `gemini-3.1-flash-lite,gemini-flash-latest,gemini-3.5-flash` | Comma-separated models the chat moves to at once when a model answers 503 (busy), 429 (free quota, counted per model), 504 or 404, or times out; a failed model is tried last for 5 minutes | `agents/chat.py` |
| `TINYTREND_CHAT_GEMINI_RPM` | `15` | The chat's own limit of requests in any 60 s window, apart from `TINYTREND_GEMINI_RPM` | `agents/chat.py` |
| `TINYTREND_GEMINI_API_VERSION` | `v1beta` | google-genai API version (function calling and model aliases need v1beta) | `agents/providers/gemini_backend.py` |
| `ANTHROPIC_API_KEY` (or `ANTHROPIC_AUTH_TOKEN`) | – | Claude key | `anthropic.Anthropic()` |
| `TINYTREND_MODEL` | `claude-opus-5-5` | Claude model | `GrowthAgent` |
| `TINYTREND_EFFORT` | `medium` | Claude effort (adaptive thinking) | `GrowthAgent` |
| `TINYTREND_CHAT_THINKING` | `off` | Extended thinking for the chat assistant (on Ollama it is turned on anyway for replies that save data) | `chat.py` |
| `TINYTREND_CHAT_DEADLINE_S` | `120` | Time limit of one chat reply: after it no new model call is made and the panel shows an error instead of "Thinking..." | `chat.chat()` |
| `TINYTREND_CHAT_CALL_TIMEOUT_S` | `60` | Timeout of one chat model call on Claude (Ollama: twice this, local models are slower) | `chat.AnthropicChat`, `chat.OllamaChat` |
| `TINYTREND_CHAT_EFFORT` | `low` | Claude effort for the chat assistant (lower = faster replies) | `chat.AnthropicChat` |
| `TINYTREND_OLLAMA_MODEL` | `qwen3:8b` | Local Ollama model; must support tool calling | `OllamaBackend` |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama address | `OllamaBackend` |
| `TINYTREND_DB` | `backend/data/app.db` | SQLite file path (the tests point it at a temporary file) | `storage.py` |

List the Gemini models your key can use:

```bash
cd backend && python -m agents.agent --list-models
```

Running `python -m agents.agent` with no arguments makes one tier 2 forecast for a small built-in example with the current
provider and prints the full result, which is a quick way to check the key and the network.

### 2.2 Local Ollama (free)

```bash
ollama pull qwen3:8b            # about 5 GB
export TINYTREND_PROVIDER=ollama
```

Keep the Ollama app running. Local 8B models are slower and less reliable at tool calling, so report the invalid output
rate and the model name next to any result.

---

## 3. Running the app

**Start it from inside `backend/`.** `backend/` itself is not a package: its folders `growth/`, `agents/`, `web/`
and `evaluation/` are imported from there (`from growth import growth_ref`, `from agents.agent import ...`):

```bash
cd backend
uvicorn app:app --reload
```

Then open http://localhost:8000.

> Common mistake: running `uvicorn backend.app:app` from the repository root fails with
> `ModuleNotFoundError: No module named 'growth_ref'`.

- The first start creates `backend/data/app.db` (gitignored).
- Create an account, then click "load demo data" to import two children from the Berkeley data (real measurements,
  made-up names and birth dates, first 8 years only).
- Phone: start with `uvicorn app:app --host 0.0.0.0`, open the computer's IP address on port 8000 from a phone on the
  same network, and use "Add to Home Screen" to install it.
- To leave your own database alone: `TINYTREND_DB=/tmp/dev.db uvicorn app:app --reload`.

### 3.1 Smoke test with curl

```bash
curl -s localhost:8000/api/status          # {"llm_available": ..., "provider": ..., "model": ...}
curl -s -c /tmp/c -H 'Content-Type: application/json' \
     -d '{"username":"devtest","password":"12345678"}' localhost:8000/api/auth/signup
curl -s -b /tmp/c -X POST localhost:8000/api/demo
curl -s -b /tmp/c -H 'Content-Type: application/json' \
     -d '{}' localhost:8000/api/children/1/forecast   # the app's one forecast (the validated method)
```

### 3.2 API

Apart from `/api/status`, `/api/reference`, `/api/accuracy`, sign-up and log-in, every endpoint needs the log-in
cookie (`tt_session`) and only reaches the account's own data; another account's child returns 404 (so ids are not
revealed).

| Method | Path | Description |
|---|---|---|
| POST | `/api/auth/signup` | Sign up and log in. `{username, password}`; username 3-32 chars `[a-z0-9_.@-]`, case-insensitive; password at least 8 chars |
| POST | `/api/auth/login` | Log in |
| POST | `/api/auth/logout` | Log out and delete the server-side session |
| GET | `/api/auth/me` | Current username |
| PATCH | `/api/auth/me` | Change username and/or password; needs `current_password`; a new password logs out other devices |
| GET | `/api/status` | Current provider, model, and whether it is available |
| GET / POST | `/api/children` | List / create children `{name, sex: male\|female, birth_date}` |
| PUT / DELETE | `/api/children/{cid}` | Update / delete a child (measurements are deleted with it) |
| GET / POST | `/api/children/{cid}/records` | List / add measurements `{date, height_cm?, weight_kg?}`; returns the full list with age and percentiles |
| PUT / DELETE | `/api/records/{rid}` | Update / delete a measurement |
| POST | `/api/children/{cid}/forecast` | Forecast `{method: "agent"\|"keep_z", tier: 0-3}`; targets are the last measurement's age + 6 and + 12 months |
| GET | `/api/reference` | Percentile curves `?sex=&measure=height\|weight&start=&end=` (months) |
| GET | `/api/accuracy` | Contents of `evaluation/results/latest_summary.json`, for the app's Accuracy page |
| POST | `/api/demo` | Add the two demo children |
| POST | `/api/chat` | Chat assistant `{messages: [{role: user, content}], child_id?}` (only the last message is used: the server keeps the conversation); returns `{reply, memo, actions, changed_children, error, served_model, intents}`; `error` is null or text for the user (`user_message()`, section 5.8). 503 if no model is available |
| GET | `/api/chat/history` | The conversation the chat panel shows (since the last New conversation) |
| POST | `/api/chat/new` | New conversation: the panel starts empty, the old conversation is kept as a summary |

The forecast response has a `notice` field: when no model is available or the agent's answer is invalid, the server
returns the `keep_z` baseline and explains why in `notice` ("Showing the keep-percentile baseline instead: ...", with
the run error passed through `user_message()`). The front end then marks that agent as failed instead of
drawing a duplicate line.

Validation: a measurement date cannot be before the birth date and age cannot exceed 240 months (20 years, the end of
the reference tables); height 30-230 cm, weight 0.5-250 kg; a forecast target beyond 240 months returns 422.

---

## 4. Repository layout

```
backend/
  app.py              FastAPI app: includes the routers in web/ and serves the front end (static files)
  growth/             growth curves and baselines (no LLM)
    growth_ref.py     LMS z-scores, WHO/CDC switch, centile curves, height/BMI categories, growth flags (pure functions)
    baselines.py      keep_z / keep_z_mean3 / z_trend, the non-LLM baselines
    ridge.py          ridge_z forecasts from saved weights (fitting is in evaluation/stat_baseline.py)
  agents/             the LLM agents
    agent.py          forecast agent (ForecastAgent + one thin class per provider), prompts, validation, provider selection
    chat.py           chat assistant: tool registry, ChatAgent on the shared loop, chat() (one reply)
    chat_intents.py   intent recognition: classifies the parent's message, decides whether the reply gets tools
    chat_prompts.py   the system prompt: base + tool rules + one section per intent, the children's facts, the summary
    chat_memory.py    memory, model side: when to compress, and the summary call
    tools.py          tool schemas for the agent, TIERS, the run_tool() executor, the submit_forecast output schema
    error_codes.py    error conventions: run error codes (infrastructure vs invalid output), tool error format
    providers/        loop.py: the one tool-use loop (run_tool_loop), Turn, Backend; anthropic_backend.py,
                      gemini_backend.py (rate limiter, retries), ollama_backend.py; env.py: .env loading
  web/                the app server's parts (FastAPI routers)
    storage.py        SQLite connection and schema; owned_child() / owned_record() / child_records()
    accounts.py       sign-up, log-in, sessions, account changes; current_user()
    api.py            children and measurement CRUD, forecasts, reference curves, accuracy, demo data
    chat_api.py       the chat assistant's tools (they call api.py's endpoint functions) and /api/chat*
    chat_store.py     memory, storage side: chat messages, the summary, the children's facts
    growth_facts.py   facts the chat explains and reassures with: forecast_why(), growth_check()
    recommendation.py the app's one forecast (age band's method keep_z / ridge_z, the swing rule's z_trend for
                      height, range, summary); api.py, chat_api.py and mcp_server.py all build it from here
  data_prep.py        downloads Berkeley and builds the LMS tables; data/ is not committed, run it once after cloning
  data/
    berkeley.csv      Berkeley Growth Study (136 children, 0-21 y)
    lms_tables.json   WHO 2006 + CDC 2000 LMS parameters
    app.db            SQLite created at run time (gitignored)
  evaluation/
    tasks.py          builds hidden-future forecasting tasks from Berkeley, dev/test split, noise and shuffled controls
    runner.py         runs baselines and agent tiers, appends rows to JSONL (resumable)
    metrics.py        MAE, z-MAE, bias, hit rates, invalid rate, child-level bootstrap CIs, classification, tool usage
  tests/              offline tests (fake clients stand in for the real APIs)
frontend/             index.html / app.js / style.css, Chart.js in vendor/, no build step
evaluation/            everything of the offline evaluation in one place (index: evaluation/README.md); the
                      evaluation library code stays in backend/evaluation/ because the app imports it
  evaluation.ipynb    the evaluation notebook (generated by evaluation/scripts/make_notebook.py; committed with run outputs)
  scripts/
    make_notebook.py  generates evaluation/evaluation.ipynb
    paper_results.py  generates the report's tables, numbers and figures
    build_paper.py    report.md -> report.pdf
    build_project_report.py  project_report.md -> project_report.pdf (the two-page report we submit)
  results/
    <RUN_NAME>/       one folder per run: summary.csv, paired.csv, classification.csv, adult_height.csv, figures/
                      and the raw *.jsonl predictions (committed for the runs behind the report; field guide in
                      evaluation/results/README.md)
    latest_summary.json  summary read by the app's Accuracy page
    recommendation.json  the app's forecast method and error ranges
  analysis/
    subgroups/        exploratory subgroup analysis by age and percentile swing (Table 6, Figure 6)
    agent/            agent behaviour analyses outside the report (explanations vs numbers, big moves, Study B label check)
paper/                report sources and generated files (see paper/README.md)
docs/                 design doc, this guide, screenshots
```

---

## 5. Core modules

### 5.1 growth/growth_ref.py: the single source of all arithmetic

- LMS method: `compute_zscore()`, `value_from_zscore()`, `lms()`. Ages are always in **months**.
- Reference switch: WHO below 24 months, CDC from 24 months (`SWITCH_AGE_M = 24.0`); `reference="who"|"cdc"` overrides it.
- Valid range 0-240 months; out-of-range or invalid input raises `GrowthRefError` (a subclass of `ValueError`).
- Shared helpers: `z_series()` (a child's z-scores for one measure, used by the baselines),
  `categories()` (height and BMI category of one measurement, used for forecasts and for the truth in scoring),
  `bmi()` and `MEASURE_KEY` (measure name -> record field).
- Both the tools and the baselines call these functions, so accuracy differences between methods cannot come from
  different arithmetic. **Do not write a second z-score implementation anywhere else.**

### 5.2 agents/tools.py: tools and tiers

| Tier | Tools |
|---|---|
| 0 | no calculation tools (only `submit_forecast`) |
| 1 | `compute_zscore`, `value_from_zscore` |
| 2 | tier 1 + `get_reference_curve` |
| 3 | tier 2 + `check_growth_flags` (scored by classification accuracy in the evaluation, not MAE) |

- Every tier has `submit_forecast`, the agent's **only** output channel (`strict: true`).
- No tool returns a forecast; the agent has to decide how the child will grow, which is exactly what is evaluated.
- `run_tool(name, args, tier)` rejects tools outside the tier and returns `(json_text, is_error)`; exceptions become a
  tool error (`{"error": ...}`, see section 5.8) for the model instead of crashing the loop. `run_allowed(name, args,
  allowed)` is the same with an explicit list: the agents pass the tools they offered, the MCP server its own list.
- The tiers are research only: the app serves no AI forecast (see 5.6).

### 5.3 agents/agent.py and agents/providers/: the agent loop

The tool-use loop exists **once**, in `providers.run_tool_loop()` (`agents/providers/loop.py`). Both agents are written once on top of it:
`agent.ForecastAgent` (the forecast) and `chat.ChatAgent` (the assistant). Each only says what to do with a model turn
(run the tools, check `submit_forecast`, send a reminder, or stop). `ForecastAgent`, the strategies and Study B's
`PercentileAgent` share `agent.ToolAgent`, which runs the offered tools, sends the one reminder and records usage;
each only adds how its submission is checked. A provider is a `Backend` that only knows its API:

| `Backend` method | Does |
|---|---|
| `start(system, tools, history)` | builds the provider-format conversation and tool declarations |
| `send(conv)` | one model call; appends the reply and returns a provider-neutral `Turn` (tool calls, text, stop reason, tokens) |
| `add_tool_results(conv, calls, results)` / `add_user_text(conv, text)` | append what the agent sends back |
| `errors` / `describe_error(e)` | API errors the loop catches, turned into a run error with an infrastructure code (section 5.8) |

So "only the model changes between providers" holds by construction, not by keeping copies in sync.

**Forced answer (strategies only).** A backend with `forced_answers = True` (today only Ollama) honours
`Conversation.force`, a `ForcedAnswer(name, schema, note)`: the next `send()` adds the note as a user message, offers no
tools and passes the schema as Ollama's `format`, so the reply is constrained to that JSON, which comes back as one call
of `name`. `ToolAgent` uses it only when a subclass sets `forced_answer` (strategy `pct_forced`): once per run, in place
of an invalid ending, when the model stops without submitting, when its submission fails the check, or for the last
allowed turn. `ForecastAgent.answer_schema()` pins the target ages (`pinned_schema()`: `predictions` becomes an object
with one required key per age, such as `"54_months"`), so a forced answer cannot leave one out; it is then checked like
any submission. The reason is logged in `extra["forced_answer"]`. The tiers never force, so their runs are unchanged.
The provider classes below only build a backend; they share one interface,
`forecast(sex, records, target_ages, language) -> AgentResult`.

| Class | Provider (backend) | Notes |
|---|---|---|
| `GrowthAgent` | anthropic (`AnthropicBackend`) | `client.beta.messages.create`, adaptive thinking (`thinking=False` turns it off; the app does this), `max_tokens=16000`; `use_fallbacks=True` turns on the server-side refusal fallback (app only; off in the evaluation so every scored answer comes from the model under test) |
| `GeminiGrowthAgent` | gemini (`GeminiBackend`) | google-genai SDK with automatic function calling off; global rate limit + 429/5xx retries; switches once to an available model on 404; `thinking=False` asks for no or minimal thinking (tries `thinking_level` minimal/low and `thinking_budget=0`, moving to the next on HTTP 400) |
| `OllamaGrowthAgent` | ollama (`OllamaBackend`) | `/api/chat` over the standard library's HTTP client, `num_ctx=16384`, no extra dependency |

**Gemini rate limit (`RateLimiter`).** One limiter is shared by all Gemini calls in the process: at most
`TINYTREND_GEMINI_RPM` calls in any 60 s window, sent at once while there is room. `wait(priority=True)` may use
`reserve` extra slots that normal calls leave free. The app sets `reserve=2` at start-up and the chat calls with
priority (`GeminiChat` builds its `GeminiBackend` with `priority=True`); the evaluation keeps `reserve=0`, so it gets the full rate.

**Thinking.** `make_agent(..., thinking=False)` turns extended thinking off. The evaluation runner and notebook keep
the default (on), so results stay comparable with earlier runs. (The app no longer runs forecast agents.)

Loop rules (in `ToolAgent._run()`, `ForecastAgent.forecast()` and `run_tool_loop()`, the same for every provider):

1. Same `SYSTEM_PROMPT` and `format_user_prompt()`.
2. At most `MAX_TURNS = 12` turns.
3. Tool calls are executed and their results sent back; a `submit_forecast` call is checked by `_validate()` and ends the loop.
4. If the model stops without calling any tool, one reminder ("Please call submit_forecast now") is added; a second
   stop is invalid (`no submit_forecast call`).
5. `_validate()`: one entry per target age (±0.6 months, `match_target()`), height 30-230 cm, weight 1-250 kg.

`AgentResult.error` is a run error (section 5.8): infrastructure errors are not scored and are retried, every other
code is an invalid model output.

`make_agent(tier, use_fallbacks)` picks the class from `provider()`; `has_credentials()` says whether the current
provider can be used (for Ollama it actually probes `/api/tags`).

### 5.4 growth/baselines.py

| Method | Rule |
|---|---|
| `keep_z` (main baseline) | carry the last measurement's z-score forward |
| `keep_z_mean3` | carry the mean z of the last 3 measurements forward |
| `z_trend` | extrapolate the linear z trend of the last 3 measurements, slope halved, z clipped to ±4 |

When L < 0 an LMS curve has an upper bound on z of `1/(-L·S)`; extrapolations are capped at 95 % of it so they never
become infinite (`growth_ref.forecast_value()`, shared with `ridge_z` and the pct strategies). The app serves `keep_z` whenever the config is missing or names a method it cannot serve.

`ridge_z` is split in two: `growth/ridge.py` predicts from weights, `evaluation/stat_baseline.py` fits them on the
dev children. The app and the MCP server only predict, with the weights saved in `evaluation/results/recommendation.json`
(the evaluated ones); without them they answer `keep_z` and say why. They never fit a model while answering.

### 5.5 The app server and the database

`app.py` only puts the server together. The endpoints are FastAPI routers in `web/`: `accounts.py` (log-in, sessions),
`api.py` (children, measurements, forecasts, reference curves, accuracy, demo data) and `chat_api.py` (chat).
A new group of endpoints gets its own module in `web/` with a `router = APIRouter()`, added to the loop in `app.py`.

The schema is in [system_design.md](system_design.md#accounts-and-data-storage). What matters when developing:

- No ORM, plain `sqlite3` (`storage.py`). `init_db()` runs when `app.py` is imported, with `CREATE TABLE IF NOT EXISTS` and adds `children.user_id` to
  old databases. **Add new columns the same way**: check `PRAGMA table_info` in `init_db()` and `ALTER TABLE`, so no
  one has to delete their database.
- Age and percentiles are not stored; `child_records()` computes them from the birth and measurement dates each time
  (30.4375 days per month).
- Every query that touches children filters by `user_id`. New endpoints should use `Depends(current_user)` and
  `owned_child(con, cid, user)` / `owned_record(con, rid, user)`, which answer 404 for another account's rows.
- `/` adds a `?v=` version based on the file's modification time to `app.js` and `style.css`, and `/` and `/static/*`
  are served with `Cache-Control: no-cache`, so a page reload always picks up front-end changes.

### 5.6 frontend/

- Plain HTML/CSS/JS with no bundler: edit and reload. Chart.js 4.4.1 is in `frontend/vendor/`.
- All requests go through the `api()` helper at the top of `app.js`.
- Opening a child requests the app's one forecast (`{"method": "recommended"}`, no model needed, returns at once):
  the validated method from `evaluation/results/recommendation.json` (the response's `method` is the age band's method and
  `height_method` is `z_trend` when the swing rule applied). There is no method menu and no Research view: the AI tiers
  and the other study methods are not offered as forecasts; their accuracy is on the Accuracy page.
- Layout of the child view: header, then the chart panel (Height/Weight), the **forecast cards**, and the chart below
  them; the measurement table comes last.
- `state.forecasts.rec.status` is `working` / `ok` / `failed`; call `renderForecast()` after changing it.
- Chat panel: `#chat` in `index.html`, code in the "chat assistant" section of `app.js` (see 5.7). After a reply
  that changed data, `afterChat()` reloads the child list and, if the open child changed, its records and chart.
- To change which method the app serves, re-run `evaluation/scripts/make_recommendation.py` (never edit app code); a new method
  has to be added to `recommendation.NON_AI` and validated in the evaluation first.

### 5.7 agents/chat.py: the chat assistant

A panel on the right of the app (the **✦ Assistant** button in the top bar; full screen on a phone) where a parent can
add children and measurements and ask questions in plain language, e.g. "Leo was 102 cm and 16.5 kg today" or
"what are Mia's latest percentiles?".

- **Request flow.** The browser sends the parent's new message to `POST /api/chat`, together with the id of the
  child that is open. The server adds the remembered conversation (see Memory), runs `chat.chat()` on the current
  provider (`chat.make_chat()`, same choice and keys as the forecast agent) and returns the reply text plus
  `actions`: one card per change ("Measurement added", "Remembered", ...). The browser shows the cards above the
  reply and reloads the children and measurements in `changed_children`, so the chart and table update at once.
  The assistant turn is stored as its `memo` (reply + a `[Done: ...]` line), so the model remembers what it changed.
- **Intents** (`chat_intents.py`, `chat_prompts.py`). Before the reply, one short model call classifies the parent's
  last message (with the 3 messages before it, so "yes" is read as the answer to the assistant's question) into at
  most two intents: `small_talk`, `off_topic`, `app_help`, `record_data`, `growth_status`, `forecast_question`,
  `worried`, `health_symptoms`. The answer is a `classify_intent` tool call (on Ollama: JSON constrained to the
  schema). The reply's system prompt is the base (identity, children, summary, style, safety floor)
  plus only those intents' sections, e.g. the reassurance playbook for `worried` or "never diagnose, see a doctor,
  urgent signs: get care now" for `health_symptoms`. `small_talk`, `off_topic` and `app_help` get **no tools**, so
  the model cannot wander into the child's data. If the classification fails, the reply gets every tool section and
  every tool, as before intents existed. The intents are returned in the response (`intents`, null on failure).
- **Memory** (`chat_memory.py`, `chat_store.py`). The server keeps the conversation per account in three parts:
  1. recent messages (`chat_messages`, not yet summarized), sent to the model word for word;
  2. a summary of older ones (`chat_memory.summary`): after a reply, once `COMPRESS_AT_ROUNDS = 20` rounds are
     waiting, all but the last `KEEP_ROUNDS = 2` are folded into the summary by one model call, in the background
     (after the response is sent). A failed summary leaves the messages, to be tried after the next reply;
  3. the children's key facts, **never compressed**: measurements (their table) and the facts the parent shared
     (`child_facts`: parents' heights, premature birth, a diagnosis, a long-term medicine, a doctor's advice, an
     ongoing worry), saved with the `save_child_fact` tool and put into every prompt in full, so a summary can
     neither lose nor distort them.
  The New conversation button (`POST /api/chat/new`) empties the panel and folds everything into the summary; after
  a reload the panel shows the conversation since then (`GET /api/chat/history`).
- **Tools call the API.** The tools are registered in `chat_api.py` and call the endpoint
  functions directly (`create_child`, `add_record`, `update_record`, `forecast`, ...), so they get the same validation
  and per-account checks as the forms. `HTTPException` / validation errors are turned into an error result for the
  model, which can then ask the user. Tools: `list_children`, `get_measurements`, `add_child`, `update_child`,
  `add_measurement`, `update_measurement`, `get_forecast` (the app's one forecast, the same as the card, with `why`
  facts that explain it), `check_growth` (whether anything is worth a doctor's look: `growth_facts.growth_check()`),
  `save_child_fact` / `forget_child_fact`, `compute_percentile`. Numbers and judgements come from code
  (`growth_facts.py`); the model only puts them into words. There are deliberately **no delete tools**: deleting stays a button with a confirmation.
- **Speed.** A simple request takes 3 model calls (the intent, then the tool call and the reply): the account's children (ids, birth dates, latest measurement)
  are put in the system prompt, so the model can save a measurement without looking them up first. Thinking is off
  by default (`TINYTREND_CHAT_THINKING`). With Gemini, chat calls have priority in the shared rate limiter, so a reply
  does not wait behind other model calls.
- **Gemini fallback models.** On a free key every model is now and then busy (503), out of quota (429) or too
  slow (504) for minutes at a time. The chat then moves to the next model of `TINYTREND_CHAT_GEMINI_FALLBACKS` at
  once (no waiting), and starts the next replies on a model that worked. The server log has one line per switch.
- **A failed reply says why.** The panel shows "Couldn't answer" with the reason in plain words (quota used up,
  provider overloaded, too slow, API key rejected, model not available, no internet; for the Gemini chat, how many
  models were tried and why each failed) and the raw error under Details (`error_codes.user_message()`).
- **A reply always ends.** Every chat model call has a timeout, and after `CHAT_DEADLINE_S` (120 s) a reply makes no
  new model call and returns the error `too slow`, which the panel shows with advice (a local model without a GPU
  is slow: set a `GEMINI_API_KEY`). The browser also gives up after 5 minutes if the connection is lost.
  On Ollama the chat turns thinking off and caps the output at 1024 tokens (with thinking on, qwen3 on a laptop
  without a GPU took minutes per call, and a reply makes several calls), except for replies that save data
  (`record_data`): there thinking is on, because without it qwen3:8b often describes a tool call instead of making it.
  A model without a thinking switch is detected (HTTP 400) and called without it.
- **Saves are checked in code.** A measurement is saved only with numbers the parent wrote in their last 3
  messages (`unwritten_values()`: a small model sometimes copied the last saved measurement from the prompt). A reply
  that says something was saved while no tool ran gets one reminder; if it claims it again, the parent is told that
  nothing was saved (`NOT_SAVED`), never a false "saved".
- **Loop.** At most `chat.MAX_TURNS = 8` model calls per message, on the same `run_tool_loop()` and backends as the
  forecast agent (`ChatAgent`; `AnthropicChat` / `GeminiChat` / `OllamaChat` only build the backend), so the chat
  shares Gemini's rate limiter, retries and model switching. The system prompt gives today's date (for "today",
  "yesterday"), the open child, unit conversion (in, lb, jin) and tells the model to ask instead of guessing.
- **Adding a chat tool** (e.g. a guideline search for answering parents' questions):

  ```python
  @chat_tool({"name": "search_guidelines", "description": "...",
              "input_schema": {"type": "object", "properties": {"query": {"type": "string"}},
                               "required": ["query"], "additionalProperties": False}})
  def _t_search_guidelines(user, args):
      return {"passages": [...]}            # a dict; raise ToolError("...") for a readable error
  ```

  Register it in `chat_api.py` (or another module imported at start-up). A tool that changes data adds
  `"_action": {"title", "detail", "child_id"}` to its result; it is shown as a card and removed before the model sees
  the result. Add a test to `tests/test_chat.py`.

### 5.8 agents/error_codes.py: error conventions

Every error text the agents produce, and how it is classified, is defined in `backend/agents/error_codes.py`. There are
three kinds of errors, each with one format:

| Kind | Where | Format | Built with |
|---|---|---|---|
| Tool error | result of a failed tool call, seen by the model | JSON `{"error": "<message>"}`, `is_error=True`; the agent log (`tool_calls[i].error`) keeps only the message | `tool_error(msg)`; `bad_arguments(exc)` gives `missing argument: x` / `bad arguments: ...`; `tool_error_message(text)` reads it back |
| Run error | `AgentResult.error`, `ChatResult.error`, the `error` column of result files | `<code>` or `<code>: <detail>` | `run_error(code, detail)`; read back with `error_code()` |
| HTTP error | app API | `HTTPException(status, detail)` with a plain-text `detail` (lower case, no final full stop), shown by the front end | `user_message(run_error)` turns a run error into text for a parent (chat `error`, forecast `notice`) |

Run error codes:

| Code | Group | Meaning |
|---|---|---|
| `api error` | infrastructure | the provider answered with an HTTP error (quota, 5xx, bad request) |
| `connection error` | infrastructure | no answer from the provider (network, timeout) |
| `ollama error` | infrastructure | the local Ollama server failed or is not running |
| `invalid forecast` | invalid output | `submit_forecast` failed `_validate()`, or a value is off the growth reference |
| `no submit_forecast call` | invalid output | the model stopped twice without submitting |
| `too many turns` | invalid output | the turn limit was reached |
| `refusal` | invalid output | the model declined |
| `max_tokens` | invalid output | the reply hit the output token limit |
| `no answer from the model` | invalid output | the provider returned no content (e.g. a safety filter) |

- **Infrastructure** errors are not the model's fault (`is_infra_error()`): the evaluation does not score them,
  retries them on the next run, and stops after 5 in a row (`runner.MAX_CONSECUTIVE_INFRA_ERRORS`).
- Every other code is an **invalid model output** and counts toward the invalid output rate.
- Codes are stored in result files, so never rename one; add a new code instead. `error_code()` also reads the older
  `api error 429: ...` format.
- Programming errors (unknown tier or baseline method, missing data file) are ordinary exceptions (`ValueError`,
  `RuntimeError`), not run errors: they should stop the program, not be scored.

**Catching exceptions.** Catch the narrowest type that the failure can raise, at the place that can do something
useful with it:

- `run_tool_loop()` guards only the model call (`backend.send()`) with `Backend.errors`. An exception from our own
  turn handling propagates, so a bug is never mistaken for a provider failure.
- Tool executors (`tools.run_tool()`, `chat.run_chat_tool()`) turn `GrowthRefError` / `ToolError` into a readable
  tool error and `KeyError` / `TypeError` / `ValueError` into `bad_arguments()`, so the model can correct its call.
- Code that skips or falls back on purpose (a measurement outside the reference in `growth_ref.z_series()`) catches only `GrowthRefError` and says why in a comment.
- `except Exception` is only for optional steps in the notebook (asking for a key, re-downloading the data), where
  the run must go on with the committed files.

---

## 6. Evaluation

### 6.1 Running the notebook

Open `evaluation/evaluation.ipynb` in Jupyter and run all cells. Section 0 chooses `PROVIDER`; section 1 is the
configuration:

| Setting | Default | Meaning |
|---|---|---|
| `RUN_NAME` | `f"{PROVIDER}_run1"` | output folder `evaluation/results/<RUN_NAME>/`; use a new name per model so results do not mix |
| `SPLIT` | `"dev"` | iterate on prompts/tools with dev; run test once for the final numbers |
| `MAX_CHILDREN` | `10` | cost control; `None` = all |
| `TIERS` | `[0, 1, 2, 3]` | tiers to run |
| `REPS` | `1` | repetitions per task (3 for the final run) |
| `RUN_LLM_CONTROLS` | `False` | also run the noise / shuffled-history controls with the agent |
| `WORKERS` | anthropic 4, gemini 2, otherwise 1 | parallel calls |

- The notebook prints how many agent calls a run needs; section 3b tries one task first and estimates cost/time.
- Cells marked **CHECK** print `PASS` or stop.
- Runs are resumable: (method, rep, task) combinations already in `evaluation/results/<RUN_NAME>/*.jsonl` are skipped, and
  infrastructure errors are not written, so they are retried next time.
- The end of the run overwrites `evaluation/results/latest_summary.json`, which is what the app's Accuracy page shows.

### 6.2 Changing the notebook

**`evaluation/scripts/make_notebook.py` is the notebook's source.** Do not edit cells in Jupyter and commit them:

```bash
python evaluation/scripts/make_notebook.py      # regenerates evaluation/evaluation.ipynb (without outputs)
```

The committed notebook contains the outputs of a run, and regenerating it clears them. When you only change code,
regenerate, check that the tests pass, then run it in Jupyter and save with outputs before committing.
`tests/test_notebook.py` finds configuration lines such as `PROVIDER     = "gemini"` and
`RUN_NAME     = f"{PROVIDER}_run1"` by exact text. **If you change how these lines are written, update the test too**
(it asserts that the `RUN_NAME` line was replaced, so the test never writes into a real results folder).

### 6.3 How tasks are built (evaluation/tasks.py)

- Cutoff ages: 0.75, 1.25, 4, 7, 10, 12, 14, 16 years; targets are the real follow-up visits about 6 and 12 months
  after the cutoff (±1.2 months).
- Tasks that cross 24 months (the WHO→CDC switch) are excluded by default and form a separate hard subset
  (`include_crossing=True`, which also adds cutoffs at 1.5 and 1.75 years).
- Dev/test is split 30 % / 70 % by a hash of the child id (`split_of()`), so a child is never in both.
- Supplementary experiment: `build_adult_tasks()` forecasts height at 18 years.

### 6.4 Report

See [paper/README.md](../paper/README.md):

```bash
python evaluation/scripts/paper_results.py                 # baselines only (no key needed)
python evaluation/scripts/paper_results.py --run <run>     # adds the agent rows from evaluation/results/<run>/
python evaluation/scripts/build_paper.py                   # needs pandoc and Chromium
python evaluation/scripts/build_project_report.py          # the two-page project report
```

`paper/tables.md`, `paper/numbers.json` and `paper/figures/` are generated; do not edit them by hand.

---

## 7. Tests

```bash
cd backend && python -m pytest -q tests
```

- No API key or network is needed: `FakeClient`, `FakeGeminiClient` and `FakeOllamaHttp` in `tests/fake_client.py`
  stand in for the three providers. The fake agent computes the last z-score, keeps it at each target age and submits,
  so with tools its forecast must **equal `keep_z`**; that is how the tests check the agent loop. Because every
  provider runs the same `run_tool_loop()`, these tests mostly check each backend's request and response conversion.
- `test_all.py`: LMS maths, agreement with `rcpchgrowth`, tier gating, invalid outputs, the end-to-end evaluation
  pipeline, provider switching, infrastructure errors not being scored, the rate limiter (sliding window and
  priority), Gemini model switching, and the Gemini thinking-off fallback.
- `test_accounts.py`: sign-up and log-in, account isolation, migration of an old database, editing the account,
  children and records (with `TINYTREND_DB` pointing at a temporary database).
- `test_chat.py`: the chat loop on all three providers with scripted fakes (adds a measurement through the real
  API), account isolation and validation of the chat tools, log-in / no-model / bad-request answers of `/api/chat`,
  and that the children are in the prompt with thinking off. The fakes also answer the intent classifier.
- `test_chat_timeouts.py`: a reply always ends (time limit, Ollama thinking switch and output cap, fallback for a
  model without thinking), saves checked in code (parent's numbers, false "saved" claims), the feet message.
- `test_gemini_fallback.py`: the Gemini chat moves to the next model on 503/429/504/404 and on httpx and httpx2
  timeouts, tries a failed model last next time, replaces earlier thought signatures after a switch, and the
  evaluation still waits and retries; the failure reasons the chat panel shows.
- `test_chat_memory.py`: intent parsing and fallback, the prompt and tools per intent (no tools for small talk),
  the server-side memory (per account), compression after `COMPRESS_AT_ROUNDS` rounds with the facts kept in full,
  a failed summary, New conversation, and the child-fact tools' account checks.
- `test_growth_facts.py`: `forecast_why()` and `growth_check()` (routine / check-up / doctor, measuring mistakes, the
  WHO/CDC switch) and the chat tools that return them.
- `test_notebook.py`: executes the whole notebook with the fake client, then deletes its temporary results and restores
  `latest_summary.json`. It needs a Jupyter kernel named `python3` (`ipykernel` is in the requirements).

Run the full test suite before every commit.

To measure Python line and branch coverage, run these commands from the repository root after installing the
project requirements and preparing the data:

```bash
python -m pip install "coverage>=7.10,<8"
python -m coverage run -m pytest -q backend/tests
python -m coverage combine
python -m coverage report --show-missing
```

The report includes backend and script code exercised by the pytest process, the notebook kernel and Python
command-line tests. Browser JavaScript is outside the Python coverage report.

---

## 8. Common tasks

### 8.1 Add a tool

1. Implement a pure function in `growth_ref.py` that raises `GrowthRefError` on bad input.
2. Add its JSON schema to `TOOL_SPECS` in `tools.py` (`additionalProperties: false`) and a branch in `run_tool()`.
   It must return a **JSON object (dict)**: Gemini passes the `json.loads` result as the function response, and a
   list or a bare number fails.
3. Decide which tier gets it. Changing an existing tier makes old results incomparable; adding a new tier (e.g. 4) is
   safer. Then also raise the `le=3` limit on `ForecastIn.tier` in `api.py` and add the tier to the notebook
   configuration and `paper_results.py`.
4. A tool must never return the forecast itself, or the evaluation no longer measures the agent's judgment.
5. Add tests to `test_all.py` (at least tier gating and one computed value).

### 8.2 Add a model provider

1. Write a `Backend` subclass in a new `agents/providers/<name>_backend.py` (the methods in section 5.3) and export
   it from `agents/providers/__init__.py`. Do not write a loop: the forecast
   agent and the chat get it from `run_tool_loop()`. Then add a thin class in `agent.py`
   (`class XGrowthAgent(ForecastAgent)` that builds the backend) and one in `chat.py` (`class XChat(ChatAgent)`).
2. List exactly the provider's own failure types in `Backend.errors`: the SDK's API errors, plus the HTTP library's
   network errors if the SDK does not wrap them (Gemini: `httpx.TransportError`). Never a broad type such as
   `ValueError` or `Exception`: anything listed there is recorded as an infrastructure error and silently retried.
   `describe_error()` must return `run_error(<infrastructure code>, detail)`. A new kind of failure gets a new code in `error_codes.py` (section 5.8).
3. Update `PROVIDERS`, `provider()`, `has_credentials()`, `current_model()` and `make_agent()`.
4. Write a fake client in `tests/fake_client.py` and add a "with tools it equals keep_z" test to `test_all.py`.
5. Update `.env.example`, the provider table in the README, section 0 of `evaluation/scripts/make_notebook.py` (`PROVIDER`
   options and `WORKERS`), and section 2.1 of this guide.

### 8.3 Add a baseline

Add a branch to `predict_baseline()` in `baselines.py` and add the name to `BASELINES`; `run_baselines()` picks it up
automatically. To show it in the app or on the Accuracy page, also update `METHODS` / `METHOD_NAME` in `frontend/app.js`.

### 8.4 Refresh the data

```bash
cd backend && python data_prep.py            # build missing files, then verify both
cd backend && python data_prep.py --force    # rebuild both from the sources
cd backend && python data_prep.py --check    # verify only, no download
```

The data files are not committed (course rule); every clone builds them once. The run outputs in `evaluation/results/` are committed, and they include the true value of every scored target (`evaluation/results/README.md`). Berkeley comes from CRAN's GitHub mirror
of sitar at a pinned commit (sitar 1.3.0) and the LMS tables from `rcpchgrowth` (pinned in `requirements.txt`).
Both files are checked against the SHA-256 values in `data_prep.CHECKSUMS`, so every machine scores on identical
data. A mismatch is an error: the upstream data or the `rcpchgrowth` version changed, and every existing result would
need to be re-run. The tests stop at start-up with this command when the files are missing.

### 8.5 Update the screenshots

The screenshots in `docs/screenshots/` show the app with the demo data and no model configured. To retake them, start
the app with a fresh database (`TINYTREND_DB=/tmp/shots.db`), create an account, click "load demo data", and capture
the Children page (1280 px wide), the Accuracy page, and the Children page on a phone-sized viewport.

The Accuracy page reads `evaluation/results/latest_summary.json` (written by `evaluation/scripts/paper_results.py --app-summary
evaluation/results/latest_summary.json`, so it shows the report's test-set numbers) and `evaluation/results/recommendation.json` (the
forecast card's method and its measured ranges, from `evaluation/scripts/make_recommendation.py`).

---

## 9. Deployment and limits

- It is meant for **local or small-scale use** (a classroom, a home network) over plain HTTP.
- Before a public deployment, add at least HTTPS with the cookie's `Secure` flag, log-in rate limiting and password reset.
- SQLite is a single file and suits one process; do not run several workers that write at once. Back up by copying
  `app.db` (or the file `TINYTREND_DB` points to).
- API keys stay on the machine that runs the server or notebook. They are never sent to the browser and never written
  to the database, logs or notebook outputs.
- Agent requests are slow (Gemini's free tier is paced at 8 requests per minute, and a forecast may take several
  turns); the front end shows the elapsed time. The baseline always returns at once.
- The reference tables cover 0-20 years only. Forecasts are for a course project and are not medical advice.

---

## 10. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: No module named 'growth_ref'` | The server was not started from `backend/`; see section 3 |
| The app says "No model available for provider 'ollama'" | With no key the provider defaults to Ollama, which is not running; put a key in `.env` and set `TINYTREND_PROVIDER` |
| Gemini keeps returning 429 | Free-tier limit; lower `TINYTREND_GEMINI_RPM` or wait for the quota, then re-run (the notebook resumes) |
| "Gemini model '...' is not available for this key" | It switched models automatically; run `python -m agents.agent --list-models` and set `TINYTREND_GEMINI_MODEL` |
| The evaluation stops after 5 API/server errors in a row | Check the network, key or Ollama; finished work is saved, so re-run the cell to continue |
| A front-end change does not show | Rare (versioned URLs and no-cache); check that you edited the file under `frontend/` and the server is running |
