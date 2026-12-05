# tinyTrend

An LLM agent that forecasts a child's height and weight 6 and 12 months ahead, with:

* **an app** (web app, also installable on a phone) to enter each child's measurements, switch between children, and see
  the history and the forecast on WHO/CDC percentile charts, plus a chat assistant that adds measurements and answers
  questions in plain language;
* **an evaluation notebook** that measures the agent's accuracy on the Berkeley Growth Study, compares tool tiers
  against simple baselines, and reports confidence intervals.

![App screenshot](docs/screenshots/app_desktop.png)

The app and the notebook import the same `backend/` modules, so the notebook measures exactly the agent the app runs.

**Research question.** When we give an LLM agent growth-chart calculation tools step by step, how does its error in
forecasting a child's height and weight 6 and 12 months ahead change, and does it beat the simple
"stay on the same percentile" rule? (Study A.) A second, smaller study asks whether the agent computes a single
percentile exactly, and how often it is confidently wrong on inputs with a catch, such as inches or an age past 20
years (Study B, the calculator audit).

**Model.** Every reported agent result uses `qwen3:8b` through Ollama (model ID `500a1f067a9f`), thinking on, one
repetition per task; confidence intervals come from resampling children. The app does **not** forecast with the AI
agent: no AI tier or strategy beat the simple baselines on the held-out test children, so the app serves only the
validated non-AI method (`results/recommendation.json`), shown with its measured error range.

**The app's forecast method.** One forecast per child, no method menu:

| Child at the last visit | Height | Weight | How it was chosen |
|---|---|---|---|
| under 9 years | `keep_z` (stay on the same percentile) | `keep_z` | dev rule fixed before the test run, applied per age band |
| 9 years and over | `ridge_z` (ridge model on recent percentile changes) | `ridge_z` | same rule; using age bands at all was decided after seeing the test results |
| 10-18 years **and** height percentile moved 10+ points in the last 12 months | `z_trend` (recent trend of the last 3 z-scores, damped by half) | `ridge_z` | post hoc, from the test subgroup analysis: test height MAE 0.52 / 1.14 cm at 6 / 12 months vs `keep_z` 1.01 / 1.72 and `ridge_z` 0.64 / 1.62 (29 children); the same direction on the 11 dev children it covers |

The AI agents (tiers 0-3, strategies) remain in the research code and the Accuracy page, not in the app's forecast.
The chat assistant uses a model only to talk; its `get_forecast` tool returns the same forecast as the card.

## Layout

Architecture, data storage, accounts and API-key handling: [docs/system_design.md](docs/system_design.md).
Developer guide (setup, modules, API, tests, how to add a tool or provider): [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

```
backend/
  app.py               FastAPI server for the app (puts together the modules in web/)
  growth/              growth curves and baselines, no LLM
    growth_ref.py      LMS z-score maths, WHO (0-24 m) / CDC (24-240 m) reference, centile curves, growth flags
    baselines.py       keep_z (main baseline), keep_z_mean3, z_trend
    ridge.py           ridge_z forecasts from saved weights (the app, the MCP server and the evaluation use it)
  agents/              the LLM agents
    agent.py           forecast agent (written once, runs on any provider; outputs through a strict
                       `submit_forecast` tool)
    chat.py            chat assistant on the same loop; its tools call the app's own API (add / look up data)
    tools.py           tool schemas the agent can call, grouped into ablation tiers 0-3
    strategies.py      forecast strategies (recipe, anchor, pct, pct_bounded, pct_retry, pct_neutral, pct_forced) and self-consistency
    percentile_agent.py  Study B agent: one measurement in, z-score and percentile out (tiers 0-1)
    error_codes.py     error conventions (infrastructure errors vs invalid outputs)
    providers/         the one tool-use loop both agents run on (loop.py) and the Claude / Gemini / Ollama
                       backends (anthropic_backend.py, gemini_backend.py, ollama_backend.py)
  web/                 the app server's parts: storage.py (SQLite), accounts.py (log-in, sessions),
                       api.py (children, measurements, forecasts), chat_api.py (chat tools),
                       recommendation.py (the app's one forecast, shared with the chat and MCP server)
  evaluation/
    tasks.py           builds hidden-future forecasting tasks from Berkeley data, dev/test split, noise and
                       shuffled-history controls
    task_sets.py       named task sets (quick, screen, pilot, dev, test, crossing, control) and sharding by child
    stat_baseline.py   ridge_z: fits the ridge regression on dev children and scores it
    calc_items.py, calc_scoring.py   Study B items with an exact answer key, and their scoring
    recommend.py       the app's method selection rule (dev only), the swing rule (post hoc) and measured error ranges (test)
    runner.py          runs baselines / agent tiers, appends rows to JSONL (resumable)
    metrics.py         MAE, z-score MAE, bias, hit rates, invalid rate, paired child-bootstrap CIs,
                       classification accuracy, tool-usage stats
  data_prep.py         downloads Berkeley (sitar, pinned commit) and builds the WHO/CDC LMS tables; checks SHA-256
  data/
    berkeley.csv       (built by data_prep.py, not committed) Berkeley Growth Study (sitar::berkeley): 136 children, 0-21 y, height and weight
    lms_tables.json    (built by data_prep.py, not committed) WHO 2006 and CDC 2000 LMS tables (height, weight, BMI; male/female)
  tests/               offline tests (a scripted fake client stands in for the API)
frontend/              the app UI (HTML/CSS/JS, Chart.js vendored, no build step)
notebooks/
  evaluation.ipynb     the evaluation, step by step (generated by scripts/make_notebook.py)
scripts/               headless runs (run_strategies.py), merging shards (merge_runs.py), report numbers and
                       figures (paper_results.py, calc_report.py), the app's recommendation (make_recommendation.py)
results/               raw rows of every run behind the report, with a field guide (results/README.md); latest_summary.json and recommendation.json (read by the app)
docs/design/           design documents: high-level, evaluation, product and agent design, team plan
```

## Setup

```bash
pip install -r requirements.txt
cd backend && python data_prep.py && cd ..  # downloads and builds the two data files (not committed), checks SHA-256
cp .env.example .env                     # then put your API key in .env (never commit it; .env is gitignored)
```

The app and the notebook read `.env` in the repository root. Variables already set in the shell win, so
`export GEMINI_API_KEY=...` before starting also works. Without any key the baselines still run.

The agent can use three providers (`TINYTREND_PROVIDER`), with the same prompts, tools, tiers and output validation:

| Provider | Key | Default model | Notes |
|---|---|---|---|
| `gemini` | `GEMINI_API_KEY` from https://aistudio.google.com/apikey | `gemini-flash-latest` (`TINYTREND_GEMINI_MODEL`) | free tier works; at most `TINYTREND_GEMINI_RPM` requests per minute (default 8) and HTTP 429 is retried |
| `anthropic` | `ANTHROPIC_API_KEY` | `claude-opus-5-5` (`TINYTREND_MODEL`, `TINYTREND_EFFORT`) | adaptive thinking, effort `medium` |
| `ollama` | none | `qwen2.5:7b` (`TINYTREND_OLLAMA_MODEL`) | free, local, see below |

If `TINYTREND_PROVIDER` is empty, the first provider with a key is used (Anthropic, then Gemini), otherwise Ollama.

### Free alternative: a local model through Ollama

```bash
ollama pull qwen2.5:7b                 # ~5 GB; any Ollama model with tool calling works
export TINYTREND_PROVIDER=ollama       # app; in the notebook set PROVIDER = "ollama" in section 0
export TINYTREND_OLLAMA_MODEL=qwen2.5:7b
```

Same prompts, tools, tiers and output validation as the Claude agent; only the model changes. Keep the Ollama app
running (it listens on localhost:11434; override with `OLLAMA_HOST`). Local 7B models are slower and less reliable at
tool calling, so report the invalid output rate next to MAE, and name the model in any result.

### Run the app

```bash
cd backend
uvicorn app:app --reload
```

Open http://localhost:8000 and create an account (username and password; passwords are stored as salted scrypt
hashes in `backend/data/app.db`, which is gitignored). Each account sees only its own children and measurements, and
they stay saved across log-outs and restarts. Children entered before accounts existed go to the first account created.
Click "load demo data" to load two children from the Berkeley data, or add your own.
Open **✦ Assistant** in the top bar to add data or ask questions by chat ("Leo was 102 cm and 16.5 kg today"); it needs
a model (API key or Ollama). Forecasts need no model or API key. On a phone on the same network,
start with `--host 0.0.0.0` and open the computer's IP address; "Add to Home Screen" installs it like an app.

### Run the evaluation

Open `notebooks/evaluation.ipynb` in Jupyter (or
[Google Colab](https://colab.research.google.com/github/YyyyiJin/tinytrend/blob/main/notebooks/evaluation.ipynb), which
works when the repository is public) and run all cells. Section 0 picks the provider (`gemini`, `anthropic` or `ollama`) and asks
for the API key if needed. Cells marked **CHECK** print `PASS` or stop. Section 3b runs the agent on one task, shows each
tool call next to the hidden truth, and estimates the cost (Claude), or the number of requests and running time (Gemini, Ollama), before the full run.
Configuration is in section 1:

| Setting | Default | Meaning |
|---|---|---|
| `SPLIT` | `"dev"` | iterate on prompts/tools with `dev`; run `test` once for the final numbers |
| `MAX_CHILDREN` | `10` | cost control; `None` = all children in the split |
| `TIERS` | `[0, 1, 2, 3]` | tool tiers to run |
| `REPS` | `1` | repetitions per task (use 3 for the final run) |
| `RUN_LLM_CONTROLS` | `False` | also run the noise / shuffled-history controls with the agent |

The notebook prints the number of agent calls before it runs them. Runs are resumable: re-running a cell skips work
already saved in `results/<RUN_NAME>/`.

### Reproduce the final results

The notebook is for exploring. The reported numbers come from this headless path, which runs on any machine with
Ollama and splits work across machines by child (`--shard i/n`); every command resumes where it stopped.

```bash
export TINYTREND_PROVIDER=ollama TINYTREND_OLLAMA_MODEL=qwen3:8b      # ollama list must show ID 500a1f067a9f
for t in tier0 tier1 tier2 tier3; do                                  # Study A, test split, one file per method
  python scripts/run_strategies.py --method $t --tasks test --run qwen3-8b_final/parts/main
done
python scripts/merge_runs.py --from results/qwen3-8b_final/parts/main --into results/qwen3-8b_final/main.jsonl --tasks test
python scripts/paper_results.py --run qwen3-8b_final --app-summary results/latest_summary.json   # report + app's Accuracy page

for t in calc0 calc1; do                                              # Study B, test items
  python scripts/run_strategies.py --method $t --tasks test --run qwen3-8b_final/parts/calc
done
python scripts/merge_runs.py --from results/qwen3-8b_final/parts/calc --into results/qwen3-8b_final/calc.jsonl --tasks test
python scripts/calc_report.py --run qwen3-8b_final                    # Study B table, H3, Figure 5
python scripts/fill_numbers.py --sheet                                 # every report number slot with its value
python scripts/build_paper.py                                          # paper/report.pdf, slots filled by code

python scripts/make_recommendation.py                                 # the app's method, swing rule and error ranges
```

The crossing subset, the controls and the strategy run use the same two scripts with `--tasks crossing`,
`--tasks control --control noise|shuffled` and `--method <strategy>`; the full run plan is in
[docs/design/evaluation_design.md](docs/design/evaluation_design.md). The baselines and `ridge_z` need no run: the
report scripts recompute them on the same tasks.

### Growth tools for any AI app (MCP)

`backend/mcp_server.py` serves the growth tools over the Model Context Protocol, so an MCP client such as Claude
Desktop or Claude Code can use them: z-scores and percentiles, centile curves, growth flags, unit conversion, and
`forecast_growth`, the app's recommended forecast with its measured "likely" range. It needs nothing beyond
`requirements.txt`. Add it to the client's MCP settings, with your own paths:

```json
{"mcpServers": {"tinytrend": {"command": "<repo>/.venv/bin/python", "args": ["<repo>/backend/mcp_server.py"]}}}
```

Checked end to end with the official MCP Python SDK client (`mcp` 2.3.0, protocol 2025-06-18): all six tools list and
answer, and bad input (an age past 240 months, an unknown tool) comes back as a tool error, not a crash.

### Tests

```bash
cd backend && python -m pytest -q tests
```

The tests need no API key: scripted fake clients stand in for Claude, Gemini and Ollama, and `test_notebook.py` executes the
whole notebook with it.

## Evaluation design

* **Tasks.** For each child and cutoff age (0.75, 1.25, 4, 7, 10, 12, 14, 16 y) the method sees every measurement up
  to the cutoff and forecasts the real follow-up visits about 6 and 12 months later (within ±1.2 months). Berkeley
  visits are quarterly to 2 y, yearly from 2 to 8 y, and half-yearly after, so ages 2-8 only have the 12-month horizon.
* **References.** WHO under 24 months, CDC from 24 months. Tasks whose targets cross 24 months are a separate hard
  subset: carrying a z-score across the switch alone gives about -1.3 cm bias in height.
* **Methods.** Baselines `keep_z` (main), `keep_z_mean3`, `z_trend`; agent tiers 0 (no tools), 1 (`compute_zscore`,
  `value_from_zscore`), 2 (+ `get_reference_curve`), 3 (+ `check_growth_flags`). No tool returns a forecast, so the
  agent's own judgment is what is being measured. Tier 3 is scored by classification accuracy (height and BMI
  categories of the forecast against the real follow-up), not MAE.
* **Metrics.** MAE (cm/kg), z-score MAE, bias, hit rates (≤1/2 cm, ≤0.5/1 kg, |Δz| ≤ 0.25), invalid output rate.
  Paired differences between methods on the same targets, 95% CI by bootstrap over children (1000 resamples).
* **Controls.** Positive: tools reproduce WHO/CDC medians. Negative: another child's history (error must rise sharply).
  Robustness: Gaussian noise (1 cm, 0.3 kg) on the visible history only.
* **Split.** Children are split 30% dev / 70% test by a hash of their id. Tune on dev, report test.
* **Primary endpoints** (fixed before the test run): height MAE pooled over both horizons on paired valid values;
  H1 = tier 2 minus tier 0, H2 = tier 2 minus `keep_z`, each supported only if its 95% child-bootstrap interval lies
  below zero.
* **Study B.** 301 test items built in code with an exact LMS answer key: 200 real visits and about 100 trap items
  (imperial units, the same value at 23.9 and 24.0 months, ages past 240 months, z = ±3.5). Tiers 0 and 1. H3 =
  silent-failure rate (a wrong answer with no warning), tier 1 minus tier 0. Baselines: always z = 0, and the exact
  formula on the raw input with no unit or range check.

## Division of work

From the commit history and the team plan; each member owns and presents their component.

| Member | Built | Owns in the final weeks |
| --- | --- | --- |
| Yi Jin | The first app (accounts, charts, forecast cards, chat assistant), the evaluation notebook, the baselines and controls, the report draft and its figure script (Nov 10-18); the subgroup analysis by age and percentile swing (H4, `analysis/subgroups/`, Dec) | Study A analysis, the final report and its figures |
| Lujia Yang | The shared tool-use loop, the error conventions, the module structure (growth, agents, web), removing the retrieval experiment, reviews and merges (Nov 18-22) | Product and engineering reviews, reproducibility checks |
| JJ (Jie Li) | Forecast strategies, the ridge_z baseline, task sets, sharding and the merge step; the design documents; all agent runs on two Macs (dev pilot, strategy screen, Study A test run); Study B; data retrieval; the recommended forecast and error range in the app (Nov 29-Dec) | What helped the agent, Study B |
| All | | Slides, two rehearsals, reviewing each other's pull requests |

## Use of AI tools

The course asks every team to disclose its use of AI tools. We used them heavily, and we treat their output as a
draft to be checked.

* **Writing code and documents.** Much of the code was written with AI coding assistants directed by team members.
  Commits authored `Claude` were made by Claude Code (Anthropic) in team members' sessions. JJ's commits were written
  with Claude Code and carry a `Co-Authored-By: Claude` line. The design documents in `docs/design/` were drafted
  with Claude and reviewed twice by OpenAI's GPT through the Codex CLI. The report draft (`paper/report.md`) was
  drafted with Claude Code.
* **How we checked it.** Every change runs the offline test suite. No number in the report is typed by hand:
  `scripts/paper_results.py` and `scripts/calc_report.py` generate all of them from the saved runs. Dev results were
  read before any test run. When an AI-written diagnosis was wrong (an early claim that the agent's losses came from
  skipped tool calls), we checked it against the data and corrected the documents.
* **The models under study.** `qwen3:8b` (and, in the app, Claude or Gemini when a key is set) are what the
  experiments measure, not authors of the project.

## Data sources

* Berkeley Growth Study, from the R package `sitar` (`sitar::berkeley`), Tuddenham & Snyder (1954).
* WHO Child Growth Standards (2006) and CDC 2000 growth charts, LMS parameters as distributed in the
  `rcpchgrowth` Python package data tables.
* Chart.js 4.4.1 (MIT), vendored in `frontend/vendor`.

Forecasts are for a course project and are not medical advice.
