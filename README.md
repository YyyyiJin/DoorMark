# DoorMark

DoorMark (formerly tinyTrend; the `TINYTREND_*` settings keep the old name) is a web app for tracking children's measurements on WHO/CDC growth charts and forecasting height and weight
6 and 12 months ahead. Forecast cards use statistical methods and run without an LLM or API key. The optional chat
assistant uses an LLM for natural-language questions and measurement entry. Its forecast tool returns the same numbers
as the cards.

The offline evaluation uses the Berkeley Growth Study to compare LLM tool tiers and statistical baselines. The app
and evaluation share the growth-chart calculations and baseline implementations.

![App screenshot](docs/screenshots/app_desktop.png)

**Research question.** When we give an LLM agent growth-chart calculation tools step by step, how does its error in
forecasting a child's height and weight 6 and 12 months ahead change, and does it beat the simple
"stay on the same percentile" rule? (Study A.) A second, smaller study asks whether the agent computes a single
percentile exactly, and how often it is confidently wrong on inputs with a catch, such as inches or an age past 20
years (Study B, the calculator audit).

**Model.** Every reported agent result uses `qwen3:8b` through Ollama (model ID `500a1f067a9f`), thinking on, one
repetition per task; confidence intervals come from resampling children. The app does **not** forecast with the AI
agent: no AI tier or strategy beat the simple baselines on the held-out test children, so the app serves only the
validated non-AI method (`evaluation/results/recommendation.json`), shown with its measured error range.

**The app's forecast method.** One forecast per child, no method menu:

| Child at the last visit | Height | Weight | How it was chosen |
|---|---|---|---|
| under 9 years | `keep_z` (stay on the same percentile) | `keep_z` | method chosen on dev for this band. Serving separate age bands was decided after the test results |
| 9 years and over | `ridge_z` (ridge model on recent percentile changes) | `ridge_z` | method chosen on dev for this band. Serving separate age bands was decided after the test results |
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
evaluation/            the offline evaluation in one place (see evaluation/README.md); the library code it runs
                       is backend/evaluation/, which the app also imports
  evaluation.ipynb     the evaluation, step by step (generated by evaluation/scripts/make_notebook.py)
  scripts/             headless runs (run_strategies.py), merging shards (merge_runs.py), report numbers and
                       figures (paper_results.py, calc_report.py), the app's recommendation (make_recommendation.py)
  results/             raw rows of every run behind the report, with a field guide (results/README.md);
                       latest_summary.json and recommendation.json (read by the app)
  analysis/subgroups/  exploratory subgroup analysis by age and percentile swing (H4; Table 6, Figure 6)
  analysis/agent/      agent behaviour analyses outside the report (explanations vs numbers, big moves)
docs/design/           design documents: high-level, evaluation, product and agent design, team plan
paper/                 the two-page project report (project_report.pdf), the full technical report (report.pdf),
                       generated numbers, tables and figures
slides/                final presentation (PPTX with speaker notes)
```

## Setup

**Dependencies.** Python packages, pinned: [`requirements.txt`](requirements.txt) (FastAPI, uvicorn, pandas, numpy,
matplotlib, Jupyter, pytest, pyreadr, rcpchgrowth, pypdf, and the Anthropic and Google GenAI SDKs). Outside Python, and
only for the optional parts: [Ollama](https://ollama.com) with `qwen3:8b` to rerun the agent locally or use the free chat
model; an Anthropic or Gemini API key for the hosted chat model; Pandoc and Chrome/Chromium to rebuild the report PDFs.
The app, the tests and reproducing the reported numbers need none of these.

Use Python 3.13, the version used for the reported results. Clone with a GitHub account that has repository access.
Data preparation needs internet access and verifies the SHA-256 checksums of the downloaded and generated data.

```bash
git clone https://github.com/YyyyiJin/DoorMark.git
cd DoorMark
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python backend/data_prep.py
```

### Run the app

From the repository root with the virtual environment active:

```bash
python -m uvicorn app:app --app-dir backend
```

Open http://localhost:8000, create an account, and select **Load demo data**. Open a demo child to see the growth
chart and the 6- and 12-month forecast cards. Accounts and measurements persist in the local, gitignored
`backend/data/app.db`. Passwords are stored as salted scrypt hashes.

To try the app on a phone on the same network, add `--host 0.0.0.0` to the startup command and open the
computer’s IP address on the phone. Use “Add to Home Screen” to install it as a web app.

### Enable the optional chat assistant

Choose a model provider below and restart the app after configuring it. For a hosted provider, copy
`.env.example` to `.env` in the repository root if you have no local copy, then add your own key. Shell variables
take precedence. The local `.env` is gitignored.

Open **✦ Assistant** for a demo child and ask “Show the latest measurements for this child.” Compare the answer
with the measurement table. You can also ask it to add a measurement and check that it appears in the table.

The agent can use three providers (`TINYTREND_PROVIDER`), with the same prompts, tools, tiers and output validation:

| Provider | Key | Default model | Notes |
|---|---|---|---|
| `gemini` | `GEMINI_API_KEY` from https://aistudio.google.com/apikey | `gemini-flash-latest` (`TINYTREND_GEMINI_MODEL`) | free tier works; at most `TINYTREND_GEMINI_RPM` requests per minute (default 8) and HTTP 429 is retried |
| `anthropic` | `ANTHROPIC_API_KEY` | `claude-opus-5-5` (`TINYTREND_MODEL`, `TINYTREND_EFFORT`) | adaptive thinking, effort `medium` |
| `ollama` | none | `qwen3:8b` (`TINYTREND_OLLAMA_MODEL`) | free, local, see below |

If `TINYTREND_PROVIDER` is empty, the first provider with a key is used (Anthropic, then Gemini), otherwise Ollama.

### Free alternative: a local model through Ollama

```bash
ollama pull qwen3:8b                   # ~5 GB, the model behind the report; any Ollama model with tool calling works
export TINYTREND_PROVIDER=ollama       # app; in the notebook set PROVIDER = "ollama" in section 0
export TINYTREND_OLLAMA_MODEL=qwen3:8b
```

Same prompts, tools, tiers and output validation as the Claude agent; only the model changes. Keep the Ollama app
running (it listens on localhost:11434; override with `OLLAMA_HOST`). Local 8B models are slower and less reliable at
tool calling, so report the invalid output rate next to MAE, and name the model in any result. For the app's chat
assistant, a local 8B model without a GPU is slow (a reply can take minutes and then ends with a "too slow" message);
for a deployed app set a `GEMINI_API_KEY` (free) so the chat uses the fast Gemini model.

### Run the evaluation

Open `evaluation/evaluation.ipynb` in Jupyter (or
[Google Colab](https://colab.research.google.com/github/YyyyiJin/DoorMark/blob/main/evaluation/evaluation.ipynb), which
works when the repository is public) and run all cells. Section 0 picks the provider (`gemini`, `anthropic` or `ollama`) and asks
for the API key if needed. Cells marked **CHECK** print `PASS` or stop. Section 3b runs the agent on one task, shows each
tool call next to the hidden truth, and estimates the cost (Claude), or the number of requests and running time (Gemini, Ollama), before the full run.
Configuration is in section 1:

| Setting | Default | Meaning |
|---|---|---|
| `SPLIT` | `"dev"` | iterate on prompts/tools with `dev`; run `test` once for the final numbers |
| `MAX_CHILDREN` | `10` | cost control; `None` = all children in the split |
| `TIERS` | `[0, 1, 2, 3]` | tool tiers to run |
| `REPS` | `1` | repetitions per task (the reported run used 1) |
| `RUN_LLM_CONTROLS` | `False` | also run the noise / shuffled-history controls with the agent |

The notebook prints the number of agent calls before it runs them. Runs are resumable: re-running a cell skips work
already saved in `evaluation/results/<RUN_NAME>/`.

### Reproduce the final results

To regenerate the main tables and figures from the committed model outputs, run from the repository root after data
preparation. This path needs no model server or API key.

```bash
python evaluation/scripts/paper_results.py --run qwen3-8b_final
python evaluation/scripts/calc_report.py --run qwen3-8b_final
python evaluation/scripts/fill_numbers.py --sheet
```

To build the PDFs, install Pandoc and Chrome or Chromium, then run `python evaluation/scripts/build_project_report.py`
(the two-page project report we submit, `paper/project_report.pdf`) and `python evaluation/scripts/build_paper.py` (the full
technical report). Set `CHROME` to the executable path if the script cannot find it. See
[paper/README.md](paper/README.md) for the figure sources and subgroup analysis.

To rerun model inference, start Ollama, run `ollama pull qwen3:8b`, and verify that `ollama list` shows model ID
`500a1f067a9f`. Use a new run directory so the committed results stay available for comparison. The recorded
configuration uses a 16,384-token context, default model thinking and one repetition per task. The following
replays the primary forecasts, the exploratory strategy, the controls and the calculator audit.

```bash
export TINYTREND_PROVIDER=ollama TINYTREND_OLLAMA_MODEL=qwen3:8b
RUN=qwen3-8b_replay

for t in tier0 tier1 tier2 tier3 pct_retry; do
  python evaluation/scripts/run_strategies.py --method "$t" --tasks test --run "$RUN/parts/main"
done
for t in tier0 tier2; do
  python evaluation/scripts/run_strategies.py --method "$t" --tasks crossing --run "$RUN/parts/crossing"
done
for c in noise shuffled; do
  python evaluation/scripts/run_strategies.py --method tier2 --tasks control --control "$c" --run "$RUN/parts/$c"
done
for t in calc0 calc1; do
  python evaluation/scripts/run_strategies.py --method "$t" --tasks test --run "$RUN/parts/calc"
done

python evaluation/scripts/merge_runs.py --from "evaluation/results/$RUN/parts/main" --into "evaluation/results/$RUN/main.jsonl" --tasks test
python evaluation/scripts/merge_runs.py --from "evaluation/results/$RUN/parts/crossing" --into "evaluation/results/$RUN/crossing.jsonl" --tasks crossing
for c in noise shuffled; do
  python evaluation/scripts/merge_runs.py --from "evaluation/results/$RUN/parts/$c" --into "evaluation/results/$RUN/$c.jsonl" --tasks control
done
python evaluation/scripts/merge_runs.py --from "evaluation/results/$RUN/parts/calc" --into "evaluation/results/$RUN/calc.jsonl" --tasks test
python evaluation/scripts/paper_results.py --run "$RUN"
python evaluation/scripts/calc_report.py --run "$RUN"
```

Full inference can take many hours. Inference can resume from existing parts and be split by child using
`--shard i/n`. Fresh model responses can vary. The reporting commands update the generated artifacts under
`paper/`. See [the evaluation design](docs/design/evaluation_design.md) for the run plan.

### Growth tools for any AI app (MCP)

`backend/mcp_server.py` serves the growth tools over the Model Context Protocol, so an MCP client such as Claude
Desktop or Claude Code can use them: z-scores and percentiles, centile curves, growth flags, unit conversion, and
`forecast_growth`, the app's recommended forecast with its measured "likely" range. It needs nothing beyond
`requirements.txt`. Add it to the client's MCP settings, with your own paths:

```json
{"mcpServers": {"doormark": {"command": "<repo>/.venv/bin/python", "args": ["<repo>/backend/mcp_server.py"]}}}
```

Checked end to end with the official MCP Python SDK client (`mcp` 2.3.0, protocol 2025-06-18): all six tools list and
answer, and bad input (an age past 240 months, an unknown tool) comes back as a tool error, not a crash.

### Tests

```bash
cd backend && python -m pytest -q tests
```

All 239 tests pass offline in about a minute. The tests need no API key: scripted fake clients stand in for Claude, Gemini and Ollama, and `test_notebook.py` executes the
whole notebook with it.

## Evaluation design

* **Tasks.** For each child and cutoff age (0.75, 1.25, 4, 7, 10, 12, 14, 16 y) the method sees every measurement up
  to the cutoff and forecasts the real follow-up visits about 6 and 12 months later (within ±1.2 months). Berkeley
  visits are quarterly to 2 y, yearly from 2 to 8 y, and half-yearly after, so ages 2-8 only have the 12-month horizon.
* **References.** WHO under 24 months, CDC from 24 months. Tasks whose targets cross 24 months are a separate hard
  subset: carrying a z-score across the switch alone gives about -1.4 cm bias in 6-month height.
* **Methods.** Baselines `keep_z` (main), `keep_z_mean3`, `z_trend`, and the statistical baseline `ridge_z`; agent tiers 0 (no tools), 1 (`compute_zscore`,
  `value_from_zscore`), 2 (+ `get_reference_curve`), 3 (+ `check_growth_flags`). No tool returns a forecast, so the
  agent's own judgment is what is being measured. All four tiers are included in the final forecast MAE comparison.
* **Metrics.** MAE (cm/kg), z-score MAE, bias, hit rates (≤1/2 cm, ≤0.5/1 kg, |Δz| ≤ 0.25), invalid output rate.
  Paired differences between methods on the same targets, 95% CI by bootstrap over children (1000 resamples).
* **Controls.** Positive: tools reproduce WHO/CDC medians. Negative: another child's history (error must rise sharply).
  Robustness: Gaussian noise (1 cm, 0.3 kg) on the visible history only.
* **Split.** Children are split 30% dev / 70% test by a hash of their id. Tune on dev, report test.
* **Primary endpoints** (fixed before the test run): height MAE pooled over both horizons on paired valid values;
  H1 = tier 2 minus tier 0, H2 = tier 2 minus `keep_z`, each supported only if its 95% child-bootstrap interval lies
  below zero.
* **Study B.** 301 test items built in code with an exact LMS answer key: 200 real visits and 101 trap items
  (imperial units, the same value at 23.9 and 24.0 months, ages past 240 months, z = ±3.5). Tiers 0 and 1. H3 =
  silent-failure rate (a wrong answer with no warning), tier 1 minus tier 0. Baselines: always z = 0, and the exact
  formula on the raw input with no unit or range check.

## Division of work

From the commit history and the merged pull requests; each member owns and presents their component.

| Member | Contributions |
| --- | --- |
| Yi Jin | The first version of the app (accounts, WHO/CDC charts, forecast cards, chat assistant), the evaluation notebook, the baselines and controls, the developer guide, the first report draft and its figure script, a faster chat and forecasts with visible progress (Nov 10-19). In December: the subgroup analysis by age and percentile swing (H4, `evaluation/analysis/subgroups/`), the app rule that serves only validated forecast methods (with z_trend for volatile teenagers), the Accuracy page's error state, and chatbot testing and tuning: a faster Gemini chat that stays within its answer boundaries and no longer invents forecast ranges |
| Lujia Yang | The shared tool-use loop that every provider and both studies run on, the error conventions, the module structure (growth, agents, web), removing the retrieval experiment, Windows support (Nov 18-Dec 2). In December: the `pct_forced` strategy and its dev check, the single place that builds the app's recommended forecast, the chat assistant's forecast explanations, reassurance, intent routing and server-side memory, and chat reliability (no reply hangs, measurements saved through the chat are checked in code, Gemini falls back to other models with a clear error). Reviews and merges |
| Jie Li (JJ) | The design documents that fixed the hypotheses before the test run; task sets, sharding and the merge step; all agent runs on two Macs (dev pilot, strategy screen, Study A test run); Study B and its app guardrails; the ridge_z baseline, the prompting strategies and the per-age-band method choice; the shuffled-history control for the agent; the agent and move analyses; the MCP server; data retrieval with checksums; the recommended forecast with its error range and the Accuracy page; offline tests; the raw-results release, the generated report numbers and the two-page project report (Nov 29-Dec) |
| All | Slides, rehearsals, reviewing each other's pull requests |

The same statement is in the two-page project report (`paper/project_report.pdf`).

## Use of AI tools

The course asks every team to disclose its use of AI tools. We used them heavily, and we treat their output as a
draft to be checked.

* **Writing code and documents.** Much of the code was written with AI coding assistants directed by team members.
  Commits authored `Claude` were made by Claude Code (Anthropic) in team members' sessions. JJ's commits were written
  with Claude Code and carry a `Co-Authored-By: Claude` line. The design documents in `docs/design/` were drafted
  with Claude and reviewed twice by OpenAI's GPT through the Codex CLI. The report draft (`paper/report.md`) was
  drafted with Claude Code.
* **How we checked it.** Every change runs the offline test suite. No number in the report is typed by hand:
  `evaluation/scripts/paper_results.py` and `evaluation/scripts/calc_report.py` generate all of them from the saved runs. Dev results were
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
