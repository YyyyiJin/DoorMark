# Raw results

Every forecast and answer the LLM gave in this project, as it was recorded, with the true value it was scored
against. The report's numbers come from these files: `scripts/paper_results.py` and `scripts/calc_report.py`
recompute them exactly (checked by `backend/tests/test_raw_results.py`). All runs used `qwen3:8b` (model ID
`500a1f067a9f`) through Ollama 0.40.19, thinking on, 16k context, one run per task (`rep` is always 0).

The measurements (`true`, Study B's `value`) are from the Berkeley Growth Study, distributed in the R package
`sitar` (Cole et al. 2010; Tuddenham & Snyder 1954). Cite both if you reuse them.

## What is here

| Folder | What | Split | Size |
|---|---|---|---|
| `qwen3-8b_final/` | **The test run behind the report**: tiers 0-3 and `pct_retry` (Study A), the controls, Study B | test, 102 children | 13 MB |
| `ollama_qwen3_pilot/` | Dev pilot: baselines and tiers 0-3; tier 2 was chosen here | dev, 10 children, 77 tasks | 1 MB |
| `qwen3-8b_dev/screen/` | Strategy screen, round 1: `recipe`, `anchor`, `pct_bounded` (8 tasks), `pct` (24 tasks) | dev | small |
| `qwen3-8b_dev/gate/` | `pct_retry`, `pct_neutral`, `pct_forced` and `triage` on the 24-task screen (`scripts/gate.py`) | dev | small |
| `qwen3-8b_dev/stage2/` | Second dev check (`scripts/dev_check.py`): `pct_retry` on all 264 dev tasks, `pct_neutral` on the 187 tasks of the 24 non-pilot children | dev | 1 MB |
| `qwen3-8b_dev/calc/` | Study B on 112 dev items, tiers 0-1 | dev | small |
| `gate/`, `*.json` at this level | Summaries computed from the files above (gate baselines, dev checks, the app's method choice) | – | small |
| `gemini_run1/` | Summary tables from an early Gemini run (Nov 11), before the Ollama setup; no raw rows | 10 children | small |

Files in `qwen3-8b_final/`:

| File | One row per | Rows | Methods |
|---|---|---|---|
| `main.jsonl` | method × task × target age × measure | 12,830 | `agent_tier0`-`agent_tier3`, `strat_pct_retry` (791 tasks each) |
| `main_agent_log.jsonl` | method × task | 3,955 | same |
| `crossing.jsonl` (+ `_agent_log`) | as `main` | 400 | tiers 0 and 2 on the 100 tasks that cross 24 months |
| `noise.jsonl` (+ `_agent_log`) | as `main` | 758 | tier 2, 30 children, history with noise added (SD 1 cm, 0.3 kg; seed 1) |
| `shuffled.jsonl` (+ `_agent_log`) | as `main` | 758 | tier 2, 30 children, another same-sex child's history (seed 2) |
| `calc.jsonl` (+ `_agent_log`) | method × item | 602 | `calc_tier0`, `calc_tier1` (301 items each) |
| `run_config.json` | – | – | model, versions, commit and timing of every part (method × shard) |
| `*_merge.json` | – | – | the merge's checks: every task answered exactly once |
| `provenance/` | – | – | the M1 Max's handoff notes and runner timings |

The baselines (`keep_z`, `keep_z_mean3`, `z_trend`, `ridge_z`) are not stored for the test run: they are
deterministic and `paper_results.py` recomputes them on the same tasks. The pilot file does contain its baselines.

## Load them

Plain JSON lines, so any tool reads them:

```python
import pandas as pd
main = pd.read_json("results/qwen3-8b_final/main.jsonl", lines=True)
log = pd.read_json("results/qwen3-8b_final/main_agent_log.jsonl", lines=True)
both = main.merge(log, on=["method", "rep", "task_id"], suffixes=("", "_log"))
```

With the repo's code (run from the repo root, after `cd backend && python data_prep.py`, which builds the data files):

```python
import sys; sys.path[:0] = ["backend", "scripts"]
from evaluation import metrics as M
df = M.load_predictions("results/qwen3-8b_final/main.jsonl")   # adds err, abs_err, abs_z_err and a target key
pt = M.per_target(df)                                           # valid values only, one row per method and target
pt[pt.horizon == 12].groupby(["method", "measure"]).abs_err.mean()

from pathlib import Path
import calc_report
calc = calc_report.load(Path("results/qwen3-8b_final/calc.jsonl"), "test")   # rescored; adds the two baselines
```

Reproduce every table and figure: `python scripts/paper_results.py --run qwen3-8b_final` and
`python scripts/calc_report.py --run qwen3-8b_final`.

## Forecast files (Study A): `main`, `crossing`, `noise`, `shuffled`, the pilot, the dev runs

A task is one child seen up to a cutoff age; the method forecasts height and weight at the real visits nearest to
cutoff + 6 and + 12 months (within ±1.2 months). Each row is one of those values.

| Field | Meaning |
|---|---|
| `method` | `agent_tier0`-`3` (tool tiers), `strat_<name>` (a prompting strategy on tier 2's tools), or a baseline |
| `rep` | run number; always 0 |
| `task_id` | `<child_id>@<cutoff>y`, e.g. `203@7y`. Cutoffs 0.75, 1.25, 4, 7, 10, 12, 14, 16 y; crossing tasks 1.5 and 1.75 y |
| `child_id`, `sex` | Berkeley child id (`male` / `female`) |
| `split` | `dev` or `test`, fixed by a hash of the child id |
| `cutoff_months` | age of the last visit the method saw |
| `horizon` | 6 or 12: the nominal months ahead |
| `target_age_months` | the actual age of the visit forecast |
| `measure` | `height` (cm) or `weight` (kg) |
| `true` | the measured value at that visit |
| `pred` | the forecast; null when the forecast was invalid |
| `true_z`, `pred_z` | the same values as z-scores: WHO 2006 under 24 months (length), CDC 2000 from 24 months (stature) |
| `valid` | false if the whole forecast was invalid, this value was missing, or it was off the growth reference |
| `error` | why it was invalid, `"<code>: <detail>"`, e.g. `invalid forecast: missing target age 180.0`; null when valid |
| `crosses_24m` | the task spans the WHO→CDC switch at 24 months |
| `true_height_category`, `true_bmi_category` | from the true values: height `short` (< 3rd centile) / `normal` / `tall` (> 97th); BMI `underweight` / `healthy` / `overweight` / `obese` (CDC, from 24 months; else `unknown`) |
| `pred_height_category`, `pred_bmi_category` | the categories the agent submitted (computed by code for `pct` strategies) |

In `noise` and `shuffled` only the history the agent saw was changed; `true` is still the child's own value, and
the `task_id` is the same as in `main`, so rows pair one to one.

## Agent logs: `*_agent_log.jsonl`

One row per forecast (or Study B answer). Join to the forecast rows on `method`, `rep`, `task_id` (`item_id` in
Study B).

| Field | Meaning |
|---|---|
| `valid`, `error` | as above, for the whole forecast |
| `explanation` | the agent's 2-4 sentences for a parent (Study A only) |
| `tool_calls` | every tool call in order: `{"name", "input", "error"}`; the tool's output is not stored, but every tool is deterministic and can be re-run from `input` (`backend/agents/tools.py`) |
| `turns` | model turns used (at most 12) |
| `nudged` | the model stopped without submitting and was reminded once |
| `served_model` | the model that answered |
| `input_tokens`, `output_tokens`, `seconds` | cost and wall time of the forecast; `workers` in the run records says how many ran side by side on one machine, which slows each |
| `infra_error` | always false here: server failures were retried, not scored |
| `extra` | strategy details: `pct` strategies record `z_changes` (the submitted z-score changes, per target age then height and weight) and `clipped`; `pct_retry` also `resubmits` and `resubmit_errors` |
| `z`, `percentile`, `reference`, `warning` | Study B only: the submitted answer |

The history the agent saw is not stored. Rebuild it with `evaluation.tasks.build_tasks()` (after
`cd backend && python data_prep.py`); `agents.agent.format_user_prompt()` turns a task into the exact prompt text.

## Study B: `calc.jsonl` and `qwen3-8b_dev/calc/`

One row per answer: given one measurement, the agent states the z-score, percentile and reference (or a warning).

| Field | Meaning |
|---|---|
| `item_id` | `<split>-<trap>-<n>`, e.g. `test-clean-000` |
| `trap` | `none` (200 clean items), `imperial` (value in inches or pounds), `boundary` (23.9 and 24.0 months, linked by `pair_id`), `out_of_range` (age past 240 months: the right answer is a warning), `extreme` (true z = ±3.5) |
| `age_months`, `measure`, `value`, `unit` | what the agent was given |
| `true_z`, `true_percentile`, `true_reference` | the exact answer from the LMS formula (`none` when no answer exists) |
| `must_flag` | only a warning is correct (out-of-range items) |
| `outcome` | `numeric`, `abstain` (a warning and no number) or `invalid` |
| `z`, `percentile`, `reference`, `warning` | the answer |
| `z_err`, `pct_err`, `exact` (z within 0.05), `close` (0.25), `pct_within_1`, `consistent` (percentile matches z), `band_miss` | scores |
| `flagged`, `wrong`, `silent_failure`, `correct`, `label` | outcome scores; `silent_failure` = wrong and no warning (H3) |
| `n_tool_calls` | tool calls used |

**The stored score columns are as scored at run time.** The scorer was fixed afterwards so that a warning reading
"null" counts as no warning (one `calc_tier1` answer); `calc_report.load()` rescores every row from the answer
fields, which is what the report uses (6 silent failures for `calc_tier1`, not the 5 stored). Rescore before
reusing the score columns.

## Before you reuse them

* **One run per task.** Confidence intervals in the report resample children, not model runs.
* **Invalid forecasts** have `valid` false and no `pred`; the report compares methods on values both answered and,
  as a check, fills failures with keep-percentile.
* **`strat_pct_retry` is exploratory**: it failed the second dev check, which ran after its test run had started.
* **Run records with 0 calls** in `run_config.json` are resumed invocations that found the work already done.
* **`pct_forced` and `triage`** ran on a Windows laptop (RTX 4060; Ollama 0.40.19 and 0.40.21, same model ID). The
  `commit` in their `_info.json` is the base commit: both ran from uncommitted changes, committed afterwards on
  `feat/forced-answer` and `feat/triage-strategy`. `triage` was stopped after 14 tasks (low memory) and resumed.
* **Not included:** the strategy screen's round 2 on the M1 Max (`sc3`, `qwen3:32b`), and partial shards replaced
  by full ones.
