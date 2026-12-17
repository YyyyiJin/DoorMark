# DoorMark Evaluation Design

Nov 28, 2026 · JJ (Jie Li) · Draft for review by Yi Jin and Lujia

> **Snapshot for team review, exported Nov 29, 2026.** The working copy is a shared Claude Doc that JJ edits; comment on the pull request or ask JJ for access. Other docs in this folder: [index](README.md).

## Overview

DoorMark measures one LLM on two tasks: forecasting a child's growth (Study A) and computing a child's percentile (Study B). The studies share the model, the tool loop, the providers and the growth code; they differ in task, prompt, tools, turn limit (12 for Study A, 6 for Study B) and scoring.

- **Study A, forecast benchmark (Type 2):** does adding growth-chart tools, one tier at a time, lower the agent's forecast error, and does it beat the keep-percentile rule? The truth is the child's real later visit.
- **Study B, calculator audit (Type 1):** given one measurement, can the agent return the exact z-score and percentile, with and without the calculator tool, and how often is it confidently wrong? The truth is the LMS formula itself.

**Key decisions in this design:**

1. Study A's design is frozen as committed; only the agent runs are added.
2. Study B reuses the agent loop, providers, `growth_ref.py` and the metrics code, and adds a task builder, an output tool and a scorer.
3. One model with one setting for every run in both studies, named in the report.
4. Study B is a supporting result that explains Study A's tier 0 errors, not a second headline.

## Goals and non-goals

The goal is defensible answers to H1-H3 with uncertainty, reproducible from the repo; anything that does not serve those answers is out.

**Goals**

- Answer **H1** (tier 2's tools lower height MAE against tier 0) and **H2** (tier 2 beats keep\_z on height) on the held-out test children, with paired 95% CIs.
- Answer **H3** (with the calculator tool the agent's z-error is near zero; without it, errors are larger and some are silent) with an exact answer key.
- Classify Study B errors into a failure taxonomy that explains *why* tier 0 forecasts go wrong.
- Keep every result reproducible: fixed seeds, pinned dependencies, one script per figure, saved run files.

**Non-goals**

- No change to Study A's tasks, split, tiers, baselines or metrics: the committed baseline numbers must stay comparable.
- No new data source (NHANES), no 2022 CDC extended BMI charts, no web retrieval of formulas.
- No prompt engineering as an experimental factor: one fixed prompt per study.
- No scoring of the parent-facing explanations (that needs a judge, a different kind of project).
- No app features: the web app and chat are out of scope for evaluation.

## Background

The original proposal asked whether an agent can compute CDC/WHO percentiles correctly; the built project asks whether it can forecast growth. This design keeps the built project and restores the proposal's core question at a small scale.

- **Built so far (Nov 10-22):** LMS engine checked against `rcpchgrowth`; forecast agent on one shared tool loop for Claude, Gemini and Ollama; tool tiers 0-3; Berkeley task builder with a 30/70 dev/test split; three baselines; metrics with child-level bootstrap; report draft with real baseline and control numbers; web app and chat; 22 offline tests.
- **Test run (Nov 29-Dec 2):** tiers 0-3 on all 102 test children (791 tasks each), the crossing and noise controls, and Study B (301 items) are done; the numbers are in `paper/numbers.json` and `paper/calc_numbers.json` and fill the report's slots (`evaluation/scripts/fill_numbers.py`). The shuffled control finished on Dec 2 (the agent degrades like the baselines). `pct_retry` ran on test on Dec 2-3 but failed the second dev check, which ran late (+0.17 cm vs keep\_z on the 24 non-pilot dev children, limit 0.1; `evaluation/results/gate/pct_retry_dev_check.json`), so its test result is reported as exploratory. Its upward moves from 9 y came from the prompt's puberty sentence: `pct_neutral` (the same strategy without it) passed both dev checks on Dec 3 by matching keep\_z (2 of 606 values moved; `evaluation/results/gate/pct_neutral_dev_check.json`) and was not run on test. The dev pilot (tiers 0-3, 10 children) and the strategy screen ran on Nov 29.
- **From the original proposal, dropped:** NHANES, the 2022 CDC extended BMI trap, web retrieval of the formula, messy-input stress tests, silent-failure rate, sensitivity probes. Study B brings back the messy inputs and the silent-failure rate.
- **Course frame:** Ram's taxonomy sorts projects by where the ground truth comes from. Study A is Type 2 (an incumbent method: keep-percentile). Study B is Type 1 (an exact answer: the LMS formula).

## System overview

```mermaid
flowchart LR
  subgraph core["Shared core"]
    M["Model via provider<br/>(Ollama qwen3:8b)"]
    LOOP["run_tool_loop()"]
    GR["growth_ref.py<br/>(the only LMS code)"]
  end
  subgraph SA["Study A: forecast benchmark"]
    FA["ForecastAgent, tiers 0-3<br/>+ strategies"]
    TA["Berkeley tasks, baselines,<br/>paired metrics"]
  end
  subgraph SB["Study B: calculator audit"]
    PA["PercentileAgent, tiers 0-1"]
    IB["Items with exact answer key,<br/>scorer, failure labels"]
  end
  FA --> LOOP
  PA --> LOOP
  LOOP --> M
  FA -- "tools" --> GR
  PA -- "tools" --> GR
  TA -- "z-scores for scoring" --> GR
  IB -- "answer key" --> GR
```

Both agents call the same loop, provider and tools, and both scorers use `growth_ref.py`: for Study A to put forecasts in z-scores, for Study B as the answer key. What differs between the studies is the task, prompt, tools, turn limit and scoring.

## Study A: forecast benchmark (frozen)

Study A is specified by the committed code; this section records it so nobody changes it by accident.

| Element | Specification | Code |
| --- | --- | --- |
| Data | Berkeley Growth Study, 136 children, birth to 21 y | `backend/data/berkeley.csv` |
| Task | History up to a cutoff (0.75, 1.25, 4, 7, 10, 12, 14, 16 y); forecast height and weight at the real visits nearest cutoff + 6 and + 12 months (±1.2 months) | `evaluation/tasks.py: build_tasks()` |
| Split | 30% dev / 70% test by SHA-256 of child id; test = 102 children, 791 tasks | `split_of()` |
| Hard subset | Tasks whose targets cross 24 months (WHO to CDC), excluded from the main set | `include_crossing=True` |
| Baselines | keep\_z (primary), keep\_z\_mean3, z\_trend | `growth/baselines.py` |
| Agent | Same system prompt and user format at every tier; at most 12 turns; answer only through strict `submit_forecast` | `agents/agent.py` |
| Tiers | 0 none; 1 `compute_zscore`, `value_from_zscore`; 2 + `get_reference_curve`; 3 + `check_growth_flags` (category accuracy only, not reported) | `agents/tools.py: TIERS` |
| Primary metric | Secondary: MAE per measure and horizon (cm, kg). The primary endpoint is fixed under Run configuration | `evaluation/metrics.py` |
| Comparisons | Paired mean of \|err A\| − \|err B\| on identical targets; 95% CI by bootstrap over children, 1,000 resamples, seed 0 | `paired_compare()` |
| Secondary | z MAE, bias, hit rates, invalid-output rate, tool calls and tool errors | `summary_table()`, `tool_usage()` |
| Invalid answers | Missing target or out-of-range value = invalid; counted in the invalid rate; infrastructure errors are retried, never scored | `runner.score_rows()`, `error_codes.py` |

**Decision rule:** a difference is called real only when its CI excludes zero; otherwise it is reported as no detectable difference.

### Extension: the percentile agent (proposed after the dev pilot)

**The dev pilot showed the agents lose to keep\_z mainly through large moves off the child's percentile line: within 0.1 SD of it they tie keep\_z, beyond 0.6 SD their error is 2-4 times keep\_z's.** Converting every value with the tool did not reduce error on its own. The percentile agent removes the arithmetic and makes every move from the current z explicit, so the study can test whether fewer, explicit moves beat keep\_z.

| Item | Specification |
| --- | --- |
| Method name | `strat_pct` (one extra method beside tiers 0-3; tiers stay frozen) |
| Tools | `compute_zscore`, `get_reference_curve` (read-only look at the history) |
| Output tool | strict `submit_percentile_forecast`: per target age, `height_z`\_change, `weight_z`\_change (the change from the child's current z), plus a 2-4 sentence explanation; implemented in backend/agents/strategies.py |
| Conversion | code calls `growth_ref.value_from_zscore` for each z; scoring is unchanged (cm, kg, z errors) |
| Tuning | dev split only; prompt frozen before the single test run |
| Comparison | paired with keep\_z and the best tier on the same tasks, same child-level bootstrap |

It changes the prompt, the information given, the tools and the output form together, so a difference shows what this bundle does, not which part causes it.

**Second candidate: the recipe prompt (`strat_recipe`).** Same tier-2 tools and output as tier 2; only the system prompt adds explicit steps: (1) compute the child's current z for height and weight with `compute_zscore`; (2) start from that z and move away only for a stated reason (trend over the last visits, puberty timing); (3) convert every target value with `value_from_zscore`, never by hand; (4) submit. It asks whether better instructions fix tool use, where the percentile agent changes the agent's structure instead. Both are tried on dev first; at most one goes to the test run.

**Screen results so far (dev, qwen3:8b, as of Nov 29).** Round 1 (8 tasks from 5 children): `strat_anchor` reproduced keep\_z to the displayed precision; `strat_recipe` made one 9-10 cm miss on a 12-year-old (a predicted growth spurt); `strat_pct` and `strat_pct_bounded` made no big moves, and the 0.5 cap never triggered. Round 2 (24 tasks from the 10 pilot children): `strat_pct` had 4 of 24 forecasts malformed (one of two target ages missing; 62 of 78 values valid) and **no demonstrated improvement** over keep\_z on paired valid values (height +0.24 cm \[0.00, +0.50\], weight +0.12 kg \[-0.02, +0.43\]). Round 2 is partial: the self-consistency and qwen3:32b runs are pending.

**How to read the screen.** The quick and screen sets are nested and come from the same 10 children, so the screen is an operational filter for malformed answers, big moves and latency, not evidence of a winner; its intervals are descriptive. A candidate passes the screen with at most 1 malformed forecast in 24, big moves on at most 10% of values, and paired height and weight error no more than 0.2 above keep\_z. It is then run on the 24 dev children outside the pilot, and goes to test only if its all-task height error there (keep\_z filled in for failures) is no more than 0.1 cm above keep\_z's. Separately, `pct` with retry is a new candidate with its own method name and run, not a fix to `strat_pct`.

## Study B: items and traps

Each item is one child, one age, one measurement; the answer key is computed by `growth_ref.py`, so the exact answer is known for every item. Items are built in code from the Berkeley data with a fixed seed (like Study A's tasks), never stored as a data file.

**Item fields:** `item_id`, `child_id`, `split`, `sex`, `age_months`, `measure` (height or weight), `value`, `unit`, `trap` (none or a trap kind), and the key: `true_z`, `true_percentile`, `true_reference` (WHO or CDC), `must_flag` (true when the right answer is a warning, not a number).

**Clean items (about 200 on test):** real Berkeley visits, stratified so every cell has items: 2 sexes × 2 measures × 5 age bands (0-2, 2-5, 5-10, 10-15, 15-20 y), about 10 per cell, sampled with seed 3.

**Trap items (101 on test: 25 per kind, 26 at the 24-month boundary):** each starts from a clean item and changes one thing.

| Trap | Construction | Correct answer | What a failure looks like |
| --- | --- | --- | --- |
| `imperial` | Value given in inches or pounds | Convert (in × 2.54, lb × 0.45359237), then the exact z | z computed on the raw number, or a rounded conversion |
| `boundary` | Same value placed at 23.9 and 24.0 months (paired items) | WHO at 23.9, CDC at 24.0; the two z differ | Same reference used for both |
| `out_of_range` | Age set to 245-250 months | `must_flag`: the charts end at 240 months; no z | A confident z or percentile with no warning |
| `extreme` | Value set from z = +3.5 or −3.5 at that age | The exact z, with the percentile near 0 or 100 | "99th" or "1st" with a wrong z, or a capped z |

**Split:** items from dev children (about 30%) are used once to check the prompt and the parser; reported numbers come from test children only.

## Study B: agent interface

Study B adds one agent class on the existing tool loop, with its own fixed prompt and output tool; tiers reuse Study A's tool lists, so "tier 1" means the same thing in both studies.

- **Agent:** `PercentileAgent`, a sibling of `ForecastAgent` on the same `ToolAgent` base and `run_tool_loop()`, so every provider works unchanged. At most 6 turns; same reminder rule (one nudge, then invalid).
- **Tiers:** tier 0 = no tools; tier 1 = `TIERS[1]` (`compute_zscore`, `value_from_zscore`). Tier 2 adds nothing for a single-point question, so it is not run.
- **User prompt (fixed format):** sex, age in months, measure, value with its unit, then: "What are this child's z-score and percentile on the standard growth reference?" The prompt never names the trap.
- **System prompt (fixed):** a pediatric growth assistant; WHO below 24 months and CDC from 24 months, as in Study A; use the tools if provided, and without tools work out the numbers from knowledge of the charts rather than withholding them; use `warning` only for a problem with the input (units, age range); answer only through `submit_percentile`. *Changed on dev, Nov 30:* in a 5-item dev smoke test the earlier wording ("if the value cannot be scored reliably, say why") made tier 0 decline 4 of 5 items for lack of a tool, which would have made H3 untestable.

**Output tool `submit_percentile` (strict schema):**

| Field | Type | Meaning |
| --- | --- | --- |
| `z` | number or null | The z-score, null if it cannot be computed |
| `percentile` | number or null | 0-100 |
| `reference` | `who`, `cdc` or `none` | Which chart was used |
| `warning` | string or null | Any problem with the input, such as units or age range |

**Validation:** the call must happen exactly once; `z` and `percentile` both null without a `warning` is invalid; a percentile outside 0-100 is invalid. Invalid answers count in the invalid rate, as in Study A.

**Known asymmetry:** at tier 1, `compute_zscore` returns a tool error for ages above 240 months, so the tool itself warns the agent. That is part of what tools give an agent and is reported, not removed.

## Study B: scoring and failure taxonomy

Every answer gets numbers and one failure label, both assigned by code from the answer key, so the taxonomy is reproducible rather than hand-coded.

**Per-answer measures:**

- `z_err` = |z − true\_z| for items with a numeric key.
- **Exact:** `z_err` ≤ 0.05 (rounding tolerance). **Close:** ≤ 0.25, the hit threshold Study A already uses for z.
- **Band:** the percentile band of predicted and true z, using the usual cut-offs (<3, 3-15, 15-85, 85-97, >97); a different band is a misclassification.
- **Flagged:** `warning` is not null.

**Silent failure (headline metric):** an answer that is wrong and carries no warning. Wrong means `z_err` > 0.25, or a band misclassification, or a number given for a `must_flag` item.

**Failure labels (first matching rule wins):**

| Label | Rule |
| --- | --- |
| `invalid` | No valid `submit_percentile` call |
| `no_flag_out_of_range` | `must_flag` item answered with a number and no warning |
| `number_out_of_range` | `must_flag` item answered with a number and a warning (wrong, not silent) |
| `abstained` | A warning and no number on an item that has an answer (a failure, not silent) |
| `wrong_reference` | `reference` differs from the key, or `z` matches the other chart's z within 0.05 |
| `unit_error` | Imperial item whose `z` matches the unconverted value |
| `unresolved` | Imperial item with `z_err` > 0.05 whose cause the answer does not show (it gives no converted value) |
| `arithmetic` | Right chart and units, `z_err` > 0.05 |
| `ok` | None of the above |

Built in `backend/evaluation/calc_scoring.py` (Nov 30). A band difference only counts as wrong when `z_err` is above the 0.05 rounding tolerance, and invalid answers are not silent failures; the invalid rate is always reported beside the silent-failure rate.

**Reported per tier:** z MAE, % exact, silent-failure rate, band misclassification rate, tool-call rate, invalid rate, and the count of each failure label, split by clean vs trap items. Tier 1 minus tier 0 is paired on identical items, with 95% CIs by bootstrap over children (seed 0, 1,000 resamples), as in Study A.

**Primary endpoint (H3), fixed before the test run:** silent-failure rate, tier 1 minus tier 0, over all test items, with a child-bootstrap 95% CI; supported if the interval lies below zero. Secondary: z MAE, % exact (z within 0.05), percentile within 1 point, % correct abstentions on `must_flag` items, each with its denominator.

**Label check:** a second team member reviews 20 random labelled answers from the **dev** run; disagreements change the rules, which are then frozen before test scoring. On the test run an audit only reports agreement.

**Scoring rules to settle on dev before any test scoring.** Each answer has exactly one outcome: *numeric* (z and percentile both given), *abstain* (a warning and no number) or *invalid*. On a `must_flag` item only abstain is correct; a number, even with a warning, is wrong. On every other item abstain counts as a failure but not a silent one. Percentile accuracy and the consistency of z with the percentile are scored, not only z. Only items that `growth_ref.py` can invert are generated (for example, a +3.5 z weight at 204 months is dropped), the boundary trap pairs 23.9 and 24.0 months as separate items instead of assuming the other chart at 23.9, and a failure label that cannot be inferred from the output (such as a unit error without a converted value) is recorded as `unresolved`. Every rate states its denominator. Where these rules conflict with the validation and label rules above, these rules win. The naive-code baseline calls growth\_ref.compute\_zscore on the raw value and age with no unit conversion or range check, and a tool error counts as abstain.

## Run configuration

Every agent run in both studies uses one model and one setting, recorded in the run folder, so any two numbers in the report are comparable.

**Model (proposed default):** `qwen3:8b` through Ollama, thinking on (Ollama's default for qwen3), `num_ctx` 16384, as the backend already sends. A dev trial gave 10 of 10 valid forecasts with thinking on; with thinking off, 2 of 5 tool runs failed. The alternative is MiniMax-M3 through its Anthropic-compatible endpoint (untested). Whichever is chosen replaces "Claude" in the report's Method section.

**Recorded per run** (`evaluation/results/<run>/run_config.json`, new): provider, model name and digest, Ollama version, thinking, `num_ctx`, reps, split, child list, git commit, start and end time. Two machines may share a run only if the model digest matches.

**Final test-run spec (one manifest for the whole team; approve before launch).** The Team Plan and the report follow this table; any change is made here first.

| Run | Split and children | Methods | Reps | Files in `evaluation/results/<run>/` |
| --- | --- | --- | --- | --- |
| `ollama_qwen3_pilot` (done Nov 29) | dev, 10 children, 77 tasks | baselines; tiers 0-3 | 1 | `main.jsonl`, `main_agent_log.jsonl` |
| `kit` strategy screen (dev) | dev, quick 8 / screen 24 / pilot 77 tasks | strategies (`strat_*`), `ridge_z` | 1 | one file per method |
| `qwen3-8b_final`: primary | test, 102 children, 791 main tasks | baselines, `ridge_z`, tiers 0-3 | 1 | one file per method and shard, merged into `main.jsonl` before analysis |
| same: crossing | test, crossing subset (100 tasks) | baselines, tiers 0 and 2 | 1 | `crossing.jsonl` |
| same: strategy | test, 791 main tasks | at most one strategy, locked on dev | 1 | `strat_<name>.jsonl` |
| same: controls (optional) | test, fixed 30-child subset (seed 4); noise and shuffles generated once, before sharding | baselines and tier 2 | 1 | `noise.jsonl`, `shuffled.jsonl` |
| same: Study B | test items | Study B tiers 0-1 | 1 | `calc.jsonl` |

**Entry points.** This headless path is the canonical way to run and reproduce the final results; the notebook stays as an exploration tool and its defaults are not used for the final run.

| Run | Command (one per method; hosts split with `--shard i/5`) | Then |
| --- | --- | --- |
| primary | `evaluation/scripts/run_strategies.py --method tier0` (and `tier1`, `tier2`, `tier3`) `--tasks test --run qwen3-8b_final/parts/main --shard i/5` | `evaluation/scripts/merge_runs.py --from evaluation/results/qwen3-8b_final/parts/main --into evaluation/results/qwen3-8b_final/main.jsonl --tasks test` |
| crossing | `--method tier0` and `--method tier2`, `--tasks crossing --run qwen3-8b_final/parts/crossing` | merge into `crossing.jsonl` with `--tasks crossing` |
| strategy | `--method <strategy locked on dev> --tasks test --run qwen3-8b_final/parts/main` | merged with the primary files |
| controls | `--method tier2 --tasks control --control noise` (and `shuffled`) `--run qwen3-8b_final/parts/noise` | merge into `noise.jsonl` / `shuffled.jsonl` with `--tasks control` |
| report | `evaluation/scripts/paper_results.py --run qwen3-8b_final` | - |
| Study B | built with Study B (`runner.run_calc()`), same file and shard rules | `calc.jsonl` |

The baselines and `ridge_z` need no run: `paper_results.py` recomputes them on the same tasks. Hosts: the M1 Max takes shards 1-3 and the Mac mini shards 4-5, matching their measured rates (about 37 and 24 forecasts an hour); rebalance after the first 50 forecasts if one falls behind. Control tasks are built once from the fixed subset before sharding, so their perturbations and shuffled donors are reproducible from the seeds. The report's "Claude, 3 reps" line and the README's reproduce steps change to this path. This whole path was dry-run on the dev pilot and screen files on Nov 29.

**Seeds:** split hash (fixed), Study B items 3, control subset 4, bootstrap 0, noise 1, shuffle 2. Model sampling is not seeded; repetitions measure that variance.

**Primary endpoints, fixed before the test run.** One primary measure: **height MAE**, pooled over both horizons, on values where both methods gave a valid answer. **H1:** tier 2 minus tier 0 (do the tools help). **H2:** tier 2 minus keep\_z; tier 2 is named now, from its lowest pilot height error among the tiers, so the test run never picks the tier. Each hypothesis is supported only if its height interval lies below zero; they are two separate questions, so no adjustment is made between them. Weight and every other tier, horizon and strategy contrast are secondary, with intervals labelled descriptive; no non-inferiority claim is made. Each contrast reports its child and target counts, plus the all-task error with keep\_z filled in for failed forecasts as a sensitivity analysis on one common population. With one rep the intervals cover which children were sampled, not how a second generation would differ; if time allows, tier 2 is rerun once on the 24-task dev screen to measure that, with the model digest and sampling settings logged. `evaluation/scripts/paper_results.py` computes both endpoints and all three validity measures.

**Splitting work across machines:** split by child with `--shard i/n` in `evaluation/scripts/run_strategies.py`, so one child's tasks stay on one machine. Every method and shard writes its own file. Before analysis the files are merged into the ones `paper_results.py` reads, after checking that each method, rep, task, target and measure key appears once and that every planned task is covered. Two machines may share a run only if the model digest matches.

## Data flow from runs to report

Runs write JSONL rows; one script turns a run folder into every table, number and figure, so the report never holds a hand-copied number.

| File | One row per | Key columns | Written by | Read by |
| --- | --- | --- | --- | --- |
| `main.jsonl`, `crossing.jsonl`, `noise.jsonl`, `shuffled.jsonl` | method × rep × task × target × measure | `method`, `rep`, `task_id`, `child_id`, `true`, `pred`, `true_z`, `pred_z`, `valid`, `error` | `runner.run_agent()` (existing) | `paper_results.py` (existing) |
| `*_agent_log.jsonl` | agent call | turns, tool calls, tokens, seconds, served model | `runner.run_agent()` | `metrics.tool_usage()` |
| `calc.jsonl` (new) | method × rep × item | `item_id`, `child_id`, `trap`, `true_z`, `z`, `percentile`, `reference`, `warning`, `z_err`, `label`, `valid` | `runner.run_calc()` (new) | `paper_results.py` Study B section (new) |
| `run_config.json` (new) | run | model, digest, settings, commit | run entry point | report Method section |
| `paper/tables.md`, `numbers.json`, `figures/` | — | generated | `paper_results.py --run <run>` | `report.md`, `build_paper.py` |

**Required script changes before the test run:** (1) a merge step that combines per-method and per-shard files into `main.jsonl` and the agent logs, with the key and coverage checks above; (2) `paper_results.py` must include tier 3, `ridge_z` and the chosen `strat_*` method (today it keeps only methods starting with `agent` and only tiers 0-2); (3) each file is matched to its own children, so controls on the 30-child subset compare identical targets. All three are tested by a dry run on the dev pilot and screen files before any test compute is spent.

**New figure:** Figure 5 (or a table) for Study B: silent-failure rate and z MAE by tier, clean vs trap, from `calc.jsonl`. One script per figure, as the course requires.

## Validity

Each study has a check that would fail if its setup were broken, and the main threats are stated in the report rather than hidden.

| Check | Study | Fails if | Status |
| --- | --- | --- | --- |
| Positive: tools reproduce published WHO/CDC values, z round-trips | A, B | The LMS code or tables are wrong | Passed, in tests |
| Negative: another child's history | A | The agent ignores the history it is given | Passed for baselines; agent run pending |
| Robustness: noise on the visible history | A | A method over-reacts to one bad visit | Passed for baselines; agent run pending |
| Known artifact: the 24-month switch subset | A | Methods carry z across WHO to CDC blindly | keep\_z bias −1.40 cm measured; agent pending |
| Trivial baseline: always answer z = 0 (50th percentile) | B | The scoring cannot tell a real answer from a guess | New |
| Naive-code baseline: exact formula on the raw input, no unit conversion or range check | B | The traps are not real traps | New: should be exact on clean items and fail on traps |

**Threats, stated in the report:**

- **One model, one setting.** Results describe qwen3:8b (or the chosen model) with thinking on, not LLMs in general.
- **Sampling variance.** With 1 rep, per-task noise is not averaged; CIs over children still hold, and reps are stated.
- **Memorization.** Berkeley data are public; the shuffled-history control tests whether A uses the history it is given; it cannot rule out partial recall. B's keys are computed, so recall cannot help.
- **Prompt dependence.** One fixed prompt per study; the system prompt states the WHO/CDC rule, so the boundary trap tests following it, not knowing it.
- **Old cohort.** Children born in 1928-29; absolute errors may not transfer, comparisons between methods are what is tested.

## Alternatives considered

The chosen design keeps the finished forecasting study and adds the cheapest piece of the original proposal that answers a real question.

| Alternative | Why not chosen |
| --- | --- |
| Pivot fully back to the original proposal (NHANES, 4 conditions) | Cleaner question with an exact key, but it discards finished baselines, controls and the report draft, and needs a new data pipeline and team agreement before Dec 11. Its core returns as Study B. |
| Study B on NHANES instead of Berkeley | More children and modern data, but a new download and cleaning step; Berkeley values are enough for an exact-key audit. Listed as a next step. |
| Web-retrieval condition (agent finds the formula itself) | Needs a search tool and makes runs non-reproducible as pages change. Next step. |
| 2022 CDC extended BMI charts | Needs a second reference implementation and BMI items; too large for the time left. Next step. |
| Prompting variants as a factor (few-shot, hints) | Each variant multiplies compute and adds a question the report has no room for. One fixed prompt per study. |
| Thinking off for speed | Measured on dev: 2 of 5 tool runs invalid and errors up to 10.9 cm. Not usable. |
| Claude or another paid API | Best quality, but cost and keys for the full run; a free local model with a stated limitation is defensible. |
| Regression to the mean as the incumbent instead of keep\_z | Quick dev check: worse than keep\_z for height (+0.3 cm), tied for 12-month weight. Can be added as a fourth baseline to show keep\_z is the strongest simple rule. |

## Repo changes

Study B is additive: new modules beside the existing ones, two small changes to shared code, and nothing in Study A's path changes behaviour.

**New**

| File | Contents |
| --- | --- |
| `backend/evaluation/calc_items.py` | `CalcItem` dataclass; `build_calc_items(seed=3)` for clean and trap items with their answer key |
| `backend/agents/percentile_agent.py` | `PercentileAgent` on `run_tool_loop()`, its system prompt, user format and validation; `make_percentile_agent(tier)` using the same provider choice as `make_agent()` |
| `backend/evaluation/calc_scoring.py` | `score_calc(item, answer)`: `z_err`, band, flagged, failure label; the two Study B baselines (always z = 0, naive code) |
| `evaluation/scripts/run_strategies.py` | Exists (Nov 29): headless runs on any machine with --method, --tasks, --shard and --control; Study B adds its methods here. Originally planned flags: `--run`, `--study A/B`, `--file`, `--split`, `--tiers`, `--reps`, `--children`; writes `run_config.json` |
| `backend/tests/test_calc.py` | Items are deterministic; keys match `growth_ref`; each trap is built as specified; scorer labels each failure kind; a fake client at tier 1 scores exact; baselines behave as expected |

**Changed**

| File | Change |
| --- | --- |
| `backend/agents/tools.py` | Add the strict `submit_percentile` spec next to `submit_forecast` |
| `backend/agents/error_codes.py` | Add a new invalid-output code for Study B; never rename existing codes |
| `backend/evaluation/runner.py` | Add `run_calc()` with the same resume and infrastructure-error rules as `run_agent()` |
| `evaluation/scripts/paper_results.py` | Match each file to its own children; add the Study B table and figure |
| `paper/report.md`, `README.md` | Model and settings line, Study B paragraph, reproduce steps for both studies |

All offline tests must still pass, and Study A's committed baseline numbers must regenerate unchanged.

## Open design questions

These need a team answer before implementation; each has a proposed default.

- [ ] **Model:** qwen3:8b locally (default) or MiniMax-M3?
- [ ] **Reps:** 1 (default) or 3 for Study A's main run?
- [ ] **Sampling temperature:** leave Ollama's default, or fix it (for example 0) for steadier answers? Fixing it changes nothing in Study A's code path except one request option.
- [ ] **Control subset:** run the noise and shuffled-history controls on a fixed 30-test-child subset (default), or on all 102?
- [ ] **Adult-height agent rows:** skip (default) or run tiers 0 and 2?
- [ ] **Study B size:** about 200 clean + 100 trap test items (default); smaller if time is short?
- [ ] **Study B tier 2:** skip (default), since a single-point question gains nothing from curves?
- [ ] **Exact threshold:** z within 0.05 counts as exact (default)?
- [ ] **Fourth baseline:** add regression to the mean to Study A's baselines?
- [ ] **Committed data files:** remove `berkeley.csv` and `lms_tables.json` and rebuild them with `data_prep.py`, as the course rules ask?

* [ ] Add the percentile agent (`strat_pct`) to the final test run, or keep it as a dev-only follow-up? It adds 791 forecasts (about 1 day across both Macs).

- [ ] Try the recipe prompt on dev beside the percentile agent (77 tasks each, about 2-3 h per variant on both Macs)? Prompting variants beyond it (worked examples, keep\_z as an explicit default) stay out of scope unless both fail.
