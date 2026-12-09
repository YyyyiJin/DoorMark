---
title: "tinyTrend: do growth-chart tools make an LLM agent a better child growth forecaster?"
subtitle: "CSYE 7380 Generative AI, Fall 2026 · Final project report · github.com/YyyyiJin/tinytrend"
---

<!-- The two-page report the course rubric asks for (Title, Team members, Contributions, Problem, Accomplishments,
Significance, Next steps). Numbers are slots filled from the result files by scripts/build_project_report.py.
The full method, tables and figures are in report.md / report.pdf. -->

## Team members

Yi Jin · Jie Li · Lujia Yang

## Contributions

- **Yi Jin, Study A analysis and the story:** built the first version of the app (accounts, WHO/CDC charts, forecast
  cards, chat assistant), the evaluation notebook, the baselines and controls, the developer guide, and the first
  report draft with its figure script; made the chat and forecasts faster, with visible progress. In December: the
  subgroup analysis by age and percentile swing (H4), the app rule that serves only validated forecast methods (with
  z-trend for volatile teenagers), the Accuracy page's error state, chatbot testing and tuning (a faster Gemini chat
  that stays within its answer boundaries and no longer invents forecast ranges), the final slide deck and the report review.
- **Lujia Yang, product and engineering:** built the shared tool-use loop that every model provider and both studies
  run on, the error conventions and the module structure (growth, agents, web), removed the retrieval experiment, and
  made the code run on Windows. In December: the `pct_forced` strategy and its dev check, the single place that builds
  the app's recommended forecast, the chat assistant's forecast explanations, reassurance for parents, intent routing
  and server-side memory, and chat reliability (no reply hangs, saves through the chat checked in code, Gemini falls
  back to other models with a clear error). Reviewed and merged pull requests.
- **Jie Li, strategies, Study B and compute:** wrote the design documents that fixed the hypotheses before the test
  run, built the task sets, sharding and merge step, and ran every agent run on two Macs (dev pilot, strategy screen,
  test run). Built Study B (the calculator audit) and turned its traps into app guardrails; added the `ridge_z`
  baseline, the prompting strategies and the per-age-band method choice, the shuffled-history control, the agent and
  move analyses, the MCP server, the checksummed data retrieval, the recommended forecast with a measured error range
  and the Accuracy page, offline tests, the raw-results release, the report numbers generated from it, this two-page
  report and the warm-style slides.
- **All:** slide content and rehearsals, and reviewing each other's pull requests.

## Problem

Parents already ask chatbots "how tall will my child be next year?". An LLM is good at reading a messy measurement
history and talking to a worried parent, but bad at exact arithmetic: turning a measurement into a percentile needs
the WHO/CDC LMS formula and published tables. The obvious fix is to give the model tools. We asked: **when an LLM agent
gets growth-chart calculation tools step by step, does its error in forecasting a child's height and weight 6 and 12
months ahead fall, and does it beat the simple rule "stay on the same percentile" (keep-percentile)?** A second study
asks whether a calculator tool stops the agent from being confidently wrong on single percentile questions with a
catch: inches or pounds, an age past 20 years, the WHO→CDC switch at 24 months, very small or large children.

## Accomplishments

**A working app.** tinyTrend is an installable web app (FastAPI, SQLite, Chart.js) where parents track several
children on WHO/CDC growth charts. Each child gets a 6- and 12-month forecast with a "likely" range taken from the
method's measured test errors. A chat assistant (Claude, Gemini, or a free local model through Ollama) saves
measurements typed in plain language ("Leo was 140 cm and 38 kg today") and explains the forecast; its forecast tool
returns the same numbers as the card. The growth tools are also served over MCP, so any agent client can use them.

**A pre-registered evaluation.** On the Berkeley Growth Study (136 children measured from birth to 21 years) we hid
each child's future after a cutoff age and asked for forecasts at the real follow-up visits: 791 tasks and 2,566
height and weight targets from 102 held-out test children; the other 30 % of children were used for all development.
The agent (`qwen3:8b`, run locally) worked in four tiers that differ only in their tool list: no tools, z-score
conversion, plus reference curves, plus growth flags. No tool returns a forecast, so the agent's judgment is what is
measured. Hypotheses and the decision rule (a claim holds only if its 95 % child-bootstrap CI lies below zero) were
fixed before the test run; the positive control (tools reproduce the published tables) and the negative control
(another child's history) both passed.

| 12-month height MAE (cm), 102 test children | keep-percentile | ridge on z | z-trend | LLM tier 0 (no tools) | tier 1 | tier 2 | tier 3 |
|---|---|---|---|---|---|---|---|
| | **{{mae:keep_z:height:12}}** | {{mae:ridge_z:height:12}} | {{mae:z_trend:height:12}} | {{mae:agent_tier0:height:12}} | {{mae:agent_tier1:height:12}} | {{mae:agent_tier2:height:12}} | {{mae:agent_tier3:height:12}} |

- **H1 not supported:** tools made the agent less accurate. Tier 2 minus tier 0, height pooled over both horizons:
  {{primary:H1:height:d}} cm [{{primary:H1:height:lo}}, {{primary:H1:height:hi}}].
- **H2 not supported:** tier 2 minus keep-percentile: {{primary:H2:height:d}} cm [{{primary:H2:height:lo}},
  {{primary:H2:height:hi}}]. At 12 months every AI tier is 1.7–1.9 times as far off as keep-percentile. The agent loses by moving
  children off their percentile line: 16 % of tier 2's height forecasts move more than 0.6 SD and carry 64 % of its
  extra error.
- **H3 supported:** on 301 items, the calculator cut silent percentile errors (wrong, with no warning) from
  {{calc:calc_tier0:silent_failure}} % to {{calc:calc_tier1:silent_failure}} % ({{h3:d}} points [{{h3:lo}}, {{h3:hi}}]).
- No subgroup favours the agent (0 of 26, exploratory), and the best prompting strategy (exploratory: the agent outputs
  only a z-score change and code converts it) still trails keep-percentile by {{pair:strat_pct_retry:keep_z:height:12:d}} cm
  at 12 months.

**The finding, applied.** The app forecasts with code: keep-percentile under 9 years and ridge from 9 years (each band's
method chosen on dev; serving separate bands was decided after the test results), and z-trend for teenagers whose percentile moved 10+ points in a year (post hoc). The LLM explains.

**Reproducible.** Fixed seeds, pinned dependencies, data fetched and checksummed by a script, every raw model output
committed, every number in our reports taken from those files, and 239 offline tests. Full method, tables and
figures: `paper/report.pdf`.

## Significance

- **A rigorous negative result.** Agent demos often assume that tools make a model better. Here correct, tested tools
  fixed the arithmetic (H3) but not the judgment (H1, H2): a small LLM with tools still forecast worse than a one-line
  rule. A strong simple baseline and controls that could fail are what made this visible.
- **A design rule for health apps:** let code calculate and forecast, let the LLM explain. A confidently wrong
  percentile can cause needless worry or hide a real concern; our app shows a forecast whose error was measured.
- **A reusable method.** The tool-tier ablation (same model, prompts and tasks; only the tool list changes) isolates
  what tools add, and the calculator audit's trap items turned directly into input checks in the app.

## Next steps

- Frontier models and repeated runs: we ran one local 8B model once per task.
- A modern, more diverse cohort: the Berkeley children were born in 1928–29 in one city.
- Tools for growth velocity and puberty timing, where every method errs most.
- Evaluate the explanations with parents and clinicians, and check that the "likely" range is calibrated.
- Clinical review before any real use. Forecasts are for a course project and are not medical advice.

<p class="small">Data: Berkeley Growth Study from the R package sitar (Cole et al. 2010; Tuddenham & Snyder 1954); WHO
2006 and CDC 2000 LMS tables as distributed in rcpchgrowth. Use of AI tools is disclosed in the README.</p>
