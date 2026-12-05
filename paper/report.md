---
title: "Do Growth-Chart Tools Make an LLM Agent a Better Pediatric Growth Forecaster?"
subtitle: "tinyTrend · CSYE 7380 Generative AI · Final Project Report"
author: "Team Wonder Trio: Lujia Yang, Jie Li, Yi Jin"
date: "December 2026"
---


## 1. Question

**Research question.** *When an LLM agent forecasting a child's height and weight 6 and 12 months ahead is given WHO/CDC growth-chart calculation tools step by step, does its mean absolute error fall, and does it fall below the error of the "stay on the same percentile" rule?*

Pediatricians judge growth on WHO (0–2 y) and CDC (2–20 y) charts, and parents increasingly ask chatbots how tall a child will be next year. An LLM reads a measurement history fluently, but converting centimetres to z-scores and back is exact arithmetic on published LMS tables, which LLMs approximate. Our proposal asked whether calculation tools (MCP-style tool schemas) fix this. We fixed two claims before the test run, both on height MAE pooled over the two horizons: **H1** the agent with z-score and reference-curve tools (tier 2) is more accurate than the same agent with no tools (tier 0), and **H2** tier 2 is more accurate than the keep-percentile baseline. Tier 2 was named in advance from the dev pilot, so the test set never picks the tier. Either claim can fail, and the clinical literature suggests H2 is hard: keep-percentile is a strong rule for healthy children. A smaller second study (Study B) asks the narrower question behind the proposal: given one measurement, does the agent compute the percentile exactly, and how often is it wrong without warning? An exploratory third question asks how accuracy differs across groups of children (**H4**).

## 2. Method

**Data.** Berkeley Growth Study (`sitar::berkeley`): 136 children from birth to 21 y, height and weight at every visit (quarterly to 2 y, yearly 2–8 y, half-yearly after); WHO 2006 and CDC 2000 LMS tables from `rcpchgrowth`.

**Task.** For a child and a cutoff age (0.75, 1.25, 4, 7, 10, 12, 14, 16 y) the method sees every visit up to the cutoff and forecasts height and weight at the real visits nearest to cutoff + 6 and + 12 months (±1.2 months). Children are split 30 % dev / 70 % test by a hash of their id; everything was developed on dev. The **test split has 102 children, 791 tasks and 2,566 height or weight targets**. Tasks crossing 24 months (WHO length to CDC stature) are a separate subset (100 tasks).

**Methods compared.** All methods produce a number in cm or kg for every target.

* *Baselines*: **keep-percentile** (`keep_z`, primary: carry the last z-score to the target age); **mean-of-3 z**; **z-trend** (the z slope of the last three visits, damped by half).
* *Statistical baseline* (no LLM): **ridge on z** (`ridge_z`): a ridge regression (λ = 1) predicting the change in z from the last visit's recent z drift, z slope, horizon, age and a puberty-window flag, fitted on the dev children only. It answers whether the agent beats a few lines of statistics, not just a rule.
* *Agent* (`qwen3:8b` through Ollama, model ID `500a1f067a9f`, thinking on, 16k context, free and local; one shared tool-use loop, at most 12 turns). **Tier 0**: no tools. **Tier 1**: `compute_zscore`, `value_from_zscore`. **Tier 2**: tier 1 + `get_reference_curve` (centile curves over an age range). **Tier 3**: tier 2 + `check_growth_flags`, reported as a secondary result.

**Held constant across tiers:** model, settings, prompts, tasks and the strict `submit_forecast` output tool (a missing target or implausible value is invalid). **Manipulated:** only the tool list. No tool returns a forecast, so an agent that mimicked keep-percentile would tie the baseline, not beat it.

**Metrics and uncertainty.** Mean absolute error (MAE); also bias, hit rates, invalid-output rate and tool calls. Methods are compared *paired*, on the identical targets, as the mean of |error A| − |error B|. All 95 % confidence intervals come from a bootstrap that resamples children (1,000 resamples, seed 0), because the targets of one child are correlated. H1 and H2 are each supported only if the height interval lies below 0; they are separate questions, so no adjustment is made between them, and weight, other tiers and horizons are secondary. Each agent task is run once; failed forecasts are excluded from the paired comparison and, as a sensitivity check, replaced by keep-percentile. The test run was split by child across two Macs with the same model ID and merged with checks that every task was answered exactly once.

**Strategies (secondary).** After the dev pilot, prompting strategies were screened on dev tasks only: a step-by-step recipe, the keep-percentile forecast shown as an anchor, and `pct`, where the agent answers with a *change* in z-score and code converts it to cm and kg. At most one strategy is run on test, and only if it passes on dev first. `pct` with one retry (`pct_retry`) passed the screen but failed the second dev check, run after its test run had started (+0.17 cm vs keep-percentile on the 24 other dev children; limit 0.1), so its test result is exploratory: at 12 months, {{pair:strat_pct_retry:keep_z:height:12:d}} cm [{{pair:strat_pct_retry:keep_z:height:12:lo}}, {{pair:strat_pct_retry:keep_z:height:12:hi}}] against keep-percentile and {{pair:strat_pct_retry:agent_tier2:height:12:d}} cm [{{pair:strat_pct_retry:agent_tier2:height:12:lo}}, {{pair:strat_pct_retry:agent_tier2:height:12:hi}}] against tier 2. Its moves from 9 y were nearly all upward; without the prompt's puberty sentence (`pct_neutral`, dev only) it stopped moving (2 of 606 values) and tied keep-percentile.

**Subgroups (exploratory, defined after the test results).** Forecasts are grouped by age at cutoff (0–2, 2–6, 6–10, 10–18 y) × *percentile swing* (max − min centile over visible visits in the prior 12 months; 5-point bins merged to ≥ 20 children and ≥ 30 forecasts): 26 groups. **H4**: in teenagers whose centile swung ≥ 10 points, the agent beats keep-percentile. Same paired bootstrap, no correction; H4 was written after the main results.

**Study B: calculator audit.** 301 test items built in code from Berkeley visits (seed 3), each with an exact answer from the LMS formula: 200 clean visits stratified by sex, measure and age band, and about 100 traps (the value in inches or pounds; one value at 23.9 and at 24.0 months, either side of the WHO→CDC switch; an age past the charts' 240 months, where the right answer is a warning; z = ±3.5). The agent answers with a z-score, percentile, reference and optional warning, with no tools (tier 0) or with the calculator (tier 1). Each answer is labelled by code (unit error, wrong reference, arithmetic, missing warning, ...); a warning reading "null" counts as none, a scorer fix made after test scoring. **H3**: the calculator lowers the *silent-failure* rate (a wrong answer with no warning), tier 1 minus tier 0, with the same child bootstrap. Two baselines check the scoring: always answering z = 0 fails silently on 79 % of items, and the exact formula applied to the raw input fails only on the 25 imperial items.

## 3. Controls

1. **Positive (tools are correct).** The WHO median length of a 12-month-old boy returns z = 0.000, the 97th centile 80.2 cm as published, and z → value → z round-trips within 10⁻¹³. **Passed.**
2. **Negative (the evaluation can fail).** Each task on a fixed 30-child subset gets another same-sex child's history at the same cutoff (Table 3, Figure 4). Keep-percentile's 12-month height MAE rises from {{mae:keep_z:height:12}} cm (own history, all test children) to **{{ctl:shuffled:keep_z:height:12}} cm**. **Passed for the baselines.** Agent tier 2 on the same children: {{ctl:shuffled:agent_tier2:height:12}} cm. **Passed for the agent:** it degrades as much as the baselines, so it reads the child's history rather than recalling the public data or answering with population medians.
3. **Robustness (noise).** Noise (SD 1 cm, 0.3 kg) on the visible history only, same 30 children: keep-percentile {{mae:keep_z:height:12}} → {{ctl:noise:keep_z:height:12}} cm, z-trend {{mae:z_trend:height:12}} → {{ctl:noise:z_trend:height:12}} cm, since a slope amplifies one bad visit. Agent tier 2: {{mae:agent_tier2:height:12}} → {{ctl:noise:agent_tier2:height:12}} cm.
4. **Known artifact (24-month switch).** Carrying a z-score across the WHO→CDC switch makes keep-percentile under-predict 6-month height by **−1.40 cm** (MAE 1.71 vs 0.80 cm). Agent tiers 0/2 bias: {{ctlbias:crossing:agent_tier0:height:6}} / {{ctlbias:crossing:agent_tier2:height:6}} cm.

## 4. Results

**Baselines (Table 1, Figure 1).** Keep-percentile reaches a height MAE of **0.80 cm** [0.74, 0.88] at 6 months and **1.09 cm** [0.99, 1.17] at 12 months (weight 0.81 and 1.36 kg), with small bias; 63 % of 12-month height forecasts are within 1 cm. Mean-of-3 is worse (+0.41 cm [0.35, 0.47] at 12 months) and z-trend is no better (+0.12 cm [0.05, 0.18]). Errors peak in infancy and around puberty (Figure 3).

**H1: do tools reduce the agent's error? (Tables 1–2, Figure 2).** Tier 0 (no tools): 12-month height MAE {{mae:agent_tier0:height:12}} cm, weight {{mae:agent_tier0:weight:12}} kg, invalid rate {{invalid:agent_tier0}} %. Tier 1: {{mae:agent_tier1:height:12}} cm / {{mae:agent_tier1:weight:12}} kg. Tier 2: {{mae:agent_tier2:height:12}} cm / {{mae:agent_tier2:weight:12}} kg. Paired at 12 months, tier 1 minus tier 0 = {{pair:agent_tier1:agent_tier0:height:12:d}} cm [{{pair:agent_tier1:agent_tier0:height:12:lo}}, {{pair:agent_tier1:agent_tier0:height:12:hi}}] and tier 2 minus tier 1 = {{pair:agent_tier2:agent_tier1:height:12:d}} cm [{{pair:agent_tier2:agent_tier1:height:12:lo}}, {{pair:agent_tier2:agent_tier1:height:12:hi}}]. **H1** (tier 2 minus tier 0, height pooled over both horizons): {{primary:H1:height:d}} cm [{{primary:H1:height:lo}}, {{primary:H1:height:hi}}].
**H1 is not supported: the tools make the agent worse.** The loss comes with the z-score tools (CI excludes zero); the reference-curve tool does not win it back.
Tiers 1/2 made {{tools:agent_tier1}} / {{tools:agent_tier2}} tool calls per task.

**H2: does tier 2 beat keep-percentile?** Tier 2 minus keep-percentile, height pooled over both horizons: {{primary:H2:height:d}} cm [{{primary:H2:height:lo}}, {{primary:H2:height:hi}}]; weight (secondary): {{primary:H2:weight:d}} kg [{{primary:H2:weight:lo}}, {{primary:H2:weight:hi}}].
**H2 is not supported: tier 2 is worse than keep-percentile.** On dev, the agent's losses were concentrated in forecasts that moved more than 0.6 SD off the child's centile line; on test too, such moves (16 % of tier 2's height forecasts) carry 64 % of its extra error.

**The statistical baseline.** `ridge_z` is more accurate than keep-percentile for 6-month height (−0.08 cm [−0.11, −0.05]) and for weight at both horizons (−0.11 and −0.09 kg), but slightly worse for 12-month height (+0.05 cm [+0.02, +0.08]): a few lines of statistics on the recent z trend already capture some of what keep-percentile misses.

**Study B (Table 5, Figure 5).** Silent-failure rate, no tools: {{calc:calc_tier0:silent_failure}} %; with the calculator: {{calc:calc_tier1:silent_failure}} %; H3 difference {{h3:d}} points [{{h3:lo}}, {{h3:hi}}]: **H3 is supported.** Without tools the agent fails silently most at the 24-month switch ({{calc:calc_tier0:by_trap:boundary}} %) and on imperial and z = ±3.5 items ({{calc:calc_tier0:by_trap:imperial}} % each) and declines a third of items with a warning; with the calculator no item type exceeds {{calc:calc_tier1:by_trap:imperial}} %.

**H4: subgroups (exploratory; Table 6, Figure 6).** In teenagers keep-percentile's 12-month height MAE rises with swing from 0.92 to 1.72 cm (≥ 10 points, 29 children), where z-trend does better (1.14 cm; under 2 y it is much worse). No agent tier beats keep-percentile in any of the 26 groups (tiers 0–3 worse in 18, 23, 21, 21). In high-swing teenagers tier 0 ties at 6 months (−0.10 cm [−0.46, +0.29]); at 12 months tiers 0–3 are 0.25–0.83 cm worse in height and 1.45–3.20 kg in weight. **H4 is not supported** (small groups).

## 5. Discussion

**Conclusion.** The baseline half of the study is settled: on 102 held-out children, "stay on the same percentile" predicts height to within about 1 cm a year ahead, and two plausible refinements do not beat it. The agent half answers no: tools made the agent less accurate (H1, {{primary:H1:height:d}} cm [{{primary:H1:height:lo}}, {{primary:H1:height:hi}}]) and tier 2 stayed behind keep-percentile (H2, {{primary:H2:height:d}} cm [{{primary:H2:height:lo}}, {{primary:H2:height:hi}}]), but the calculator cut silent percentile errors from {{calc:calc_tier0:silent_failure}} % to {{calc:calc_tier1:silent_failure}} % (H3). No subgroup favours the agent (H4). In the app, the forecast parents see is chosen by a rule fixed on dev (lowest dev height error, ties to the simpler method): keep-percentile overall; per age band (changed after the test results) keep-percentile under 9 y and ridge from 9 y, as the test children confirm. For 10–18 year olds whose height percentile moved by 10 or more points in the past year, the app forecasts height with the damped percentile trend instead (29 test children: 12-month height MAE 1.14 cm vs 1.72 cm for keep-percentile and 1.62 cm for ridge); this rule also comes from the test results and is exploratory. The AI tiers are not used in the app. Each is shown with the middle 80 % of its real test errors as a "likely" range, and Study B's traps became checks in code (units converted by code, implausible jumps confirmed, no range far outside the reference).

**Limitations.** (1) *One historical cohort* (born 1928–29, one city): absolute errors may not transfer; comparisons between methods are what we test. (2) *Sample size*: differences smaller than about {{primary:H2:height:half}} cm cannot be detected; subgroups hold 29–101 children and are compared 26 times uncorrected. Agent results come from one run of one local model; the intervals cover which children were sampled, not a second generation, and other models may differ. (3) *Memorization*: the data are public; the shuffled-history control checks that the agent reads the history but cannot rule out partial recall. (4) *Noisy truth*: follow-up visits carry about 0.5–1 cm measurement error. (5) *Not clinical*: explanations to parents were not evaluated. A second run or a modern cohort moving a paired CI across zero would withdraw that claim.

**Extension and next steps.** For adult height (18 y, cutoffs 2–14 y, Table 4) keep-percentile errs by **3.24 cm** [2.85, 3.63] and z-trend by 7.86 cm; agent not run. Next: velocity-centile tools, a modern cohort, scoring the explanations. **Reproducibility:** code, runs and seeds at github.com/YyyyiJin/tinytrend; `backend/data_prep.py` fetches and checksums the data.

## References

1. Tuddenham, R. D., & Snyder, M. M. (1954). Physical growth of California boys and girls from birth to eighteen years. *University of California Publications in Child Development*, 1, 183–364.
2. Cole, T. J., Donaldson, M. D., & Ben-Shlomo, Y. (2010). SITAR — a useful instrument for growth curve analysis. *International Journal of Epidemiology*, 39(6), 1558–1566. (R package `sitar`, dataset `berkeley`.)
3. WHO Multicentre Growth Reference Study Group (2006). *WHO Child Growth Standards: Length/height-for-age, weight-for-age, weight-for-length, weight-for-height and body mass index-for-age.* Geneva: WHO.
4. Kuczmarski, R. J., et al. (2002). 2000 CDC growth charts for the United States: methods and development. *Vital and Health Statistics*, 11(246).
5. Cole, T. J., & Green, P. J. (1992). Smoothing reference centile curves: the LMS method and penalized likelihood. *Statistics in Medicine*, 11(10), 1305–1319.
6. Grummer-Strawn, L. M., Reinold, C., & Krebs, N. F. (2010). Use of World Health Organization and CDC growth charts for children aged 0–59 months in the United States. *MMWR Recommendations and Reports*, 59(RR-9), 1–15.

## Tables and figures

TABLES_PLACEHOLDER


![**Figure 1.** MAE by method for height (left) and weight (right) at 6 months (light) and 12 months (dark), held-out test split. Error bars: 95 % CI, bootstrap over children.](figures/fig1_mae_by_method.png)

![**Figure 2.** Paired difference in absolute error against keep-percentile on identical targets. Left of zero = more accurate than the baseline. Bars: 95 % CI, bootstrap over children.](figures/fig2_paired_vs_keepz.png)

![**Figure 3.** 12-month MAE by age at cutoff. Errors peak in infancy and early puberty, where children cross centile lines.](figures/fig3_mae_by_age.png)

![**Figure 4.** Controls, 12-month height MAE: own history, history with measurement noise (SD 1 cm), and another child's history (negative control).](figures/fig4_controls.png)

![**Figure 5.** Study B: silent failures (a wrong answer with no warning) and z-score error by method, on clean and trap items. Baselines: always z = 0, and the exact formula on the raw input.](figures/fig5_calc.png)

![**Figure 6.** Exploratory: ages 10–18 y, paired difference in absolute error against keep-percentile by percentile swing in the 12 months before the cutoff. Below zero = more accurate than keep-percentile. Bars: 95 % CI, bootstrap over children; hollow markers: fewer than 20 children.](figures/fig6_subgroups_10-18y.png)
