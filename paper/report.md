---
title: "Do Growth-Chart Tools Make an LLM Agent a Better Pediatric Growth Forecaster?"
subtitle: "tinyTrend · CSYE 7380 Generative AI · Final Project Report"
author: "Team Wonder Trio: Lujia Yang, Jie Li, Yi Jin"
date: "December 2026"
---

<!--
DRAFT STATUS. Baseline and control numbers below are real (held-out test split, all 102 test children).
Every number for the LLM agent is a placeholder written as [[TBD: ...]]. To fill them in:
  1. run notebooks/evaluation.ipynb with SPLIT="test", MAX_CHILDREN=None, REPS=3, RUN_NAME=f"{PROVIDER}_final"
  2. python scripts/paper_results.py --run <RUN_NAME>      (regenerates paper/tables.md, numbers.json, figures)
  3. replace each [[TBD]] with the value from paper/tables.md / paper/numbers.json, and pick the matching
     sentence in Results and Discussion (both outcomes are pre-written; delete the one that did not happen).
  4. python scripts/build_paper.py                         (writes paper/report.pdf; check it is <= 3 pages of text)
-->

## 1. Question

**Research question.** *When an LLM agent forecasting a child's height and weight 6 and 12 months ahead is given WHO/CDC growth-chart calculation tools step by step, does its mean absolute error fall, and does it fall below the error of the "stay on the same percentile" rule?*

Pediatricians plot each visit on WHO (0–2 y) or CDC (2–20 y) growth charts and judge a child by whether they keep to their own centile line. Parents increasingly ask chatbots the same question ("how tall will she be next year?"). An LLM can read a measurement history and talk about it fluently, but turning centimetres into z-scores through the LMS formula, and back, is exact arithmetic on published tables, which LLMs are known to approximate. Our proposal asked whether giving the model calculation tools (exposed as MCP-style tool schemas) fixes this. We turned that into two testable claims: **H1** each added tool tier lowers MAE (tier 1 < tier 0, tier 2 ≤ tier 1), and **H2** the best agent tier has lower MAE than the keep-percentile baseline. Either claim can fail, and the clinical literature suggests H2 is hard: keep-percentile is a strong rule for healthy children.

## 2. Method

**Data.** Berkeley Growth Study (Tuddenham & Snyder, 1954; R package `sitar::berkeley`): 136 children followed from birth to 21 y, with height and weight at every visit (quarterly to 2 y, yearly 2–8 y, half-yearly after). WHO 2006 and CDC 2000 LMS tables are taken from the `rcpchgrowth` package data.

**Task.** For a child and a cutoff age (0.75, 1.25, 4, 7, 10, 12, 14, 16 y) the method sees every measurement up to the cutoff and forecasts height and weight at the real follow-up visits nearest to cutoff + 6 and + 12 months (±1.2 months). Everything after the cutoff is hidden. Children are split 30 % dev / 70 % test by a SHA-256 hash of their id; prompts and tools were developed on dev only. The held-out **test split has 102 children, 791 tasks and 1,283 target visits** (2,566 height or weight targets). Tasks whose targets cross 24 months, where the reference switches from WHO length to CDC stature, form a separate hard subset (100 tasks) and are excluded from the main comparison.

**Methods compared.** All methods produce a number in cm or kg for every target.

* *Baselines* (no LLM): **keep-percentile** (`keep_z`, primary baseline: carry the last z-score forward and convert back at the target age); **mean-of-3 z** (carry the mean z of the last three visits); **z-trend** (extrapolate the z-score slope of the last three visits, damped by half).
* *Agent* (Claude `claude-opus-5-5`, adaptive thinking, effort "medium" [[TBD: confirm the model and settings recorded in the run log]]; manual tool-use loop, at most 12 turns). **Tier 0**: no tools. **Tier 1**: `compute_zscore`, `value_from_zscore`. **Tier 2**: tier 1 + `get_reference_curve` (centile curves over an age range). A tier 3 adding `check_growth_flags` is evaluated only on category accuracy and not reported here.

**Held constant across tiers:** the model and its settings, the system prompt, the user prompt format, the tasks and targets, and the output channel: every tier must answer through the same strict-schema `submit_forecast` tool, and a forecast missing a target or with an implausible value is scored as invalid. **Manipulated:** only the list of calculation tools. No tool returns a forecast; the agent must still decide which z-score (or growth velocity) to assume, so a tool-equipped agent that simply mimicked keep-percentile would tie the baseline rather than beat it.

**Metrics and uncertainty.** Primary: mean absolute error (MAE) per measure and horizon. Secondary: z-score MAE, bias, hit rates (|error| ≤ 1 cm / 0.5 kg), invalid-output rate, tool calls and tool errors. Methods are compared *paired*, on the identical targets, as the mean of |error A| − |error B|. All 95 % confidence intervals come from a bootstrap that resamples children (1,000 resamples, seed 0), because the targets of one child are correlated. We call a difference real only when its CI excludes 0. Each agent task is run [[TBD: 3]] times; per-target errors are averaged over valid repetitions.

## 3. Controls

1. **Positive control (tools are correct).** The WHO median length of a 12-month-old boy (75.75 cm) returns z = 0.000, the 97th centile at that age returns 80.2 cm (published: 80.2 cm), and z → value → z round-trips with error < 10⁻¹³ for both sexes, both references and five ages. **Passed.**
2. **Negative control (the evaluation can fail).** Each task is given the history of another child of the same sex at the same cutoff. A method that really uses the child's own history must get much worse. Keep-percentile's 12-month height MAE rises from 1.09 cm to **6.79 cm** [6.27, 7.35] and weight from 1.36 kg to 7.25 kg; z-trend behaves the same (Table 3, Figure 4). **Passed for the baselines.** For the agent: tier 0 [[TBD]] cm, tier 2 [[TBD]] cm. *If an agent tier does not degrade by a similar margin, it is ignoring the history (e.g. answering from population medians or from memory of the public dataset), and its main-result MAE should not be interpreted as forecasting skill.*
3. **Robustness control (measurement noise).** Gaussian noise (SD 1 cm, 0.3 kg) is added to the visible history only; truth is untouched. Keep-percentile's 12-month height MAE rises from 1.09 to 1.41 cm, z-trend's from 1.20 to 1.84 cm, because extrapolating a slope amplifies a single bad measurement. Agent tiers 0/2: [[TBD]] / [[TBD]] cm.
4. **Known-artifact subset (24-month reference switch).** Carrying a z-score across the WHO→CDC switch, with no real change in growth, produces a predictable artifact: keep-percentile under-predicts 6-month height by **−1.40 cm** on average (MAE 1.71 cm vs 0.80 cm in the main set). This is a task with a known failure mode; an agent that knows about the switch should show a smaller bias. Agent tier 2 bias: [[TBD]] cm.

## 4. Results

**Baselines (Table 1, Figure 1).** On the test split keep-percentile reaches a 6-month height MAE of **0.80 cm** [0.74, 0.88] and a 12-month MAE of **1.09 cm** [0.99, 1.17]; for weight 0.81 kg [0.74, 0.89] and 1.36 kg [1.24, 1.48]. Its bias is small (−0.15 cm and +0.05 kg at 12 months), and 63 % of 12-month height forecasts are within 1 cm. Smoothing over three visits is clearly worse (+0.41 cm [0.35, 0.47] at 12 months), so the latest measurement carries most of the information. Extrapolating the z-trend does not help on average: it ties at 6 months for height, is worse at 12 months (+0.12 cm [0.05, 0.18]) and is slightly better only for 6-month weight (−0.06 kg [−0.10, −0.02]). Keep-percentile is therefore the baseline to beat. Errors are largest in infancy and around puberty (cutoffs 12–14 y), where children leave their centile line (Figure 3).

**H1: do tools reduce the agent's error? (Tables 1–2, Figure 2).** Tier 0 (no tools): 12-month height MAE [[TBD]] cm, weight [[TBD]] kg, invalid rate [[TBD]] %. Tier 1: [[TBD]] cm / [[TBD]] kg. Tier 2: [[TBD]] cm / [[TBD]] kg. Paired, tier 1 minus tier 0 = [[TBD]] cm [[[TBD]], [[TBD]]] and tier 2 minus tier 1 = [[TBD]] cm [[[TBD]], [[TBD]]].
*[[CHOOSE ONE: (a) "Adding the z-score tools lowers error by X cm, and the CI excludes zero; the reference-curve tool adds no further gain." (b) "The CIs of all tier differences include zero: with this model, the tools do not measurably change forecast accuracy."]]*
Tool use: tier 1/2 made on average [[TBD]] tool calls per task, [[TBD]] % of which returned an error (wrong argument or out-of-range age).

**H2: does the best agent beat keep-percentile?** Best tier minus keep-percentile, 12-month height: [[TBD]] cm [[[TBD]], [[TBD]]]; weight: [[TBD]] kg [[[TBD]], [[TBD]]].
*[[CHOOSE ONE: (a) "The agent is more accurate than keep-percentile, mainly at ages X–Y (Figure 3)." (b) "No agent tier beats keep-percentile: the best tier is within ±X cm of the baseline (CI includes zero), i.e. the tools let the LLM reproduce the baseline but not improve on it." (c) "Every agent tier is worse than keep-percentile."]]*

## 5. Discussion

**Conclusion.** The baseline half of the study is settled: on 102 held-out children, "stay on the same percentile" predicts height to within about 1 cm a year ahead, and two plausible refinements do not beat it. [[TBD: one sentence on H1 and one on H2 from the paired CIs above.]] We only claim what the paired CIs support; a difference whose CI includes zero is reported as no detectable difference, not as a trend.

**Limitations.** (1) *One historical cohort.* Berkeley children were born in 1928–29 in California and are measured against references built on later populations, so absolute errors may not transfer to today's children; relative comparisons between methods are what we test. (2) *Sample size.* 102 test children give CIs of roughly ±0.1 cm on baseline MAE; agent differences smaller than about [[TBD: CI half-width]] cm cannot be detected. Tier results come from [[TBD]] repetitions of one model at one effort level; other models may behave differently. (3) *Possible memorization.* The Berkeley data are public; the negative control is our check that the agent is reading the given history, but it cannot rule out partial recall. (4) *Measurement error in the truth.* Follow-up visits are themselves measured with roughly 0.5–1 cm error, which sets a floor on every method's MAE. (5) *Not clinical.* Forecasts are evaluated as numbers; we did not test whether explanations to parents are correct or safe.

**What would change the conclusion.** If the agent's advantage (or deficit) disappears when the shuffled-history control is applied, the result reflects prior knowledge rather than use of the child's data. If a re-run with a different seed, more repetitions, or the 70 % test split replaced by a new cohort (e.g. a modern longitudinal sample) moves a paired CI across zero, the corresponding claim should be withdrawn.

**Extension: adult height.** As a supplementary experiment outside the main question, the same methods forecast height at 18 years from the history up to a cutoff of 2–14 y (102 test children, 714 tasks; Table 4). Keep-percentile is off by **3.24 cm** [2.85, 3.63] on average (4.5 cm from age 2, 2.7–3.0 cm from age 8–14), about three times its 12-month error, because puberty timing moves children across centiles. Extrapolating the z-trend over many years fails badly (7.86 cm). Agent tiers 0/2: [[TBD]] / [[TBD]] cm; paired vs keep-percentile [[TBD]] cm [[[TBD]], [[TBD]]]. We report this separately and do not use it to answer H1 or H2.

**Next steps.** Evaluate the agent on the 24-month switch subset and on puberty-age cutoffs, where the baseline is weakest; test a tool that gives *velocity* centiles rather than distance centiles; and score the faithfulness of the parent-facing explanation against the tool outputs.

**Reproducibility.** Code, tests and the notebook are at github.com/YyyyiJin/tinytrend; dependencies are pinned in `requirements.txt`, and the data files are not committed: `backend/data_prep.py` downloads Berkeley from a pinned commit, builds the LMS tables, and checks both against fixed SHA-256 checksums. Every random step is seeded (split hash, bootstrap seed 0, noise seed 1, shuffle seed 2). `notebooks/evaluation.ipynb` produces the agent runs; `scripts/paper_results.py` produces every number, table and figure in this report from those runs. Figures 1–4 correspond one-to-one to that script.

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
