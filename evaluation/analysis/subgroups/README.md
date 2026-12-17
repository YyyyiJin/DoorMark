# Exploratory subgroups: accuracy by age band and percentile swing (H4)

Behind Table 6 and Figure 6 of the report. **Exploratory:** the groups and H4 were defined after the main Study A test
results were known, so treat the results as hypotheses for new data, not confirmed findings.

Run from the repository root (needs `backend/data/` from `backend/data_prep.py` and the committed run
`evaluation/results/qwen3-8b_final/main.jsonl`; no model is called, the baselines are recomputed deterministically):

```bash
python evaluation/analysis/subgroups/subgroup_eval.py --out evaluation/analysis/subgroups/out --test evaluation/results/qwen3-8b_final/main.jsonl
python evaluation/analysis/subgroups/report_tables.py          # paper/subgroup_tables.md (Table 6)
python evaluation/analysis/subgroups/plot_subgroup.py evaluation/analysis/subgroups/out test 10-18y paper/figures/fig6_subgroups_10-18y.png
python evaluation/scripts/build_paper.py
```

* **Task set:** Study A's test tasks (102 children). Dev has no full agent run, so there is no dev version.
* **Percentile swing:** highest minus lowest centile (0–100) of that measure over the visible visits in the 12 months
  before the cutoff (at least 2 visits); windows that cross the 24-month WHO→CDC switch are dropped.
* **Groups:** age at cutoff 0–2, 2–6, 6–10, 10–18 y × 5-point swing bins, merged from the top until each bin has
  ≥ 20 children and ≥ 30 forecasts at every horizon: 26 groups (age × measure × horizon × swing).
* **Statistics:** MAE, hit rate (height ≤ 1 cm, weight ≤ 0.5 kg), bias, and the paired difference from keep-percentile
  on the same targets, each with a 95 % CI from a bootstrap over children (2,000 resamples, seed 0). No correction for
  the 26 comparisons per method.
* `out/by_age_vol_test.csv` is the committed output the table and figure read; the script also writes per-forecast
  and other groupings (`by_vol_*`, `by_age_*`, `forecasts_*.csv.gz`) that are not committed.
* `strat_pct_retry` is exploratory in the report too (it failed its second dev check).
