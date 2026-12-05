# Final report

* `report.md` – the report source (Question, Method, Controls, Results, Discussion; max 3 pages of text).
  Numbers are written as slots (`{{mae:agent_tier2:height:12}}`) that `scripts/build_paper.py` fills from
  `numbers.json` and `calc_numbers.json` (see `scripts/fill_numbers.py`); a slot with no number yet, and a sentence
  that still needs a person, show as `[[TBD ...]]`.
* `report.pdf` – built from `report.md`; TBD placeholders are highlighted in yellow.
* `tables.md`, `numbers.json`, `figures/` – generated, do not edit by hand.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/paper_results.py                 # baselines + controls on the test split, all tables and figures
# after running notebooks/evaluation.ipynb with SPLIT="test", MAX_CHILDREN=None, REPS=3, RUN_NAME="<run>":
python scripts/paper_results.py --run <run>     # adds the agent tiers to every table and figure
python scripts/build_paper.py                   # report.pdf (needs pandoc and Chrome/Chromium), checks the page limit
```

| Figure | Produced by |
|---|---|
| Figure 1 `fig1_mae_by_method.png` | `scripts/paper_results.py` |
| Figure 2 `fig2_paired_vs_keepz.png` | `scripts/paper_results.py` |
| Figure 3 `fig3_mae_by_age.png` | `scripts/paper_results.py` |
| Figure 4 `fig4_controls.png` | `scripts/paper_results.py` |
| Figure 5 `fig5_calc.png` | `scripts/calc_report.py` |
| Figure 6 `fig6_subgroups_10-18y.png`, Table 6 `subgroup_tables.md` | `analysis/subgroups/` (exploratory, see its README) |
