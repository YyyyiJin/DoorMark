# Final report

* `report.md` – the report source (Question, Method, Controls, Results, Discussion; max 3 pages of text).
  Agent numbers are marked `[[TBD]]` until the agent tiers have been run on the test split.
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
| Figure 4 `fig4_calc.png` | `scripts/calc_report.py` |
| (not in the report) `extra_controls.png` | `scripts/paper_results.py` |
