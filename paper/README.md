# Final report

* `project_report.md` / `project_report.pdf` – **the report we submit**: the two pages the course rubric asks for
  (Title, Team members, Contributions, Problem, Accomplishments, Significance, Next steps). Built by
  `python evaluation/scripts/build_project_report.py`, which fills the same number slots and fails past two pages.
* The technical report below has the full method, controls, tables and figures; the project report points to it.

* `report.md` – the report source (Question, Method, Controls, Results, Discussion; max 3 pages of text).
  Numbers are written as slots (`{{mae:agent_tier2:height:12}}`) that `evaluation/scripts/build_paper.py` fills from
  `numbers.json` and `calc_numbers.json` (see `evaluation/scripts/fill_numbers.py`); a slot with no number yet, and a sentence
  that still needs a person, show as `[[TBD ...]]`.
* `report.pdf` – built from `report.md`; TBD placeholders are highlighted in yellow.
* `tables.md`, `numbers.json`, `figures/` – generated, do not edit by hand.

## Reproduce

```bash
pip install -r requirements.txt
python evaluation/scripts/paper_results.py                 # baselines + controls on the test split, all tables and figures
# the reported run is evaluation/results/qwen3-8b_final (one repetition per task); for a new run see the README:
python evaluation/scripts/paper_results.py --run <run>     # adds the agent tiers to every table and figure
python evaluation/scripts/build_paper.py                   # report.pdf (needs pandoc and Chrome/Chromium), checks the page limit
python evaluation/scripts/build_project_report.py          # project_report.pdf, the two-page report; fails past two pages
```

| Figure | Produced by |
|---|---|
| Figure 1 `fig1_mae_by_method.png` | `evaluation/scripts/paper_results.py` |
| Figure 2 `fig2_paired_vs_keepz.png` | `evaluation/scripts/paper_results.py` |
| Figure 3 `fig3_mae_by_age.png` | `evaluation/scripts/paper_results.py` |
| Figure 4 `fig4_controls.png` | `evaluation/scripts/paper_results.py` |
| Figure 5 `fig5_calc.png` | `evaluation/scripts/calc_report.py` |
| Figure 6 `fig6_subgroups_10-18y.png`, Table 6 `subgroup_tables.md` | `evaluation/analysis/subgroups/` (exploratory, see its README) |
