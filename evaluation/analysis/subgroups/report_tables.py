"""Table 6 of the report (paper/subgroup_tables.md) from the subgroup results.

    python evaluation/analysis/subgroups/report_tables.py [evaluation/analysis/subgroups/out]
build_paper.py appends paper/subgroup_tables.md after the other tables.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "evaluation/analysis/subgroups/out"
d = pd.read_csv(out / "by_age_vol_test.csv")
LAB = {"keep_z": "keep-percentile", "z_trend": "z-trend", "ridge_z": "ridge on z", "agent_tier0": "agent tier 0",
       "agent_tier1": "agent tier 1", "agent_tier2": "agent tier 2", "agent_tier3": "agent tier 3",
       "strat_pct_retry": "agent pct_retry (exploratory)"}
n_groups = len(d[["age_band", "measure", "horizon", "vol_bin"]].drop_duplicates())

lines = [f"**Table 6.** Exploratory subgroups (chosen after the main test results). Top: in how many of the {n_groups} "
         "groups (age band at cutoff x measure x horizon x percentile swing in the 12 months before the cutoff) each "
         "method's paired difference from keep-percentile has a 95% CI (child bootstrap, 2,000 resamples) wholly above "
         "0 (worse), wholly below 0 (better) or spanning 0. Bottom: ages 10-18 y with a swing of 10 points or more.", "",
         "| Method | Worse | No clear difference | Better |", "|---|---|---|---|"]
v = d[d.method != "keep_z"].groupby(["method", "verdict"]).size().unstack(fill_value=0)
for m in LAB:
    if m in v.index:
        r = v.loc[m]
        lines.append(f"| {LAB[m]} | {r.get('worse', 0)} | {r.get('no clear difference', 0)} | {r.get('better', 0)} |")

g = d[(d.age_band == "10-18y") & (d.vol_bin == "10+")]
lines += ["", "| Target | Children / forecasts | Method | MAE | Within 1 cm / 0.5 kg | Bias | vs keep-percentile [95% CI] |",
          "|---|---|---|---|---|---|---|"]
for (meas, h), gg in g.groupby(["measure", "horizon"], sort=False):
    for _, r in gg.set_index("method").reindex(list(LAB)).dropna(subset=["MAE"]).iterrows():
        diff = "" if pd.isna(r.diff_vs_keep) else f"{r.diff_vs_keep:+.2f} [{r.diff_lo:+.2f}, {r.diff_hi:+.2f}]"
        lines.append(f"| {meas} +{h} mo | {int(r.n_children)} / {int(r.n_forecasts)} | {LAB[r.name]} | {r.MAE:.2f} | "
                     f"{100 * r.hit:.0f}% | {r.bias:+.2f} | {diff} |")
(ROOT / "paper" / "subgroup_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote paper/subgroup_tables.md")
