"""Chart: paired error difference vs keep_z (method - keep_z, child bootstrap 95% CI) by percentile volatility.

    python plot_subgroup.py OUTDIR [split] [age_band] [png]   # reads OUTDIR/by_vol_<split>.csv (by_age_vol_ with an age band),
                                                              # writes png (default OUTDIR/diff_vs_keepz_<split>[_<age>].png)
Below 0 = more accurate than keep_z. Hollow markers = fewer than 20 children in that bin.
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

out = Path(sys.argv[1]); split = sys.argv[2] if len(sys.argv) > 2 else "test"
age = sys.argv[3] if len(sys.argv) > 3 else None    # e.g. 10-18y: read by_age_vol and keep that age band
d = pd.read_csv(out / (f"by_age_vol_{split}.csv" if age else f"by_vol_{split}.csv"))
if age:
    d = d[d.age_band == age]
ORDER = ["z_trend", "ridge_z", "agent_tier0", "agent_tier1", "agent_tier2", "agent_tier3", "strat_pct_retry"]
COL = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#008a17"]))
LAB = {"z_trend": "z-trend", "ridge_z": "ridge on z", "agent_tier0": "AI Tier 0", "agent_tier1": "AI Tier 1",
       "agent_tier2": "AI Tier 2", "agent_tier3": "AI Tier 3", "strat_pct_retry": "AI pct_retry (exploratory)"}
methods = [m for m in ORDER if m in set(d.method)] + sorted(m for m in set(d.method) if m not in ORDER and m != "keep_z")
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=False)
for ax, (meas, h) in zip(axes.flat, [("height", 6), ("height", 12), ("weight", 6), ("weight", 12)]):
    g = d[(d.measure == meas) & (d.horizon == h)]
    bins = list(dict.fromkeys(g.vol_bin))
    ax.axhline(0, color="#4C566A", lw=1.2)
    ax.text(len(bins) - 0.6, 0, " keep_z", va="center", fontsize=8, color="#666666")
    k = len(methods)
    for j, m in enumerate(methods):
        r = g[g.method == m].set_index("vol_bin").reindex(bins)
        x = [i + (j - (k - 1) / 2) * 0.1 for i in range(len(bins))]
        c = COL.get(m, "#888888")
        ax.errorbar(x, r.diff_vs_keep, yerr=[r.diff_vs_keep - r.diff_lo, r.diff_hi - r.diff_vs_keep],
                    fmt="none", ecolor=c, elinewidth=1.2, alpha=0.8)
        ax.plot(x, r.diff_vs_keep, color=c, lw=2, label=LAB.get(m, m))
        small = r.small_group.fillna(True).astype(bool)
        ax.scatter([xi for xi, s in zip(x, small) if not s], r.diff_vs_keep[~small.values], s=36, color=c,
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.scatter([xi for xi, s in zip(x, small) if s], r.diff_vs_keep[small.values], s=36, facecolor="white",
                   edgecolor=c, linewidth=1.5, zorder=3)
    kz = g[g.method == "keep_z"].set_index("vol_bin").reindex(bins)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([f"{b}\nn={int(n)} / {int(c)} kids\nkeep_z MAE {mae:.2f}" if pd.notna(n) else b
                        for b, n, c, mae in zip(bins, kz.n_forecasts, kz.n_children, kz.MAE)], fontsize=7.5)
    unit = "cm" if meas == "height" else "kg"
    ax.set_title(f"{meas.capitalize()}, +{h} months", loc="left", fontsize=10, color="#191919")
    ax.set_ylabel(f"MAE minus keep_z ({unit})")
    ax.grid(axis="y", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
for ax in axes[1]: ax.set_xlabel("Percentile volatility in the 12 months before the cutoff (points)")
h_, l_ = axes[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=min(len(l_), 4), frameon=False, bbox_to_anchor=(0.5, 0.995))
fig.suptitle(f"Study A {split} set{', ages ' + age if age else ', all ages'}: error vs keep_z by percentile volatility (below 0 = better than keep_z; "
             "bars = child bootstrap 95% CI; hollow = under 20 children)", y=0.905, fontsize=9, color="#666666")
fig.tight_layout(rect=(0, 0, 1, 0.89))
name = Path(sys.argv[4]) if len(sys.argv) > 4 else out / f"diff_vs_keepz_{split}{'_' + age if age else ''}.png"
fig.savefig(name, dpi=160)
print("wrote", name)
