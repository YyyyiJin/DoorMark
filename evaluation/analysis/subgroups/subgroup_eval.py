"""Study A subgroup comparison: keep_z vs z_trend vs ridge_z vs the AI tiers, by age band x percentile volatility.

Reads the existing Study A per-forecast outputs (no model is rerun). Baselines and ridge_z are recomputed from the repo
code on exactly the Study A task set (main_tasks(split)); AI rows come from the run's main.jsonl.

    # from the repository root; needs backend/data/berkeley.csv + lms_tables.json
    python evaluation/analysis/subgroups/subgroup_eval.py --out OUTDIR [--test evaluation/results/qwen3-8b_final/main.jsonl] [--dev <dev agent jsonl>]

Volatility = max - min percentile (0-100) of that measure over the visible visits in [cutoff - 12 mo, cutoff]
(>= 2 visits). Bins of 5 points (by_vol5_unmerged_*.csv keeps them all); adjacent bins are merged (from the top down) inside each age band x measure until
every bin has >= MIN_CHILD children and >= MIN_N forecasts at both horizons. Groups are flagged "small" below
FLAG_CHILD children. CIs: 95% percentile bootstrap resampling children (2000 reps), the same draws for all methods.
"""
from __future__ import annotations

import argparse, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "evaluation" / "scripts"), str(ROOT / "backend")]
import paper_results as P  # noqa: E402
from evaluation.task_sets import main_tasks  # noqa: E402
from growth import growth_ref as gr  # noqa: E402

LOOKBACK = 12.0
EDGES = [0, 5, 10, 15, 20, 101]
AGE_BANDS = [(0, 24, "0-2y"), (24, 72, "2-6y"), (72, 120, "6-10y"), (120, 216, "10-18y")]
HIT = {"height": 1.0, "weight": 0.5}
MIN_CHILD, MIN_N, FLAG_CHILD = 20, 30, 20
BASE = ["keep_z", "z_trend", "ridge_z"]
REPS, SEED = 2000, 0


def volatility(task, measure):
    key = {"height": "height_cm", "weight": "weight_kg"}[measure]
    hist = [r for r in task.history if r.get(key)]
    zs = [(a, z) for a, z in gr.z_series(task.sex, hist, measure) if a >= task.cutoff_months - LOOKBACK - 0.3]
    if len(zs) < 2 or (zs[0][0] < gr.SWITCH_AGE_M) != (task.cutoff_months < gr.SWITCH_AGE_M):
        return np.nan
    pct = [100 * gr._ND.cdf(z) for _, z in zs]
    return max(pct) - min(pct)


def frame(split, agent_file):
    tasks = main_tasks(split)
    with tempfile.TemporaryDirectory() as tmp:
        df = P.baseline_frame(tasks, Path(tmp) / "b.jsonl", split)
    df = df[df.method.isin(BASE)]
    for f in ([agent_file] if isinstance(agent_file, str) else (agent_file or [])):
        a = P.M.load_predictions(Path(f))
        a = a[a.method.map(P.is_model_method) & (a.split == split)]
        df = pd.concat([df, a], ignore_index=True)
    vol = {(t.task_id, m): volatility(t, m) for t in tasks for m in ("height", "weight")}
    df["vol"] = [vol.get((t, m), np.nan) for t, m in zip(df.task_id, df.measure)]
    df["age_band"] = pd.cut(df.cutoff_months, [b[0] for b in AGE_BANDS] + [216], right=False,
                            labels=[b[2] for b in AGE_BANDS]).astype(str)
    df["hit"] = (df.abs_err <= df.measure.map(HIT)).astype(float)
    df["split"] = split
    return df


def bin_label(lo, hi):
    return f"{lo}+" if hi > 100 else f"{lo}-{hi}"


def merged_edges(sub):
    """Merge 5-point bins top-down until each has enough children and forecasts at both horizons."""
    edges = list(EDGES)
    ref = sub[sub.method == "keep_z"].dropna(subset=["vol"])
    def ok(lo, hi):
        g = ref[(ref.vol >= lo) & (ref.vol < hi)]
        hs = sorted(set(ref.horizon))   # 2-6y and 6-10y cutoffs (4y, 7y) only have +12 targets
        return all(((g.horizon == h).sum() >= MIN_N) and g[g.horizon == h].child_id.nunique() >= MIN_CHILD for h in hs)
    i = len(edges) - 2
    while i > 0:
        if not ok(edges[i], edges[i + 1]):
            del edges[i]          # merge bin i into the one below
        i -= 1
    while len(edges) > 2 and not ok(edges[0], edges[1]):
        del edges[1]
    return edges


def boot_idx(children, rng):
    return rng.integers(0, len(children), (REPS, len(children)))


def child_stats(g, col, children):
    s = g.groupby("child_id")[col].agg(["sum", "count"]).reindex(children, fill_value=0)
    return s["sum"].to_numpy(float), s["count"].to_numpy(float)


def ci(s, n, idx):
    est = s[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    return s.sum() / n.sum(), *np.percentile(est, [2.5, 97.5])


def summarize(df, group_cols):
    rows, rng = [], np.random.default_rng(SEED)
    methods = [m for m in BASE if m in set(df.method)] + sorted(m for m in set(df.method) if m not in BASE)
    for keys, g in df.groupby(group_cols, observed=True):
        children = sorted(g.child_id.unique())
        idx = boot_idx(children, rng)
        keep = g[(g.method == "keep_z") & g.valid].set_index("key").abs_err
        n_tasks = g[g.method == "keep_z"].key.nunique()
        for m in methods:
            gm = g[(g.method == m) & g.valid & g.abs_err.notna()]
            if gm.empty:
                continue
            mae = ci(*child_stats(gm, "abs_err", children), idx)
            hit = ci(*child_stats(gm, "hit", children), idx)
            bias = ci(*child_stats(gm, "err", children), idx)
            r = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
            r.update(method=m, n_forecasts=len(gm), n_targets=n_tasks, n_children=gm.child_id.nunique(),
                     valid_rate=len(gm) / max(n_tasks, 1),
                     MAE=mae[0], MAE_lo=mae[1], MAE_hi=mae[2], hit=hit[0], hit_lo=hit[1], hit_hi=hit[2],
                     bias=bias[0], bias_lo=bias[1], bias_hi=bias[2])
            if m != "keep_z":   # paired difference vs keep_z on the same targets: negative = better than keep_z
                p = gm.set_index("key")[["child_id", "abs_err", "hit"]].join(keep.rename("k"), how="inner")
                p["d"], p["dh"] = p.abs_err - p.k, p.hit - (p.k <= HIT[g.measure.iloc[0]]).astype(float)
                d, dh = ci(*child_stats(p, "d", children), idx), ci(*child_stats(p, "dh", children), idx)
                r.update(diff_vs_keep=d[0], diff_lo=d[1], diff_hi=d[2],
                         hitdiff_vs_keep=dh[0], hitdiff_lo=dh[1], hitdiff_hi=dh[2],
                         verdict="better" if d[2] < 0 else ("worse" if d[1] > 0 else "no clear difference"))
            r["small_group"] = gm.child_id.nunique() < FLAG_CHILD
            rows.append(r)
    out = pd.DataFrame(rows)
    if "vol_bin" in out:
        out["_o"] = out.vol_bin.str.extract(r"^(\d+)")[0].astype(float)
        out = out.sort_values([c for c in group_cols if c != "vol_bin"] + ["_o"], kind="stable").drop(columns="_o")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test"); ap.add_argument("--dev", nargs="*"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    frames = {"test": frame("test", a.test), "dev": frame("dev", a.dev)}
    for split, df in frames.items():
        df = df.dropna(subset=["vol"]).copy()
        # 1) volatility trend, all ages pooled (plain 5-point bins, 20+ pooled)
        if split == "test":
            vschemes = {m: merged_edges(g) for m, g in df.groupby("measure")}
        df["vol_bin"] = ""
        for m, e in vschemes.items():
            s_ = df.measure == m
            df.loc[s_, "vol_bin"] = pd.cut(df.loc[s_, "vol"], e, right=False,
                                           labels=[bin_label(e[i], e[i+1]) for i in range(len(e)-1)]).astype(str)
        summarize(df, ["measure", "horizon", "vol_bin"]).to_csv(out / f"by_vol_{split}.csv", index=False)
        df["vol_bin5"] = pd.cut(df.vol, EDGES, right=False, labels=[bin_label(EDGES[i], EDGES[i+1]) for i in range(len(EDGES)-1)]).astype(str)
        summarize(df.drop(columns="vol_bin").rename(columns={"vol_bin5": "vol_bin"}), ["measure", "horizon", "vol_bin"]).to_csv(out / f"by_vol5_unmerged_{split}.csv", index=False)
        # 2) age band x volatility, bins merged per age band x measure (scheme fixed on test, reused on dev)
        if split == "test":
            schemes = {k: merged_edges(g) for k, g in df.groupby(["age_band", "measure"])}
        parts = []
        for (ab, m), g in df.groupby(["age_band", "measure"]):
            e = schemes.get((ab, m), EDGES)
            g = g.copy()
            g["vol_bin"] = pd.cut(g.vol, e, right=False, labels=[bin_label(e[i], e[i+1]) for i in range(len(e)-1)]).astype(str)
            parts.append(g)
        summarize(pd.concat(parts), ["age_band", "measure", "horizon", "vol_bin"]).to_csv(out / f"by_age_vol_{split}.csv", index=False)
        summarize(df, ["age_band", "measure", "horizon"]).to_csv(out / f"by_age_{split}.csv", index=False)
        df.to_csv(out / f"forecasts_{split}.csv.gz", index=False,
                  columns=["split", "method", "task_id", "child_id", "sex", "cutoff_months", "age_band", "measure", "horizon",
                           "true", "pred", "valid", "err", "abs_err", "hit", "vol", "vol_bin5"])
        n_drop = frames[split].vol.isna().sum()
        print(split, "rows", len(df), "dropped (no volatility)", n_drop)


if __name__ == "__main__":
    main()
