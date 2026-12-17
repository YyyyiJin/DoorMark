"""Compute every number, table and figure used in the final report (paper/report.md).

Usage (from the repo root):
    python evaluation/scripts/paper_results.py                 # baselines only (no API key needed)
    python evaluation/scripts/paper_results.py --run final     # also read agent rows from evaluation/results/final/*.jsonl
    python evaluation/scripts/paper_results.py --split dev --run pilot_merged --out /tmp/paper_dry   # dry run, paper/ untouched

Baselines are deterministic and are re-run here on the full split. Agent results are never generated
here: they are read from the JSONL files the notebook writes, or that evaluation/scripts/merge_runs.py builds from
per-method and per-shard files (evaluation/results/<run>/main.jsonl, crossing.jsonl, noise.jsonl, shuffled.jsonl,
adult.jsonl, main_agent_log.jsonl). Methods named agent_* and strat_* are read; baselines and ridge_z are always
recomputed here. Each file is compared on its own children, and when the run has agent noise/shuffled files the
controls use the fixed 30-child subset from evaluation/task_sets.py (perturbed exactly as the run was). Missing agent
numbers come out as "TBD" so the report shows exactly what is still to be filled in.

Primary endpoints (fixed before the test run, see the Evaluation Design): MAE per measure pooled over both
horizons on paired valid values; H1 = agent_tier2 - agent_tier0, H2 = agent_tier2 - keep_z. numbers.json also
reports validity per forecast, per value, and the all-task MAE with keep_z filled in for failed forecasts.

Outputs:
    paper/figures/fig1_mae_by_method.png   Figure 1  (main comparison, the research question)
    paper/figures/fig2_paired_vs_keepz.png Figure 2  (paired differences vs keep_z, 95% CI)
    paper/figures/fig3_mae_by_age.png      Figure 3  (12-month error by cutoff age)
    paper/figures/fig4_controls.png        Figure 4  (negative control, noise, 24-month switch)
    paper/numbers.json                     every number quoted in the report
    paper/tables.md                        the report tables, ready to paste
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from growth import growth_ref as gr  # noqa: E402
from growth.baselines import BASELINES  # noqa: E402
from evaluation import metrics as M  # noqa: E402
from evaluation.runner import run_baselines  # noqa: E402
from evaluation.stat_baseline import METHOD as RIDGE, run_ridge  # noqa: E402
from evaluation.task_sets import control_tasks, main_tasks as split_main_tasks  # noqa: E402
from evaluation.tasks import add_noise, build_adult_tasks, build_tasks, shuffle_histories  # noqa: E402

SEED = 0
BASE = list(BASELINES)
EXTRA_BASE = [RIDGE]
AGENTS = ["agent_tier0", "agent_tier1", "agent_tier2", "agent_tier3"]
H2_TIER = "agent_tier2"   # named before the test run (lowest pilot height error among the tiers)
LABEL = {"keep_z": "keep-percentile", "keep_z_mean3": "mean-of-3 z", "z_trend": "z-trend", RIDGE: "ridge on z",
         "agent_tier0": "LLM, no tools", "agent_tier1": "LLM + z tools", "agent_tier2": "LLM + z + curves",
         "agent_tier3": "LLM + z + curves + flags"}
CONDS = [("height", 6), ("height", 12), ("weight", 6), ("weight", 12)]   # (measure, horizon) table columns
COLORS = {"keep_z": "#4C566A", "keep_z_mean3": "#A3ABB9", "z_trend": "#7B8494", RIDGE: "#2E8B57",
          "agent_tier0": "#E8A33D", "agent_tier1": "#3D8FD1", "agent_tier2": "#1F5FA0", "agent_tier3": "#0F3A66"}


def lab(m: str) -> str:
    return LABEL.get(m, m.replace("strat_", "strategy: "))


def col(m: str) -> str:
    return COLORS.get(m, "#8E44AD")


def is_model_method(m: str) -> bool:
    return m.startswith("agent") or m.startswith("strat_")


def tbd(x, fmt="{:.2f}"):
    return "TBD" if x is None or (isinstance(x, float) and np.isnan(x)) else fmt.format(x)


def baseline_frame(tasks, path: Path, split: str, ridge: bool = True) -> pd.DataFrame:
    if path.exists():
        path.unlink()
    run_baselines(tasks, path)
    if ridge:   # fitted on dev children; leave-one-child-out when the tasks are dev tasks
        run_ridge(split_main_tasks("dev"), tasks, path)
    return M.load_predictions(path)


def with_agents(base_df: pd.DataFrame, agent_path: Path | None) -> pd.DataFrame:
    if agent_path is None or not agent_path.exists():
        return base_df
    a = M.load_predictions(agent_path)
    a = a[a.method.map(is_model_method)]
    return pd.concat([base_df, a], ignore_index=True)


def pooled_paired(df: pd.DataFrame, a: str, b: str, seed: int = SEED) -> dict:
    """Primary endpoint: mean |err_a| - |err_b| per measure, pooled over horizons, paired valid values,
    95% CI by child bootstrap."""
    rng = np.random.default_rng(seed)
    pt = M.per_target(df)
    A, B = pt[pt.method == a].set_index("key"), pt[pt.method == b].set_index("key")
    out = {}
    for meas in ("height", "weight"):
        k = A.index[A.measure == meas].intersection(B.index[B.measure == meas])
        if not len(k):
            out[meas] = None
            continue
        d = (A.loc[k, "abs_err"] - B.loc[k, "abs_err"]).to_numpy()
        lo, hi = M.boot_mean_ci(d, A.loc[k, "child_id"].to_numpy(), rng)
        out[meas] = {"mean_diff": float(d.mean()), "CI_low": lo, "CI_high": hi, "n_targets": int(len(k)),
                     "n_children": int(A.loc[k, "child_id"].nunique())}
    return out


def validity(df: pd.DataFrame, m: str) -> dict:
    """Validity per forecast and per value, and the all-task MAE with keep_z filled in for failed forecasts."""
    d = df[df.method == m]
    per_forecast = d.groupby(["rep", "task_id"]).valid.all()
    keep = df[df.method == "keep_z"].set_index("key").abs_err
    filled = d.assign(abs_err=np.where(d.valid, d.abs_err, d.key.map(keep)))
    return {"forecasts": int(len(per_forecast)), "valid_forecasts": float(per_forecast.mean()),
            "values": int(len(d)), "valid_values": float(d.valid.mean()),
            "mae_keep_z_fallback": {meas: float(g.abs_err.mean()) for meas, g in filled.groupby("measure")}}


def write_app_summary(path: Path, args, run_dir: Path | None, tasks, summary, paired, cls) -> None:
    """The app's Accuracy page data (same format the notebook writes): the main split's summary, every method's
    paired comparison with keep_z, and the category accuracy, on exactly the report's numbers."""
    model = None
    cfg = run_dir / "run_config.json" if run_dir else None
    if cfg and cfg.exists():
        c = json.loads(cfg.read_text(encoding="utf-8"))
        model = c.get("model") + (f" (ID {c['model_digest']})" if c.get("model_digest") else "") if c.get("model") else None
    clean = lambda t: t.replace({np.nan: None}).to_dict(orient="records")
    export = {"run": args.run or "baselines", "split": args.split, "n_children": len({t.child_id for t in tasks}),
              "n_tasks": len(tasks), "reps": 1, "model": model, "source": "evaluation/scripts/paper_results.py",
              "summary": clean(summary), "paired": clean(paired), "classification": clean(cls)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(export, indent=1, default=float) + "\n", encoding="utf-8")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--run", default=None, help="evaluation/results/<run> folder with the notebook's agent JSONL files")
    ap.add_argument("--out", default=None, help="write tables, numbers and figures here instead of paper/")
    ap.add_argument("--app-summary", default=None,
                    help="also write the app's Accuracy page data here (normally evaluation/results/latest_summary.json)")
    args = ap.parse_args()

    out = Path(args.out) if args.out else ROOT / "paper"
    fig_dir = out / "figures"
    work = out / "_work"
    for d in (fig_dir, work):
        d.mkdir(parents=True, exist_ok=True)
    run_dir = ROOT / "evaluation" / "results" / args.run if args.run else None

    def agent_file(name: str) -> Path | None:
        return run_dir / name if run_dir else None

    all_tasks = build_tasks(include_crossing=True)
    split_tasks = [t for t in all_tasks if t.split == args.split]
    main_tasks = [t for t in split_tasks if not t.crosses_24m]
    cross_tasks = [t for t in split_tasks if t.crosses_24m]

    # An agent file may cover a subset of children (a pilot, a control subset). Each file's baselines are
    # restricted to that file's own children, so every comparison is on identical targets.
    def file_kids(name: str):
        f = agent_file(name)
        return set(M.load_predictions(f).child_id) if f and f.exists() else None

    def same_children(tasks, name: str):
        kids = file_kids(name)
        return tasks if kids is None else [t for t in tasks if t.child_id in kids]

    def frame(tasks, name: str, ridge: bool = True) -> pd.DataFrame:
        """Baselines on these tasks, plus the agent rows from evaluation/results/<run>/<name> if there are any."""
        return with_agents(baseline_frame(tasks, work / name, args.split, ridge), agent_file(name))

    def control_frame(kind: str, name: str) -> pd.DataFrame:
        f = agent_file(name)
        if f and f.exists():   # agent controls ran on the fixed subset, perturbed once before sharding
            return frame(same_children(control_tasks(kind, args.split), name), name)
        perturbed = (add_noise(main_tasks, 1.0, 0.3, seed=1) if kind == "noise" else shuffle_histories(main_tasks, seed=2))
        return frame(perturbed, name)

    main_tasks, cross_tasks = same_children(main_tasks, "main.jsonl"), same_children(cross_tasks, "crossing.jsonl")
    df = frame(main_tasks, "main.jsonl")
    dfx = frame(cross_tasks, "crossing.jsonl")
    dfn = control_frame("noise", "noise.jsonl")
    dfs = control_frame("shuffled", "shuffled.jsonl")

    # supplementary: adult height at 18 y (height only; reported separately from the main result)
    adult_tasks = same_children([t for t in build_adult_tasks() if t.split == args.split], "adult.jsonl")
    dfa = frame(adult_tasks, "adult.jsonl", ridge=False)   # ridge_z is fitted for 6-12 month horizons only
    dfa = dfa[dfa.measure == "height"].assign(horizon=0)
    sa = M.summary_table(dfa, seed=SEED)
    pa = pd.concat([M.paired_compare(dfa, m, "keep_z", seed=SEED) for m in sorted(set(dfa.method)) if m != "keep_z"],
                   ignore_index=True)
    va = dfa[dfa.valid]
    adult_by_cut = (va.assign(cutoff_y=va.cutoff_months / 12).groupby(["method", "cutoff_y"]).abs_err.mean()
                    .unstack(0).round(2))

    STRATS = sorted(m for m in set(df.method) if m.startswith("strat_"))
    present = [m for m in BASE + EXTRA_BASE + AGENTS + STRATS if m in set(df.method)]
    summary = M.summary_table(df[df.method.isin(present)], seed=SEED)
    pairs = [(m, "keep_z") for m in present if m != "keep_z"]
    for a, b in [("agent_tier1", "agent_tier0"), ("agent_tier2", "agent_tier1"), ("agent_tier2", "agent_tier0"),
                 ("agent_tier3", "agent_tier2")] + [(s, H2_TIER) for s in STRATS]:
        if a in present and b in present:
            pairs.append((a, b))
    paired = pd.concat([M.paired_compare(df, a, b, seed=SEED) for a, b in pairs], ignore_index=True)
    cls = M.classification_table(df)
    if args.app_summary:
        write_app_summary(Path(args.app_summary), args, run_dir, main_tasks, summary,
                          paired[paired.b == "keep_z"], cls)
    sx = M.summary_table(dfx, seed=SEED)
    sn = M.summary_table(dfn, seed=SEED)
    ss = M.summary_table(dfs, seed=SEED)
    # own history on the control subset, so each control is compared with the same children
    so = M.summary_table(df[df.child_id.isin(set(dfn.child_id))], seed=SEED)

    # ---------- positive control: tools reproduce published medians ----------
    pos = {
        "who_boys_length_12m_median_z": round(gr.compute_zscore("male", 12, "height", 75.7488)["z"], 4),
        "who_boys_length_12m_p97_cm": round(gr.value_from_zscore("male", 12, "height", gr.percentile_to_z(97))["value"], 2),
        "p97_to_z": round(gr.percentile_to_z(97), 4),
        "roundtrip_max_abs_err": float(max(
            abs(gr.compute_zscore(s, a, m, gr.value_from_zscore(s, a, m, z)["value"])["z"] - z)
            for s in ("male", "female") for a in (3, 18, 30, 100, 180) for m in ("height", "weight") for z in (-2, 0, 1.5))),
    }

    # ---------- numbers.json ----------
    def srow(table, method, measure, h):
        r = table[(table.method == method) & (table.measure == measure) & (table.horizon_m == h)]
        return r.iloc[0].to_dict() if len(r) else None

    def prow(a, b, measure, h):
        r = paired[(paired.a == a) & (paired.b == b) & (paired.measure == measure) & (paired.horizon_m == h)]
        return r.iloc[0] if len(r) else None

    numbers = {
        "split": args.split, "agent_run": args.run,
        "n_children": int(df.child_id.nunique()), "n_tasks_main": len(main_tasks),
        "n_targets_main": int(df[df.method == "keep_z"].key.nunique()),
        "n_tasks_crossing": len(cross_tasks),
        "n_children_total": len({t.child_id for t in all_tasks}),
        "n_tasks_total": len(all_tasks),
        "positive_control": pos,
        "summary": summary.to_dict("records"), "paired": paired.to_dict("records"),
        "classification": cls.to_dict("records"),
        "crossing": sx.to_dict("records"), "noise": sn.to_dict("records"), "shuffled": ss.to_dict("records"),
        "own": so.to_dict("records"),
        "primary": {"H1 agent_tier2 - agent_tier0": pooled_paired(df, "agent_tier2", "agent_tier0")
                    if {"agent_tier2", "agent_tier0"} <= set(present) else None,
                    f"H2 {H2_TIER} - keep_z": pooled_paired(df, H2_TIER, "keep_z") if H2_TIER in present else None,
                    "note": "MAE per measure pooled over both horizons, paired valid values, child bootstrap 95% CI"},
        "validity": {m: validity(df, m) for m in present if is_model_method(m)},
        "n_children_by_file": {"main": int(df.child_id.nunique()), "crossing": int(dfx.child_id.nunique()),
                               "noise": int(dfn.child_id.nunique()), "shuffled": int(dfs.child_id.nunique())},
    }
    numbers["adult"] = {"n_children": int(dfa.child_id.nunique()), "n_tasks": len(adult_tasks),
                        "summary": sa.to_dict("records"), "paired_vs_keep_z": pa.to_dict("records"),
                        "mae_by_cutoff": adult_by_cut.reset_index().to_dict("records")}
    if run_dir and (run_dir / "main_agent_log.jsonl").exists():
        numbers["tool_usage"] = M.tool_usage(run_dir / "main_agent_log.jsonl").to_dict("records")
        numbers["rep_spread"] = M.rep_spread(df[df.method.map(is_model_method)]).to_dict("records")
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float), encoding="utf-8")

    # ---------- tables.md ----------
    def prim(name):
        p = numbers["primary"].get(name)
        if not p:
            return "TBD | TBD"
        return " | ".join("TBD" if p[m] is None else f"{p[m]['mean_diff']:+.2f} [{p[m]['CI_low']:+.2f}, {p[m]['CI_high']:+.2f}]"
                          for m in ("height", "weight"))

    lines = ["<!-- generated by evaluation/scripts/paper_results.py; do not edit by hand -->", "",
             "**Primary endpoints** (fixed before the test run): MAE difference pooled over both horizons, paired "
             "valid values, 95% CI by child bootstrap; negative = first method more accurate.", "",
             "| Contrast | Height (cm) | Weight (kg) |", "|---|---|---|",
             f"| H1: {lab('agent_tier2')} - {lab('agent_tier0')} | {prim('H1 agent_tier2 - agent_tier0')} |",
             f"| H2: {lab(H2_TIER)} - {lab('keep_z')} | {prim(f'H2 {H2_TIER} - keep_z')} |", "",
             f"**Table 1.** MAE with 95% CI (bootstrap over children) on the {'held-out test' if args.split == 'test' else args.split} split.", "",
             "| Method | Height 6 m (cm) | Height 12 m (cm) | Weight 6 m (kg) | Weight 12 m (kg) | Invalid |",
             "|---|---|---|---|---|---|"]
    for m in BASE + EXTRA_BASE + AGENTS + STRATS:
        cells = []
        inval = None
        for meas, h in CONDS:
            r = srow(summary, m, meas, h)
            if r is None:
                cells.append("TBD")
            else:
                cells.append(f"{r['MAE']:.2f} [{r['MAE_CI_low']:.2f}, {r['MAE_CI_high']:.2f}]")
                inval = max(inval or 0.0, r["invalid_rate"])
        lines.append(f"| {lab(m)} (`{m}`) | " + " | ".join(cells) + f" | {tbd(inval, '{:.1%}')} |")
    lines += ["", "**Table 2.** Paired difference in absolute error, A minus B, on identical targets "
              "(negative = A more accurate). 95% CI by child bootstrap.", "",
              "| A vs B | Height 6 m | Height 12 m | Weight 6 m | Weight 12 m |", "|---|---|---|---|---|"]
    want_pairs = [(m, "keep_z") for m in ["keep_z_mean3", "z_trend"] + EXTRA_BASE + AGENTS + STRATS] + \
                 [("agent_tier1", "agent_tier0"), ("agent_tier2", "agent_tier1"), ("agent_tier3", "agent_tier2")] + \
                 [(s, H2_TIER) for s in STRATS]
    for a, b in want_pairs:
        cells = []
        for meas, h in CONDS:
            r = prow(a, b, meas, h)
            cells.append("TBD" if r is None else f"{r.mean_diff:+.2f} [{r.CI_low:+.2f}, {r.CI_high:+.2f}]")
        lines.append(f"| {lab(a)} vs {lab(b)} | " + " | ".join(cells) + " |")
    lines += ["", "**Table 3.** Controls: 12-month MAE under each condition (height cm / weight kg). Own, noisy and other-child "
              f"histories: the fixed {int(dfn.child_id.nunique())}-child control subset, all methods on the same children; "
              "crossing: the 100 tasks whose targets cross 24 months.", "",
              "| Method | Own history | Noisy history | Other child's history | Crossing 24 m: 6-month height bias |",
              "|---|---|---|---|---|"]
    for m in ["keep_z", "z_trend", RIDGE, H2_TIER]:
        def two(t):
            a, b = srow(t, m, "height", 12), srow(t, m, "weight", 12)
            return "TBD" if a is None or b is None else f"{a['MAE']:.2f} / {b['MAE']:.2f}"
        xb = srow(sx, m, "height", 6)  # crossing tasks only have the 6-month horizon (yearly visits 2-8 y)
        lines.append(f"| {lab(m)} | {two(so)} | {two(sn)} | {two(ss)} | "
                     f"{'TBD' if xb is None else f'{xb['bias']:+.2f} cm (MAE {xb['MAE']:.2f})'} |")
    lines += ["", f"**Table 4.** Supplementary: height at 18 years, all cutoffs 2-14 y pooled "
              f"({numbers['adult']['n_children']} children, {len(adult_tasks)} tasks). MAE and paired difference vs "
              "keep-percentile, 95% CI by child bootstrap."
              + ("" if any(is_model_method(m) for m in set(sa.method)) else " Baselines only: the agent was not run on this task set."),
              "",
              "| Method | MAE (cm) | Bias (cm) | vs keep-percentile (cm) |", "|---|---|---|---|"]
    for m in ["keep_z", "keep_z_mean3", "z_trend", "agent_tier0", "agent_tier2"]:
        if is_model_method(m) and m not in set(sa.method):
            continue   # the agent was not run on this supplementary task set: leave the row out, not TBD
        r = sa[sa.method == m]
        q = pa[pa.a == m] if len(pa) else pa
        mae = "TBD" if r.empty else f"{r.iloc[0].MAE:.2f} [{r.iloc[0].MAE_CI_low:.2f}, {r.iloc[0].MAE_CI_high:.2f}]"
        bias = "TBD" if r.empty else f"{r.iloc[0].bias:+.2f}"
        diff = "(baseline)" if m == "keep_z" else ("TBD" if q.empty else
               f"{q.iloc[0].mean_diff:+.2f} [{q.iloc[0].CI_low:+.2f}, {q.iloc[0].CI_high:+.2f}]")
        lines.append(f"| {lab(m)} | {mae} | {bias} | {diff} |")
    (out / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- figures ----------
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    methods = BASE + EXTRA_BASE + AGENTS + STRATS

    # Figure 1: MAE by method
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, meas, unit in zip(axes, ["height", "weight"], ["cm", "kg"]):
        x = np.arange(len(methods))
        for j, (h, alpha) in enumerate([(6, 0.55), (12, 1.0)]):
            vals, lo, hi = [], [], []
            for m in methods:
                r = srow(summary, m, meas, h)
                vals.append(np.nan if r is None else r["MAE"])
                lo.append(0 if r is None else r["MAE"] - r["MAE_CI_low"])
                hi.append(0 if r is None else r["MAE_CI_high"] - r["MAE"])
            ax.bar(x + (j - 0.5) * 0.38, vals, 0.38, yerr=[lo, hi], capsize=2, alpha=alpha,
                   color=[col(m) for m in methods], label=f"{h}-month", edgecolor="white")
            for xi, v in zip(x, vals):
                if np.isnan(v):
                    ax.text(xi + (j - 0.5) * 0.38, 0.05, "TBD", rotation=90, ha="center", va="bottom", fontsize=7, color="#999")
        ax.set_xticks(x, [lab(m) for m in methods], rotation=35, ha="right")
        ax.set_ylabel(f"MAE ({unit})")
        ax.set_title(f"{meas.capitalize()} (light = 6 m, dark = 12 m)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_mae_by_method.png", dpi=200)
    plt.close(fig)

    # Figure 2: paired differences vs keep_z
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    comps = ["keep_z_mean3", "z_trend"] + EXTRA_BASE + AGENTS + STRATS
    for i, m in enumerate(comps):
        for j, (meas, h) in enumerate(CONDS):
            y = i + (j - 1.5) * 0.18
            r = prow(m, "keep_z", meas, h)
            mk = "o" if meas == "height" else "s"
            fc = col(m) if h == 12 else "white"
            if r is None:
                if j == 0:
                    ax.text(0.01, i, "TBD (agent not run yet)", fontsize=7, color="#999", va="center")
                continue
            ax.errorbar(r.mean_diff, y, xerr=[[r.mean_diff - r.CI_low], [r.CI_high - r.mean_diff]], fmt=mk,
                        color=col(m), mfc=fc, ms=4, capsize=2, lw=1)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_yticks(range(len(comps)), [lab(m) for m in comps])
    ax.invert_yaxis()
    ax.set_xlabel("|error| minus keep-percentile |error|  (cm or kg; < 0 = better than baseline)")
    ax.set_title("Paired difference vs keep-percentile (circle = height, square = weight; open = 6 m, filled = 12 m)", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_paired_vs_keepz.png", dpi=200)
    plt.close(fig)

    # Figure 3: 12-month MAE by cutoff age
    pt = M.per_target(df)
    cut = df.drop_duplicates("key").set_index("key")["cutoff_months"]
    pt["cutoff_y"] = pt["key"].map(cut) / 12
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, meas, unit in zip(axes, ["height", "weight"], ["cm", "kg"]):
        d = pt[(pt.measure == meas) & (pt.horizon == 12)].groupby(["cutoff_y", "method"]).abs_err.mean().unstack()
        for m in methods:
            if m in d:
                ax.plot(d.index, d[m], marker="o", ms=3, color=col(m), label=lab(m))
        ax.set_xlabel("age at cutoff (years)")
        ax.set_ylabel(f"12-month MAE ({unit})")
        ax.set_title(meas.capitalize())
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_mae_by_age.png", dpi=200)
    plt.close(fig)

    # Figure 4: controls (12-month height MAE)
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    cond_tables = [("own history", so), ("noisy history", sn), ("other child's history", ss)]
    show = ["keep_z", "z_trend", RIDGE, H2_TIER]
    x = np.arange(len(show))
    for j, (name, t) in enumerate(cond_tables):
        vals = []
        for m in show:
            r = srow(t, m, "height", 12)
            vals.append(np.nan if r is None else r["MAE"])
        ax.bar(x + (j - 1) * 0.27, vals, 0.27, label=name, color=["#4C566A", "#E8A33D", "#C8553D"][j])
        for xi, v in zip(x, vals):
            if np.isnan(v):
                ax.text(xi + (j - 1) * 0.27, 0.1, "TBD", rotation=90, fontsize=7, ha="center", color="#999")
    ax.set_xticks(x, [lab(m) for m in show])
    ax.set_ylabel("12-month height MAE (cm)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_controls.png", dpi=200)
    plt.close(fig)

    print((out / "tables.md").read_text(encoding="utf-8"))
    print("positive control:", pos)
    print("adult MAE by cutoff:\n", adult_by_cut)
    print(f"{numbers['n_children']} children, {numbers['n_tasks_main']} main tasks, "
          f"{numbers['n_targets_main']} targets, {numbers['n_tasks_crossing']} crossing tasks")


if __name__ == "__main__":
    main()
