"""Compare every method found in one or more results folders on one task set, against keep_z.

    python evaluation/scripts/screen_report.py --runs strategies ollama_qwen3_pilot --tasks screen

Reads evaluation/results/<run>/*.jsonl (agent and strategy rows; baselines and ridge_z are recomputed here so every method is
compared on exactly the same tasks), and prints one row per method:
  coverage     tasks answered out of the set (a method is only comparable when this is complete)
  valid        share of scored values with a valid answer
  MAE          mean absolute error, height (cm) and weight (kg)
  vs keep_z    paired mean difference (method - keep_z) with a 95% child-level bootstrap interval
               (1,000 resamples, seed 0); negative = better than keep_z
  big moves    share of values more than 0.5 z away from the keep_z forecast (the pilot's main error source)
  verdict      worse / better / tie vs keep_z: worse if either interval lies above 0, better if one lies below 0
               and the other does not lie above 0
  s/forecast   mean seconds per forecast, from the agent logs
Writes the same table to evaluation/results/<first run>/report_<tasks>.md and .csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from evaluation import metrics as M  # noqa: E402
from evaluation.runner import score_rows  # noqa: E402
from evaluation.stat_baseline import METHOD as RIDGE, run_ridge  # noqa: E402
from evaluation.task_sets import TASK_SETS, main_tasks, task_set  # noqa: E402
from growth.baselines import BASELINES, baseline_forecast  # noqa: E402

BIG_MOVE_Z = 0.5
KEY = ["method", "rep", "task_id", "target_age_months", "measure"]


def run_dir(r: str) -> Path:
    p = Path(r)
    return p if p.is_dir() else ROOT / "evaluation" / "results" / r


def load(runs: list[str], task_ids: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, logs = [], []
    for r in runs:
        for f in sorted(run_dir(r).glob("*.jsonl")):
            target = logs if f.name.endswith("_agent_log.jsonl") else rows
            with open(f, encoding="utf-8") as fh:
                target += [json.loads(line) for line in fh if line.strip()]
    df = pd.DataFrame(rows)
    if len(df):
        df = df[df.task_id.isin(task_ids) & ~df.method.isin([*BASELINES, RIDGE])].drop_duplicates(KEY)
    lg = pd.DataFrame(logs)
    if len(lg):
        lg = lg[lg.task_id.isin(task_ids) & ~lg.get("infra_error", False).astype(bool)]
        lg = lg.drop_duplicates(["method", "rep", "task_id"], keep="last")
    return df, lg


def boot_ci(d: pd.Series, kids: pd.Series, seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean of `d`, resampling children (the evaluation's bootstrap, metrics.boot_mean_ci)."""
    return M.boot_mean_ci(d.to_numpy(), kids.to_numpy(), np.random.default_rng(seed))


def report(runs: list[str], set_name: str) -> pd.DataFrame:
    tasks = task_set(set_name)
    ids = {t.task_id for t in tasks}
    df, lg = load(runs, ids)
    extra = run_ridge(main_tasks("dev"), tasks)
    for m in BASELINES:
        for t in tasks:
            extra += score_rows(t, m, 0, baseline_forecast(m, t.sex, t.history, t.target_ages))
    df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    df["ae"] = (df.pred - df.true).abs()
    ref = df[df.method == "keep_z"].set_index(["task_id", "target_age_months", "measure"])
    out = []
    order = [*BASELINES, RIDGE] + sorted(set(df.method) - {*BASELINES, RIDGE})
    for m in order:
        d = df[df.method == m]
        if d.rep.nunique() > 1:            # several reps: average the error per value first
            d = d.groupby(["task_id", "child_id", "target_age_months", "measure"], as_index=False).agg(
                valid=("valid", "mean"), ae=("ae", "mean"), pred_z=("pred_z", "mean"))
        row = {"method": m, "coverage": f"{d.task_id.nunique()}/{len(ids)}", "valid": round(float(d.valid.mean()), 3)}
        j = d.join(ref[["ae", "pred_z"]], on=["task_id", "target_age_months", "measure"], rsuffix="_k")
        j = j[j.ae.notna() & j.ae_k.notna()]
        verdict = []
        for meas, unit in (("height", "cm"), ("weight", "kg")):
            s = j[j.measure == meas]
            row[f"MAE {meas} ({unit})"] = round(float(s.ae.mean()), 2) if len(s) else None
            if m == "keep_z" or not len(s):
                continue
            diff = s.ae - s.ae_k
            lo, hi = boot_ci(diff, s.child_id)
            row[f"vs keep_z {meas}"] = f"{diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"
            verdict.append("worse" if lo > 0 else "better" if hi < 0 else "tie")
        row["big moves"] = f"{((j.pred_z - j.pred_z_k).abs() > BIG_MOVE_Z).mean():.0%}" if m != "keep_z" else "-"
        row["verdict"] = ("worse" if "worse" in verdict else "better" if "better" in verdict else "tie") if verdict else "-"
        if len(lg) and m in set(lg.method):
            l = lg[lg.method == m]
            row["s/forecast"] = round(float(l.seconds.mean()), 0)
        out.append(row)
    cols = ["method", "coverage", "valid", "MAE height (cm)", "vs keep_z height", "MAE weight (kg)", "vs keep_z weight",
            "big moves", "verdict", "s/forecast"]
    t = pd.DataFrame(out)
    return t[[c for c in cols if c in t.columns]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["strategies"], help="results folders (names under evaluation/results/)")
    ap.add_argument("--tasks", default="screen", choices=TASK_SETS)
    a = ap.parse_args(argv)
    t = report(a.runs, a.tasks)
    try:
        md = t.fillna("").to_markdown(index=False)
    except ImportError:   # the optional tabulate package is not installed: plain text
        md = t.fillna("").to_string(index=False)
    print(f"Task set: {a.tasks}\n\n{md}")
    base = run_dir(a.runs[0])
    base.mkdir(parents=True, exist_ok=True)
    t.to_csv(base / f"report_{a.tasks}.csv", index=False)
    (base / f"report_{a.tasks}.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
