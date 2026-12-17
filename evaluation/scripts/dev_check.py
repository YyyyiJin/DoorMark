"""The second dev check for a strategy that passed the screen (evaluation_design.md, "How to read the screen").

A strategy goes to test only if, on the dev children outside the pilot, its all-task height error (keep_z filled in
for failed forecasts, pooled over both horizons) is no more than LIMIT_CM above keep_z's.

    python evaluation/scripts/dev_check.py --file evaluation/results/<run>/strat_pct_retry.jsonl --method strat_pct_retry
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "evaluation" / "scripts"), str(ROOT / "backend")]

import paper_results as P  # noqa: E402
from evaluation.task_sets import main_tasks, pilot_children  # noqa: E402

LIMIT_CM = 0.1


def check(file: Path, method: str, seed: int = 0) -> dict:
    pilot = set(pilot_children())
    tasks = [t for t in main_tasks("dev") if t.child_id not in pilot]
    kids = {t.child_id for t in tasks}
    with tempfile.TemporaryDirectory() as tmp:
        base = P.baseline_frame(tasks, Path(tmp) / "baselines.jsonl", "dev")
    a = P.M.load_predictions(file)
    a = a[(a.method == method) & a.child_id.isin(kids)]
    pt = P.M.per_target(pd.concat([base, a], ignore_index=True))
    keep, strat = pt[pt.method == "keep_z"].set_index("key"), pt[pt.method == method].set_index("key")
    out = {"method": method, "children": len(kids), "tasks": len(tasks),
           "tasks_answered": int(a.task_id.nunique()), "limit_cm": LIMIT_CM}
    for meas in ("height", "weight"):
        k = keep.index[keep.measure == meas]
        filled = strat.abs_err.reindex(k).fillna(keep.loc[k, "abs_err"])
        d = (filled - keep.loc[k, "abs_err"]).to_numpy()
        lo, hi = P.M.boot_mean_ci(d, keep.loc[k, "child_id"].to_numpy(), np.random.default_rng(seed))
        out[meas] = {"keep_z_mae": round(float(keep.loc[k, "abs_err"].mean()), 3), "mae_filled": round(float(filled.mean()), 3),
                     "diff": round(float(d.mean()), 3), "ci": [round(lo, 3), round(hi, 3)],
                     "missing": int(strat.abs_err.reindex(k).isna().sum()), "targets": int(len(k))}
    out["passed"] = out["tasks_answered"] == len(tasks) and out["height"]["diff"] <= LIMIT_CM
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="prediction file with the strategy's dev rows")
    ap.add_argument("--method", required=True, help="e.g. strat_pct_retry")
    ap.add_argument("--out", help="write the result here as JSON (default evaluation/results/gate/<method>_dev_check.json)")
    a = ap.parse_args(argv)
    res = check(Path(a.file), a.method)
    out = Path(a.out) if a.out else ROOT / "evaluation" / "results" / "gate" / f"{a.method.removeprefix('strat_')}_dev_check.json"
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    h = res["height"]
    print(f"{a.method} on {res['children']} dev children outside the pilot ({res['tasks_answered']}/{res['tasks']} tasks): "
          f"height {h['mae_filled']} vs keep_z {h['keep_z_mae']} cm, diff {h['diff']:+.3f} [{h['ci'][0]:+.3f}, "
          f"{h['ci'][1]:+.3f}], limit +{LIMIT_CM}: {'PASSED' if res['passed'] else 'FAILED'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
