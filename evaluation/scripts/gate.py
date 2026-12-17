"""Validation gate: a changed AI method must not be worse than the method it replaces, on the 24-task dev screen.

    python evaluation/scripts/gate.py --method pct_retry --baseline evaluation/results/gate/pct.json            # run the screen, then check
    python evaluation/scripts/gate.py --method pct_retry --baseline evaluation/results/gate/pct.json --no-run   # check saved results only
    python evaluation/scripts/gate.py --method pct --write-baseline evaluation/results/gate/pct.json --no-run   # store the accepted numbers

Runs evaluation/scripts/run_strategies.py on --tasks screen (dev only, so the gate never touches the test set; about 40 minutes
for one method on one Mac) into evaluation/results/<run>/, then checks:

  valid answers   at most MAX_INVALID of the 24 forecasts invalid
  big moves       at most BIG_SHARE of the paired valid values more than 0.5 z away from the keep_z forecast
  error           height and weight MAE on paired valid values not worse than the baseline by more than MAE_SLACK
  all-task error  height and weight MAE with keep_z filled in for failed forecasts (what a parent would see), not
                  worse than the baseline's by more than MAE_SLACK
  speed           median seconds per forecast at most SPEED_FACTOR times the baseline's

The run must cover all 24 tasks before it is scored. It prints a table to paste into the pull request and exits 1 if a
check fails. The baseline file holds numbers only (no data) and is committed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from evaluation.runner import score_rows  # noqa: E402
from evaluation.task_sets import task_set  # noqa: E402
from growth.baselines import baseline_forecast  # noqa: E402

TASKS = "screen"
MAX_INVALID, BIG_Z, BIG_SHARE, MAE_SLACK, SPEED_FACTOR = 1, 0.5, 0.10, 0.2, 2.0
MEASURES = ("height", "weight")


def method_name(method: str) -> str:
    return f"agent_{method}" if method.startswith("tier") else f"strat_{method}"


def keep_rows(tasks) -> dict[tuple, dict]:
    return {(r["task_id"], r["target_age_months"], r["measure"]): r for t in tasks
            for r in score_rows(t, "keep_z", 0, baseline_forecast("keep_z", t.sex, t.history, t.target_ages))}


def read(run_dir: Path, name: str) -> tuple[list[dict], list[dict]]:
    def lines(p: Path) -> list[dict]:
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []
    rows = [r for f in sorted(run_dir.glob(f"{name}*.jsonl")) if not f.name.endswith("_agent_log.jsonl")
            for r in lines(f) if r["method"] == name]
    logs = [r for f in sorted(run_dir.glob(f"{name}*_agent_log.jsonl")) for r in lines(f)
            if r["method"] == name and not r.get("infra_error")]
    return rows, logs


def numbers(rows: list[dict], logs: list[dict], keep: dict[tuple, dict], task_ids: set[str]) -> dict:
    """The gate's measures for one method on the screen tasks."""
    rows = [r for r in rows if r["task_id"] in task_ids and r.get("rep", 0) == 0]
    tasks_done = {r["task_id"] for r in rows}
    invalid_tasks = {r["task_id"] for r in rows if not r.get("valid")}
    out = {"tasks": len(tasks_done), "of": len(task_ids), "invalid_forecasts": len(invalid_tasks),
           "values": len(rows), "valid_values": sum(bool(r.get("valid")) for r in rows)}
    big = []
    for m in MEASURES:
        paired, filled = [], []
        for r in rows:
            if r["measure"] != m:
                continue
            k = keep[(r["task_id"], r["target_age_months"], m)]
            ok = r.get("valid") and r.get("pred") is not None
            filled.append(abs(r["true"] - (r["pred"] if ok else k["pred"])))
            if ok:
                paired.append(abs(r["true"] - r["pred"]))
                if r.get("pred_z") is not None and k.get("pred_z") is not None:
                    big.append(abs(r["pred_z"] - k["pred_z"]) > BIG_Z)
        out[f"{m}_mae"] = round(float(np.mean(paired)), 4) if paired else None
        out[f"{m}_mae_filled"] = round(float(np.mean(filled)), 4) if filled else None
    out["big_move_share"] = round(float(np.mean(big)), 4) if big else None
    secs = [r.get("seconds") or 0 for r in logs if r["task_id"] in task_ids]
    out["median_seconds"] = round(float(np.median(secs)), 1) if secs else None
    return out


def checks(new: dict, base: dict) -> list[tuple[str, str, str, bool]]:
    """(check, value, limit, passed) rows."""
    res = [("coverage", f"{new['tasks']}/{new['of']} tasks", f"{new['of']}/{new['of']}", new["tasks"] == new["of"])]
    if not res[0][3]:   # an incomplete run is not scored: its errors are not comparable with the baseline's
        return res + [("other checks", "not scored", "run must cover every task first", False)]
    res += [("valid answers", f"{new['invalid_forecasts']} invalid", f"<= {MAX_INVALID}", new["invalid_forecasts"] <= MAX_INVALID)]
    bs = new["big_move_share"]
    res.append(("big moves (> 0.5 z off keep_z)", "-" if bs is None else f"{100 * bs:.1f}%", f"<= {100 * BIG_SHARE:.0f}%",
                bs is not None and bs <= BIG_SHARE))
    for m, unit in (("height", "cm"), ("weight", "kg")):
        for key, label in ((f"{m}_mae", f"{m} MAE, paired valid"), (f"{m}_mae_filled", f"{m} MAE, keep_z filled in")):
            v, b = new[key], base.get(key)
            limit = "-" if b is None else f"<= {b + MAE_SLACK:.2f} {unit} (baseline {b:.2f})"
            res.append((label, "-" if v is None else f"{v:.2f} {unit}", limit, v is not None and (b is None or v <= b + MAE_SLACK)))
    v, b = new["median_seconds"], base.get("median_seconds")
    res.append(("median seconds per forecast", "-" if v is None else f"{v:.0f} s",
                "-" if not b else f"<= {SPEED_FACTOR * b:.0f} s (baseline {b:.0f} s)",
                v is not None and (not b or v <= SPEED_FACTOR * b)))
    return res


def table(rows: list[tuple[str, str, str, bool]], method: str) -> str:
    lines = [f"**Validation gate: `{method}` on the {TASKS} set (dev)**", "", "| Check | Value | Limit | Result |",
             "|---|---|---|---|"]
    lines += [f"| {c} | {v} | {lim} | {'pass' if ok else '**FAIL**'} |" for c, v, lim, ok in rows]
    lines.append("")
    lines.append(f"Gate: **{'PASSED' if all(r[3] for r in rows) else 'FAILED'}**")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, help="tier0-3 or a strategy name (as in run_strategies.py)")
    ap.add_argument("--run", default="gate", help="evaluation/results/<run>/ for the screen results")
    ap.add_argument("--baseline", help="numbers of the method being replaced (evaluation/results/gate/<name>.json)")
    ap.add_argument("--write-baseline", help="store this method's numbers here instead of checking")
    ap.add_argument("--no-run", action="store_true", help="score saved results; do not call the model")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    if not (a.baseline or a.write_baseline):
        ap.error("give --baseline to check, or --write-baseline to store numbers")
    if not a.no_run:
        subprocess.run([sys.executable, str(ROOT / "evaluation" / "scripts" / "run_strategies.py"), "--method", a.method, "--tasks", TASKS,
                        "--run", a.run, "--workers", str(a.workers)], check=True)
    tasks = task_set(TASKS)
    name = method_name(a.method)
    run_dir = Path(a.run) if Path(a.run).is_dir() else ROOT / "evaluation" / "results" / a.run
    new = numbers(*read(run_dir, name), keep_rows(tasks), {t.task_id for t in tasks})
    if a.write_baseline:
        if new["tasks"] != new["of"]:
            raise SystemExit(f"{name} covers {new['tasks']} of {new['of']} screen tasks; finish the run first")
        p = Path(a.write_baseline)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"method": name, "tasks": TASKS, **new}, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {p}: {json.dumps(new)}")
        return 0
    rows = checks(new, json.loads(Path(a.baseline).read_text(encoding="utf-8")))
    print(table(rows, name))
    return 0 if all(r[3] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
