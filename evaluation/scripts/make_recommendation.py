"""Write evaluation/results/recommendation.json: the method the app recommends, its error ranges and its ridge weights.

    python evaluation/scripts/make_recommendation.py                         # candidates keep_z and ridge_z (no model needed)
    python evaluation/scripts/make_recommendation.py --run qwen3-8b_final --strategy strat_pct   # also an AI method, read from
                                                                  # evaluation/results/<run>/ (dev rows in dev.jsonl, test rows in main.jsonl)

The method is chosen on dev only (evaluation/recommend.py, rule fixed before the test run), within each age band
(--one-method: one method for all ages, as originally frozen), and the choice with its dev numbers is saved to
evaluation/results/selection.json first. Ranges come from each band's chosen method's test errors. keep_z and
ridge_z are deterministic, so their dev and test rows are recomputed here; an AI method's rows are read from its run.
On top of the age bands the file holds the swing rule (z_trend for the height of 10-18 year olds whose height
percentile moved by 10+ points in the last 12 months; chosen on test, post hoc; --no-swing-rule leaves it out).
The app reads only the output file; changing the recommendation means re-running this script, never editing app code.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from evaluation import recommend as R  # noqa: E402
from evaluation import stat_baseline as SB  # noqa: E402
from evaluation.runner import score_rows  # noqa: E402
from evaluation.task_sets import main_tasks  # noqa: E402
from growth.baselines import baseline_forecast  # noqa: E402


def keep_rows(tasks):
    return baseline_rows(tasks, "keep_z")


def read_rows(path: Path, method: str) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found (needed for {method})")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r["method"] == method and r.get("rep", 0) == 0]
    if not rows:
        raise SystemExit(f"no {method} rows in {path}")
    return rows


def baseline_rows(tasks, method):
    return [r for t in tasks for r in score_rows(t, method, 0, baseline_forecast(method, t.sex, t.history, t.target_ages))]


def swing_rule(dev, test, dev_rows, test_rows_of) -> dict:
    """The swing rule (evaluation/recommend.py SWING_RULE) with its numbers: height MAE of z_trend, keep_z and ridge_z
    on the children it covers, in dev and test, and the range from z_trend's test errors on those children. The rule
    was chosen after seeing the test results (subgroup analysis), so it is stored as post hoc."""
    rule = R.SWING_RULE

    def covered(tasks):
        return {t.task_id for t in tasks if R.swing_rule_applies(rule, t.sex, t.history, t.cutoff_months)}

    def mae(rows, ids):
        out = {}
        for h in (6, 12):
            e = [abs(r["true"] - r["pred"]) for r in rows if r["task_id"] in ids and r["measure"] == rule["measure"]
                 and int(r["horizon"]) == h and r.get("pred") is not None]
            out[str(h)] = round(float(sum(e) / len(e)), 4) if e else None
        return out

    dev_ids, test_ids = covered(dev), covered(test)
    zt_dev, zt_test = baseline_rows(dev, rule["method"]), baseline_rows(test, rule["method"])
    kids = lambda tasks, ids: len({t.child_id for t in tasks if t.task_id in ids})   # noqa: E731
    return {**rule, "selected_on": "test (post hoc, subgroup analysis of Dec 4)",
            "dev_children": kids(dev, dev_ids), "test_children": kids(test, test_ids),
            "dev_height_mae": {m: mae(rows, dev_ids) for m, rows in
                               (("z_trend", zt_dev), ("keep_z", dev_rows["keep_z"]), ("ridge_z", dev_rows[SB.METHOD]))},
            "test_height_mae": {m: mae(rows, test_ids) for m, rows in
                                (("z_trend", zt_test), ("keep_z", test_rows_of("keep_z")), ("ridge_z", test_rows_of(SB.METHOD)))},
            "range": R.subgroup_range(zt_test, test_ids, rule["measure"])}


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="evaluation/results/<run>/ with dev.jsonl and main.jsonl, for an AI candidate")
    ap.add_argument("--strategy", help="one AI method that passed the screen, e.g. strat_pct")
    ap.add_argument("--model", default="qwen3:8b", help="model the AI candidate was evaluated with")
    ap.add_argument("--digest", default="500a1f067a9f", help="its model ID (ollama list)")
    ap.add_argument("--out", default=str(ROOT / "evaluation" / "results" / "recommendation.json"))
    ap.add_argument("--one-method", action="store_true", help="one method for all ages (the originally frozen rule)")
    ap.add_argument("--no-swing-rule", action="store_true",
                    help="leave out the swing rule (z_trend for the height of 10-18 year olds whose percentile moved)")
    a = ap.parse_args(argv)
    if a.strategy and not a.run:
        ap.error("--strategy needs --run")

    dev, test = main_tasks("dev"), main_tasks("test")
    dev_rows = {"keep_z": keep_rows(dev), SB.METHOD: SB.run_ridge(dev, dev)}
    if a.strategy:
        dev_rows[a.strategy] = read_rows(ROOT / "evaluation" / "results" / a.run / "dev.jsonl", a.strategy)
    selection = R.select_method(dev_rows)
    by_band = None if a.one_method else R.select_by_band(dev_rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "selection.json").write_text(json.dumps({**selection, "dev_children": len({t.child_id for t in dev}),
                                                           **({"by_band": by_band} if by_band else {})},
                                                          indent=1) + "\n", encoding="utf-8")
    chosen = selection["method"]
    methods = {chosen} | {c["method"] for c in by_band or []}

    def test_rows_of(m):
        if m == "keep_z":
            return keep_rows(test)
        if m == SB.METHOD:
            return SB.run_ridge(dev, test)
        return read_rows(ROOT / "evaluation" / "results" / a.run / "main.jsonl", m)
    test_rows = {m: test_rows_of(m) for m in sorted(methods)}

    ai = any(m not in R.SIMPLICITY for m in methods)
    cfg = {
        "version": 1, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": git_commit(),
        "method": chosen, "by_age": by_band is not None, "selected_on": "dev", "ranges_from": "test",
        "selection": {**selection, **({"by_band": by_band} if by_band else {})},
        "source_run": a.run if ai else None,
        "model": {"name": a.model, "digest": a.digest, "thinking": True} if ai else None,
        "coverage": list(R.COVERAGE), "min_values": R.MIN_VALUES, "min_children": R.MIN_CHILDREN,
        "test_children": len({t.child_id for t in test}),
        "ridge": {"feature_version": SB.FEATURE_VERSION, "lambda": SB.RIDGE_LAMBDA, "fitted_on": "dev",
                  "weights": SB.fit_all(dev)},
        "bands": R.bands_config_by_band(by_band, test_rows) if by_band else R.bands_config(chosen, test_rows[chosen]),
    }
    if not a.no_swing_rule:
        cfg["swing_rule"] = swing_rule(dev, test, dev_rows, test_rows_of)
    out.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    print(f"one method for all ages: {chosen}  (dev height MAE, keep_z filled: {selection['dev_height_mae_filled']})")
    for b, c in zip(cfg["bands"], by_band or [None] * len(cfg["bands"])):
        h = b["range"]["height"]
        dev_mae = f"  dev {c['dev_height_mae_filled']}" if c else ""
        print(f"  {b['ages_months']} months: {b['method']}{dev_mae}; height 6 m {h['6']}, 12 m {h['12']}")
    if "swing_rule" in cfg:
        sr = cfg["swing_rule"]
        print(f"  swing rule: {sr['method']} for {sr['measure']}, ages {sr['ages_months']} months, swing >= {sr['min_swing']}"
              f" points; test height MAE {sr['test_height_mae']}; range {sr['range']}")
    print(f"wrote {out} and {out.parent / 'selection.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
