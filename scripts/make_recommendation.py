"""Write results/recommendation.json: the method the app recommends, its error ranges and its ridge weights.

    python scripts/make_recommendation.py                         # candidates keep_z and ridge_z (no model needed)
    python scripts/make_recommendation.py --run qwen3-8b_final --strategy strat_pct   # also an AI method, read from
                                                                  # results/<run>/ (dev rows in dev.jsonl, test rows in main.jsonl)

The method is chosen on dev only (evaluation/recommend.py, rule fixed before the test run), within each age band
(--one-method: one method for all ages, as originally frozen), and the choice with its dev numbers is saved to
results/selection.json first. Ranges come from each band's chosen method's test errors. keep_z and
ridge_z are deterministic, so their dev and test rows are recomputed here; an AI method's rows are read from its run.
The app reads only the output file; changing the recommendation means re-running this script, never editing app code.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from evaluation import recommend as R  # noqa: E402
from evaluation import stat_baseline as SB  # noqa: E402
from evaluation.runner import score_rows  # noqa: E402
from evaluation.task_sets import main_tasks  # noqa: E402
from growth.baselines import baseline_forecast  # noqa: E402


def keep_rows(tasks):
    return [r for t in tasks for r in score_rows(t, "keep_z", 0, baseline_forecast("keep_z", t.sex, t.history, t.target_ages))]


def read_rows(path: Path, method: str) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found (needed for {method})")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r["method"] == method and r.get("rep", 0) == 0]
    if not rows:
        raise SystemExit(f"no {method} rows in {path}")
    return rows


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="results/<run>/ with dev.jsonl and main.jsonl, for an AI candidate")
    ap.add_argument("--strategy", help="one AI method that passed the screen, e.g. strat_pct")
    ap.add_argument("--model", default="qwen3:8b", help="model the AI candidate was evaluated with")
    ap.add_argument("--digest", default="500a1f067a9f", help="its model ID (ollama list)")
    ap.add_argument("--out", default=str(ROOT / "results" / "recommendation.json"))
    ap.add_argument("--one-method", action="store_true", help="one method for all ages (the originally frozen rule)")
    a = ap.parse_args(argv)
    if a.strategy and not a.run:
        ap.error("--strategy needs --run")

    dev, test = main_tasks("dev"), main_tasks("test")
    dev_rows = {"keep_z": keep_rows(dev), SB.METHOD: SB.run_ridge(dev, dev)}
    if a.strategy:
        dev_rows[a.strategy] = read_rows(ROOT / "results" / a.run / "dev.jsonl", a.strategy)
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
        return read_rows(ROOT / "results" / a.run / "main.jsonl", m)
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
    out.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    print(f"one method for all ages: {chosen}  (dev height MAE, keep_z filled: {selection['dev_height_mae_filled']})")
    for b, c in zip(cfg["bands"], by_band or [None] * len(cfg["bands"])):
        h = b["range"]["height"]
        dev_mae = f"  dev {c['dev_height_mae_filled']}" if c else ""
        print(f"  {b['ages_months']} months: {b['method']}{dev_mae}; height 6 m {h['6']}, 12 m {h['12']}")
    print(f"wrote {out} and {out.parent / 'selection.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
