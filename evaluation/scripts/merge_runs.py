"""Merge per-method and per-shard result files into the files paper_results.py reads, with checks.

    python evaluation/scripts/merge_runs.py --from evaluation/results/final/parts/main --into evaluation/results/final/main.jsonl --tasks test
    python evaluation/scripts/merge_runs.py --from evaluation/results/final/parts/crossing --into evaluation/results/final/crossing.jsonl --tasks crossing
    python evaluation/scripts/merge_runs.py --from evaluation/results/final/parts/noise --into evaluation/results/final/noise.jsonl --tasks control
    python evaluation/scripts/merge_runs.py --from evaluation/results/final/parts/calc --into evaluation/results/final/calc.jsonl --tasks test

Study B files (methods calc_tier0-1, one row per item) are keyed by item instead of task: with --tasks dev or test,
coverage is checked against the Study B items of that split.

`--from` takes one or more folders or files (for example a folder copied from another machine). Every `*.jsonl`
prediction file is read; `*_agent_log.jsonl` files are merged into `<into stem>_agent_log.jsonl`.

Checks (the merge stops with a non-zero exit when one fails, unless --allow-partial covers it):
  - rows from API/server failures are dropped (they are retried, never scored);
  - baseline and ridge_z rows are dropped, because paper_results.py recomputes them on the same tasks;
  - every method, rep, task, target and measure key appears once; an exact duplicate is dropped, two different
    predictions for one key are an error (two machines answered the same task);
  - coverage: every task of --tasks has rows for every method (missing tasks are an error unless --allow-partial);
  - every forecast in the predictions has a log entry, and the reverse.
A summary is printed and written to `<into stem>_merge.json`. The `*_info.json` files of the parts are collected into
`run_config.json` next to the output (model, model ID, Ollama version, commit, machines' settings per part); parts
with different models or model IDs are an error, since two machines may share a run only with the same model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from agents.error_codes import is_infra_error  # noqa: E402
from evaluation.stat_baseline import METHOD as RIDGE  # noqa: E402
from evaluation.calc_items import build_calc_items  # noqa: E402
from evaluation.task_sets import TASK_SETS, task_set  # noqa: E402
from growth.baselines import BASELINES  # noqa: E402

ROW_KEY = ("method", "rep", "task_id", "target_age_months", "measure")
FORECAST_KEY = ("method", "rep", "task_id")
CALC_KEY = ("method", "rep", "item_id")   # Study B: one row and one log entry per item


def _row_key(r: dict) -> tuple:
    return tuple(r[c] for c in (CALC_KEY if "item_id" in r else ROW_KEY))


def _forecast_key(r: dict) -> tuple:
    return tuple(r[c] for c in (CALC_KEY if "item_id" in r else FORECAST_KEY))


def _unit(r: dict) -> str:
    return r["item_id"] if "item_id" in r else r["task_id"]
RECOMPUTED = {*BASELINES, RIDGE}


def _files(sources: list[str]) -> tuple[list[Path], list[Path]]:
    preds, logs = [], []
    for s in sources:
        p = Path(s)
        found = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
        for f in found:
            (logs if f.name.endswith("_agent_log.jsonl") else preds).append(f)
    return preds, logs


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_infos(sources: list[str]) -> list[dict]:
    """The `*_info.json` written by run_strategies.py for each part (method x shard) in the sources."""
    out = []
    for s in sources:
        p = Path(s)
        for f in sorted(p.glob("*_info.json") if p.is_dir() else []):
            try:
                out.append({"file": f.name, **json.loads(f.read_text(encoding="utf-8"))})
            except ValueError:
                continue
    return out


def write_run_config(path: Path, infos: list[dict]) -> None:
    """One record per run: shared settings at the top, every part's details below. Parts already in the file (from
    another merge into the same run, e.g. main and crossing) are kept."""
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    parts = {p["file"]: p for p in old.get("parts", [])}
    parts.update({i["file"]: i for i in infos})
    allp = sorted(parts.values(), key=lambda p: p["file"])
    shared = {}
    for k in ("provider", "model", "model_digest", "ollama_version", "thinking", "num_ctx", "reps", "commit"):
        vals = {json.dumps(p.get(k)) for p in allp if p.get("model") != "none" and k in p}
        if len(vals) == 1:
            shared[k] = json.loads(vals.pop())
        elif vals:
            shared[k] = "differs by part (see parts)"
    starts = [p["started_utc"] for p in allp if p.get("started_utc")]
    ends = [p["finished_utc"] for p in allp if p.get("finished_utc")]
    path.write_text(json.dumps({**shared, "started_utc": min(starts) if starts else None,
                                "finished_utc": max(ends) if ends else None, "parts": allp}, indent=1) + "\n", encoding="utf-8")


def merge(sources: list[str], into: Path, tasks: str | None, allow_partial: bool = False, force: bool = False) -> dict:
    pred_files, log_files = _files(sources)
    if not pred_files:
        raise SystemExit(f"no prediction files found in {sources}")
    log_out = into.with_name(into.stem + "_agent_log.jsonl")
    for out in (into, log_out):
        if out.exists() and not force:
            raise SystemExit(f"{out} exists; pass --force to replace it")

    problems, rows, seen = [], [], {}
    dropped = {"infra": 0, "recomputed_baselines": 0, "exact_duplicates": 0}
    for f in pred_files:
        for r in _read(f):
            if is_infra_error(r.get("error")):
                dropped["infra"] += 1
                continue
            if r["method"] in RECOMPUTED:
                dropped["recomputed_baselines"] += 1
                continue
            k = _row_key(r)
            if k in seen:
                if seen[k]["pred"] == r["pred"] and seen[k]["valid"] == r["valid"]:
                    dropped["exact_duplicates"] += 1
                    continue
                problems.append(f"conflicting predictions for {k} (in {f.name} and an earlier file)")
                continue
            seen[k] = r
            rows.append(r)

    logs = {}
    for f in log_files:
        for r in _read(f):
            if r.get("infra_error") or r["method"] in RECOMPUTED:
                continue
            logs[_forecast_key(r)] = r   # the last answer for a forecast wins (a resumed retry)

    forecasts = {_forecast_key(r) for r in rows}
    methods = sorted({r["method"] for r in rows})
    coverage = {}
    if tasks:
        expected_a = {t.task_id for t in task_set(tasks)}
        expected_b = {i.item_id for i in build_calc_items(tasks)} if tasks in ("dev", "test") else set()
        for m in methods:
            is_b = any("item_id" in r for r in rows if r["method"] == m)
            expected = expected_b if is_b else expected_a
            got = {_unit(r) for r in rows if r["method"] == m}
            missing, extra = expected - got, got - expected
            coverage[m] = {"tasks": len(got & expected), "expected": len(expected), "missing": sorted(missing)[:20],
                           "n_missing": len(missing), "n_outside_set": len(extra)}
            if missing and not allow_partial:
                problems.append(f"{m}: {len(missing)} of {len(expected)} tasks missing (e.g. {sorted(missing)[:3]})")
            if extra:
                problems.append(f"{m}: {len(extra)} tasks are not in the '{tasks}' set (wrong --tasks or wrong folder?)")
    no_log = forecasts - set(logs)
    no_pred = set(logs) - forecasts
    if no_log and log_files:
        problems.append(f"{len(no_log)} forecasts have no log entry (e.g. {sorted(no_log)[:2]})")
    if no_pred:
        problems.append(f"{len(no_pred)} log entries have no predictions (e.g. {sorted(no_pred)[:2]})")

    infos = run_infos(sources)
    for field in ("model", "model_digest"):   # code commits may differ by part (e.g. a later strategy run)
        seen_vals = {i.get(field) for i in infos if i.get(field) and i.get("model") != "none"}
        if len(seen_vals) > 1:
            problems.append(f"parts disagree on {field}: {sorted(seen_vals)}")

    summary = {"sources": [str(Path(s)) for s in sources], "into": str(into), "tasks": tasks,
               "files": [f.name for f in pred_files], "methods": methods, "rows": len(rows),
               "forecasts": len(forecasts), "log_entries": len(logs), "dropped": dropped,
               "coverage": coverage, "problems": problems}
    if problems:
        print("MERGE FAILED:\n  " + "\n  ".join(problems), file=sys.stderr)
        return summary
    into.parent.mkdir(parents=True, exist_ok=True)
    into.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if infos:
        write_run_config(into.parent / "run_config.json", infos)
    if logs:
        log_out.write_text("".join(json.dumps(r) + "\n" for r in logs.values()), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="sources", nargs="+", required=True, help="folders or files to merge")
    ap.add_argument("--into", required=True, help="output prediction file, e.g. evaluation/results/final/main.jsonl")
    ap.add_argument("--tasks", choices=TASK_SETS, help="task set every method must cover")
    ap.add_argument("--allow-partial", action="store_true", help="report missing tasks instead of failing")
    ap.add_argument("--force", action="store_true", help="replace existing output files")
    a = ap.parse_args(argv)
    into = Path(a.into)
    s = merge(a.sources, into, a.tasks, a.allow_partial, a.force)
    print(json.dumps({k: v for k, v in s.items() if k != "coverage"}, indent=1))
    for m, c in s["coverage"].items():
        print(f"  {m}: {c['tasks']}/{c['expected']} tasks" + (f", {c['n_missing']} missing" if c["n_missing"] else ""))
    if s["problems"]:
        return 1
    into.with_name(into.stem + "_merge.json").write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {into} ({s['rows']} rows, {s['forecasts']} forecasts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
