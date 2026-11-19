"""Run forecasting methods over tasks and store one row per (method, rep, task, target, measure).

Rows are appended to a JSONL file, so an interrupted LLM run can be resumed: finished
(method, rep, task) combinations are skipped.
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import growth_ref as gr
from error_codes import INVALID_FORECAST, is_infra_error, run_error  # is_infra_error is also used by the tests
from baselines import BASELINES, baseline_forecast
from retrieval import exclude_children
from evaluation.tasks import Task

MEASURE_KEY = {"height": "height_cm", "weight": "weight_kg"}


def _true_categories(sex: str, t: dict) -> dict:
    out = {"height_category": "unknown", "bmi_category": "unknown"}
    if t["height_cm"]:
        out["height_category"] = gr.height_category(gr.compute_zscore(sex, t["age_months"], "height", t["height_cm"])["z"])
    if t["height_cm"] and t["weight_kg"] and t["age_months"] >= gr.SWITCH_AGE_M:
        bmi = t["weight_kg"] / (t["height_cm"] / 100) ** 2
        out["bmi_category"] = gr.bmi_category(gr.compute_zscore(sex, t["age_months"], "bmi", bmi)["z"])
    return out


def score_rows(task: Task, method: str, rep: int, forecast: dict) -> list[dict]:
    rows = []
    preds = {p["target_age_months"]: p for p in forecast.get("predictions") or []}
    for t in task.targets:
        p = preds.get(t["age_months"]) if forecast.get("valid") else None
        truth_cat = _true_categories(task.sex, t)
        for measure, key in MEASURE_KEY.items():
            true = t[key]
            if true is None:
                continue
            row = {"method": method, "rep": rep, "task_id": task.task_id, "child_id": task.child_id,
                   "sex": task.sex, "cutoff_months": task.cutoff_months, "horizon": t["horizon"],
                   "target_age_months": t["age_months"], "measure": measure, "true": true,
                   "crosses_24m": task.crosses_24m, "split": task.split, "valid": p is not None,
                   "pred": None, "true_z": gr.compute_zscore(task.sex, t["age_months"], measure, true)["z"],
                   "pred_z": None, "true_height_category": truth_cat["height_category"],
                   "true_bmi_category": truth_cat["bmi_category"],
                   "pred_height_category": None, "pred_bmi_category": None,
                   "error": forecast.get("error")}
            if p is not None and p.get(key) is not None:
                row["pred"] = float(p[key])
                try:
                    row["pred_z"] = gr.compute_zscore(task.sex, t["age_months"], measure, row["pred"])["z"]
                except gr.GrowthRefError:
                    row["valid"] = False
                    row["error"] = row["error"] or run_error(
                        INVALID_FORECAST, f"{measure} {row['pred']} at {t['age_months']} months is off the growth reference")
                row["pred_height_category"] = p.get("height_category")
                row["pred_bmi_category"] = p.get("bmi_category")
            elif p is not None:
                row["valid"] = False
            rows.append(row)
    return rows


# Runs that fail with an infrastructure error (error_codes.is_infra_error) are not scored and are retried on the
# next run. After this many in a row the run stops, since the API or server is probably down.
MAX_CONSECUTIVE_INFRA_ERRORS = 5


def _done_keys(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    keys = set()
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if is_infra_error(r.get("error")):
                continue  # written by an older version: retry it
            keys.add((r["method"], r["rep"], r["task_id"]))
    return keys


def run_baselines(tasks: list[Task], out_path: Path, methods=BASELINES) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _done_keys(out_path)
    n = 0
    with open(out_path, "a") as f:
        for task in tasks:
            for m in methods:
                if (m, 0, task.task_id) in done:
                    continue
                with exclude_children([task.child_id]):  # a dev child is never its own neighbour (knn_z)
                    fc = baseline_forecast(m, task.sex, task.history, task.target_ages)
                for row in score_rows(task, m, 0, fc):
                    f.write(json.dumps(row) + "\n")
                n += 1
    return n


def run_agent(tasks: list[Task], out_path: Path, tier: int, reps: int = 1, workers: int = 4,
              method_name: str | None = None, agent_factory=None, log_path: Path | None = None,
              progress: bool = True) -> dict:
    """Run the LLM agent at one tool tier. `agent_factory(tier)` lets tests inject a fake client."""
    from agent import make_agent

    method = method_name or f"agent_tier{tier}"
    factory = agent_factory or (lambda t: make_agent(tier=t))
    agent = factory(tier)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = log_path or out_path.with_name(out_path.stem + "_agent_log.jsonl")
    done = _done_keys(out_path)
    jobs = [(task, rep) for rep in range(reps) for task in tasks if (method, rep, task.task_id) not in done]
    lock = threading.Lock()
    stats = {"calls": 0, "invalid": 0, "infra_errors": 0, "input_tokens": 0, "output_tokens": 0}
    consecutive_infra = 0

    def work(task: Task, rep: int):
        with exclude_children([task.child_id]):  # a dev child is never its own neighbour (tier 4)
            res = agent.forecast(task.sex, task.history, task.target_ages, language="English")
        fc = {"valid": res.valid, "predictions": res.predictions, "error": res.error}
        return task, rep, res, score_rows(task, method, rep, fc)

    with open(out_path, "a") as f, open(log_path, "a") as lg, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, t, r) for t, r in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            task, rep, res, rows = fut.result()
            with lock:
                infra = is_infra_error(res.error)
                if not infra:  # infrastructure failures are not model answers: don't score, retry next run
                    for row in rows:
                        f.write(json.dumps(row) + "\n")
                lg.write(json.dumps({"method": method, "rep": rep, "task_id": task.task_id, "infra_error": infra,
                                     **{k: v for k, v in res.to_dict().items() if k != "predictions"}},
                                    default=str) + "\n")
                f.flush()
                lg.flush()
                if infra:
                    stats["infra_errors"] += 1
                    consecutive_infra += 1
                    if consecutive_infra >= MAX_CONSECUTIVE_INFRA_ERRORS:
                        for other in futs:
                            other.cancel()
                        raise RuntimeError(
                            f"{consecutive_infra} API/server errors in a row (last: {res.error}). Stopped; finished "
                            f"work is saved. Fix the connection (is Ollama running? is the API key valid?) and "
                            f"re-run this cell to continue.")
                    continue
                consecutive_infra = 0
                stats["calls"] += 1
                stats["invalid"] += int(not res.valid)
                stats["input_tokens"] += res.input_tokens
                stats["output_tokens"] += res.output_tokens
                if progress and (i % 10 == 0 or i == len(futs)):
                    print(f"[{method}] {i}/{len(futs)} done, invalid so far: {stats['invalid']}", flush=True)
    return stats
