"""A small statistical baseline: ridge regression on the child's recent z-scores ("ridge_z").

Answers a reviewer's question the rule baselines cannot: does the agent beat a few lines of statistics fitted to
data, not just "stay on the percentile"? It predicts the change in z from the last visit to the target, per measure,
from: z drift over the last 3 visits, z slope per year, months ahead, age at the last visit, a puberty-window flag.

Fitting uses dev children only. Scored on dev, it is fitted leave-one-child-out, so no child is predicted by a model
that saw it. Scored on test, it is fitted on all dev children.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from evaluation.runner import score_rows
from evaluation.tasks import Task
from growth import growth_ref as gr

METHOD = "ridge_z"
RIDGE_LAMBDA = 1.0
FEATURE_VERSION = 1   # bump when features() changes; the app refuses ridge weights saved for another version
MEASURES = ("height", "weight")


def features(sex: str, records: list[dict], measure: str, target_age_months: float) -> tuple[float, np.ndarray] | None:
    """(last z, feature row) or None when the measure has no history."""
    zs = gr.z_series(sex, records, measure)
    if not zs:
        return None
    a_last, z_last = zs[-1]
    last = zs[-3:]
    drift = z_last - sum(z for _, z in last) / len(last)
    if len(last) >= 2 and last[-1][0] > last[0][0]:
        ages = np.array([a for a, _ in last]); vals = np.array([z for _, z in last])
        slope = float(np.polyfit(ages, vals, 1)[0]) * 12   # z per year
    else:
        slope = 0.0
    ahead = (target_age_months - a_last) / 12
    age_y = a_last / 12
    lo, hi = (10, 14) if sex == "female" else (12, 16)
    puberty = 1.0 if lo <= age_y + ahead / 2 <= hi else 0.0
    return z_last, np.array([1.0, drift, slope * ahead, ahead, age_y / 10, puberty])


def _training_rows(tasks: list[Task], measure: str):
    X, y, kids = [], [], []
    for t in tasks:
        for tg in t.targets:
            true = tg["height_cm" if measure == "height" else "weight_kg"]
            f = features(t.sex, t.history, measure, tg["age_months"])
            if true is None or f is None:
                continue
            true_z = gr.compute_zscore(t.sex, tg["age_months"], measure, true)["z"]
            X.append(f[1]); y.append(true_z - f[0]); kids.append(t.child_id)
    return np.array(X), np.array(y), np.array(kids)


def fit(X: np.ndarray, y: np.ndarray, lam: float = RIDGE_LAMBDA) -> np.ndarray:
    pen = lam * np.eye(X.shape[1]); pen[0, 0] = 0.0   # do not shrink the intercept
    return np.linalg.solve(X.T @ X + pen, X.T @ y)


def _predict_value(w: np.ndarray, sex: str, records: list[dict], measure: str, t: float) -> float | None:
    f = features(sex, records, measure, t)
    if f is None:
        return None
    z = max(-4.0, min(4.0, f[0] + float(f[1] @ w)))
    L, _, S, _ = gr.lms(sex, measure, t)
    if L < 0:
        z = min(z, 0.95 / (-L * S))
    return gr.value_from_zscore(sex, t, measure, z)["value"]


def fit_all(train_tasks: list[Task], lam: float = RIDGE_LAMBDA) -> dict[str, list[float]]:
    """Weights per measure fitted on all training children (what test tasks and the app use)."""
    return {m: [float(x) for x in fit(*_training_rows(train_tasks, m)[:2], lam)] for m in MEASURES}


def predict(weights: dict[str, list[float]], sex: str, records: list[dict], target_ages: list[float]) -> dict:
    """A ridge_z forecast in the same format as growth.baselines.baseline_forecast()."""
    preds = []
    for tg in target_ages:
        vals = {key: _predict_value(np.array(weights[m]), sex, records, m, tg)
                for m, key in (("height", "height_cm"), ("weight", "weight_kg"))}
        preds.append({"target_age_months": tg, **vals, **gr.categories(sex, tg, vals["height_cm"], vals["weight_kg"])})
    return {"valid": True, "predictions": preds, "error": None}


def run_ridge(train_tasks: list[Task], eval_tasks: list[Task], out_path: Path | None = None) -> list[dict]:
    """Score ridge_z on eval_tasks. Children in both lists are predicted leave-one-child-out. Returns the rows and,
    with out_path, appends them there (rows of ridge_z already in the file are replaced by this run's)."""
    data = {m: _training_rows(train_tasks, m) for m in MEASURES}
    full = {m: fit(*data[m][:2]) for m in MEASURES}
    train_kids = {t.child_id for t in train_tasks}
    weights: dict[tuple[str, str], np.ndarray] = {}
    rows = []
    for task in eval_tasks:
        preds = []
        for tg in task.target_ages:
            vals = {}
            for m, key in (("height", "height_cm"), ("weight", "weight_kg")):
                if task.child_id in train_kids:
                    k = (task.child_id, m)
                    if k not in weights:
                        X, y, kids = data[m]
                        keep = kids != task.child_id
                        weights[k] = fit(X[keep], y[keep])
                    w = weights[k]
                else:
                    w = full[m]
                vals[key] = _predict_value(w, task.sex, task.history, m, tg)
            preds.append({"target_age_months": tg, **vals, **gr.categories(task.sex, tg, vals["height_cm"], vals["weight_kg"])})
        rows += score_rows(task, METHOD, 0, {"valid": True, "predictions": preds, "error": None})
    if out_path is not None:
        old = []
        if out_path.exists():
            old = [l for l in out_path.read_text().splitlines() if l and json.loads(l)["method"] != METHOD]
        out_path.write_text("".join(l + "\n" for l in old) + "".join(json.dumps(r) + "\n" for r in rows))
    return rows
