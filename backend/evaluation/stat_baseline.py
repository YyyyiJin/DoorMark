"""A small statistical baseline: ridge regression on the child's recent z-scores ("ridge_z"), the fitting half.

Answers a reviewer's question the rule baselines cannot: does the agent beat a few lines of statistics fitted to
data, not just "stay on the percentile"? The features and the prediction from weights are in growth/ridge.py, which
the app and the MCP server use; this module fits the weights and scores the method.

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
from growth.ridge import FEATURE_VERSION, MEASURES, METHOD, features, predict, predict_value  # noqa: F401  (re-exported)

RIDGE_LAMBDA = 1.0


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


def fit_all(train_tasks: list[Task], lam: float = RIDGE_LAMBDA) -> dict[str, list[float]]:
    """Weights per measure fitted on all training children (what test tasks and the app use)."""
    return {m: [float(x) for x in fit(*_training_rows(train_tasks, m)[:2], lam)] for m in MEASURES}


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
                vals[key] = predict_value(w, task.sex, task.history, m, tg)
            preds.append({"target_age_months": tg, **vals, **gr.categories(task.sex, tg, vals["height_cm"], vals["weight_kg"])})
        rows += score_rows(task, METHOD, 0, {"valid": True, "predictions": preds, "error": None})
    if out_path is not None:
        old = []
        if out_path.exists():
            old = [l for l in out_path.read_text(encoding="utf-8").splitlines() if l and json.loads(l)["method"] != METHOD]
        out_path.write_text("".join(l + "\n" for l in old) + "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows
