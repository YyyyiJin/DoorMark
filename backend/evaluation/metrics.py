"""Accuracy metrics with child-level bootstrap confidence intervals.

Per (method, measure, horizon):
  MAE (cm / kg), z-score MAE, bias (mean signed error), hit rates, invalid output rate.
Paired comparison A vs B: per target, |err_A| - |err_B| on targets both methods answered;
95% CI from a bootstrap that resamples children (all of a child's targets move together).
LLM methods with several reps: per target, errors are averaged over valid reps first.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HIT_THRESHOLDS = {"height": (1.0, 2.0), "weight": (0.5, 1.0)}
Z_HIT = 0.25
N_BOOT = 1000


INFRA_ERROR_PREFIXES = ("api error", "connection error", "ollama error")


def _is_infra(err) -> bool:
    return isinstance(err, str) and err.startswith(INFRA_ERROR_PREFIXES)


def load_predictions(path: Path | str) -> pd.DataFrame:
    """Rows from runs that failed for server/API reasons (older versions wrote them) are dropped:
    they say nothing about the model. Retried runs of the same task are kept."""
    with open(path) as f:
        df = pd.DataFrame([json.loads(l) for l in f])
    infra = df["error"].map(_is_infra)
    if infra.any():
        print(f"{path}: ignoring {int(infra.sum())} rows from API/server failures")
        df = df[~infra].reset_index(drop=True)
    df["err"] = df["pred"] - df["true"]
    df["abs_err"] = df["err"].abs()
    df["abs_z_err"] = (df["pred_z"] - df["true_z"]).abs()
    df["key"] = df["task_id"] + "|" + df["target_age_months"].astype(str) + "|" + df["measure"]
    return df


def per_target(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse reps: mean error over valid reps for each (method, target)."""
    v = df[df["valid"]]
    g = v.groupby(["method", "key", "child_id", "measure", "horizon", "crosses_24m"], as_index=False)
    return g.agg(err=("err", "mean"), abs_err=("abs_err", "mean"), abs_z_err=("abs_z_err", "mean"))


def _boot_mean_ci(values: np.ndarray, groups: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT):
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    sums = np.array([values[idx[g]].sum() for g in uniq])
    cnts = np.array([len(idx[g]) for g in uniq])
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        stats[b] = sums[pick].sum() / cnts[pick].sum()
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def summary_table(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pt = per_target(df)
    rows = []
    for (method, measure, horizon), g in pt.groupby(["method", "measure", "horizon"]):
        attempts = df[(df.method == method) & (df.measure == measure) & (df.horizon == horizon)]
        lo, hi = _boot_mean_ci(g["abs_err"].to_numpy(), g["child_id"].to_numpy(), rng)
        t1, t2 = HIT_THRESHOLDS[measure]
        rows.append({
            "method": method, "measure": measure, "horizon_m": horizon, "n_targets": len(g),
            "n_children": g["child_id"].nunique(),
            "MAE": g["abs_err"].mean(), "MAE_CI_low": lo, "MAE_CI_high": hi,
            "z_MAE": g["abs_z_err"].mean(), "bias": g["err"].mean(),
            "hit_tight_thr": t1, "hit_rate_tight": (g["abs_err"] <= t1).mean(),
            "hit_loose_thr": t2, "hit_rate_loose": (g["abs_err"] <= t2).mean(),
            f"hit_rate_z_le_{Z_HIT}": (g["abs_z_err"] <= Z_HIT).mean(),
            "invalid_rate": 1 - attempts["valid"].mean(),
        })
    return pd.DataFrame(rows)


def rep_spread(df: pd.DataFrame) -> pd.DataFrame:
    """MAE of each rep separately, to show run-to-run stability of the LLM."""
    v = df[df["valid"]]
    per_rep = v.groupby(["method", "measure", "horizon", "rep"])["abs_err"].mean().reset_index()
    return per_rep.groupby(["method", "measure", "horizon"])["abs_err"].agg(["count", "mean", "std", "min", "max"]).reset_index()


def paired_compare(df: pd.DataFrame, a: str, b: str, seed: int = 0) -> pd.DataFrame:
    """Mean of |err_a| - |err_b| (negative = a is more accurate) with child-bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    pt = per_target(df)
    A = pt[pt.method == a].set_index("key")
    B = pt[pt.method == b].set_index("key")
    common = A.index.intersection(B.index)
    rows = []
    for (measure, horizon), keys in pd.Series(common, index=common).groupby(
            [A.loc[common, "measure"].values, A.loc[common, "horizon"].values]):
        k = keys.index
        d = (A.loc[k, "abs_err"] - B.loc[k, "abs_err"]).to_numpy()
        dz = (A.loc[k, "abs_z_err"] - B.loc[k, "abs_z_err"]).to_numpy()
        children = A.loc[k, "child_id"].to_numpy()
        lo, hi = _boot_mean_ci(d, children, rng)
        zlo, zhi = _boot_mean_ci(dz, children, rng)
        rows.append({"a": a, "b": b, "measure": measure, "horizon_m": horizon, "n_targets": len(k),
                     "n_children": len(np.unique(children)), "mean_diff": d.mean(), "CI_low": lo, "CI_high": hi,
                     "z_mean_diff": dz.mean(), "z_CI_low": zlo, "z_CI_high": zhi,
                     "verdict": ("a better" if hi < 0 else "b better" if lo > 0 else "no clear difference")})
    return pd.DataFrame(rows)


def classification_table(df: pd.DataFrame) -> pd.DataFrame:
    """Tier-3 style evaluation: does the stated category match the category of the real measurement?
    Uses rep 0 and one row per target (height rows carry the categories)."""
    v = df[(df["measure"] == "height") & (df["rep"] == 0)]
    rows = []
    for method, g in v.groupby("method"):
        for cat in ("height_category", "bmi_category"):
            truth, pred = g[f"true_{cat}"], g[f"pred_{cat}"]
            mask = truth.ne("unknown") & truth.notna()
            t, p = truth[mask], pred[mask].fillna("missing")
            if len(t) == 0:
                continue
            labels = sorted(t.unique())
            recalls = [(p[t == c] == c).mean() for c in labels]
            rows.append({"method": method, "category": cat, "n": len(t),
                         "accuracy": (p == t).mean(), "balanced_accuracy": float(np.mean(recalls)),
                         "n_abnormal_true": int((~t.isin(["normal", "healthy"])).sum()),
                         "recall_abnormal": float((p[~t.isin(["normal", "healthy"])] == t[~t.isin(["normal", "healthy"])]).mean())
                         if (~t.isin(["normal", "healthy"])).any() else float("nan")})
    return pd.DataFrame(rows)


def tool_usage(log_path: Path | str) -> pd.DataFrame:
    """From the agent log: tool calls per run, tool error rate, turns, tokens."""
    with open(log_path) as f:
        logs = [json.loads(l) for l in f]
    logs = [r for r in logs if not (r.get("infra_error") or _is_infra(r.get("error")))]
    rows = []
    for r in logs:
        calls = r.get("tool_calls") or []
        rows.append({"method": r["method"], "valid": r["valid"], "turns": r["turns"], "n_tool_calls": len(calls),
                     "n_tool_errors": sum(1 for c in calls if c.get("error")), "nudged": r.get("nudged"),
                     "input_tokens": r.get("input_tokens", 0), "output_tokens": r.get("output_tokens", 0),
                     "seconds": r.get("seconds", 0)})
    d = pd.DataFrame(rows)
    return d.groupby("method").agg(runs=("valid", "size"), invalid_rate=("valid", lambda s: 1 - s.mean()),
                                   mean_turns=("turns", "mean"), mean_tool_calls=("n_tool_calls", "mean"),
                                   total_tool_calls=("n_tool_calls", "sum"), total_tool_errors=("n_tool_errors", "sum"),
                                   nudged_rate=("nudged", "mean"), mean_input_tokens=("input_tokens", "mean"),
                                   mean_output_tokens=("output_tokens", "mean"), mean_seconds=("seconds", "mean")).reset_index().assign(
        tool_error_rate=lambda x: x.total_tool_errors / x.total_tool_calls.where(x.total_tool_calls > 0))
