"""Where an AI method's extra error comes from: its moves off the child's percentile line, by age.

A method's "move" at a target is its forecast z minus keep_z's (keep_z keeps the child's latest z); the child's "real
move" is the true z minus keep_z's. For each AI method in the run (agent_* and strat_*) and each age band of the
cutoff this reports how often it moves, which way, how far the child really moved, and its error on moved and unmoved
targets. For a method with dev rows (--dev), it also tries shrinking every move by a factor chosen on dev.

    python evaluation/scripts/move_analysis.py --run qwen3-8b_final [--dev evaluation/results/<run>/strat_pct_retry.jsonl]

Writes evaluation/analysis/agent/test/moves_by_age.md and .json (exploratory: descriptive analyses of finished runs).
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
from evaluation.task_sets import main_tasks  # noqa: E402
from growth import growth_ref as gr  # noqa: E402

BANDS = [(0, 2, "under 2 y"), (2, 9, "2-9 y"), (9, 13, "9-13 y"), (13, 21, "13 y and over")]
MOVED = 0.05      # |move| in z above this counts as a move (agent tiers write cm/kg, so their moves are never exactly 0)
SHRINK = (0.0, 0.25, 0.5, 0.75, 1.0)
BIG = 0.6         # |move| in z above this is a big move (the dev pilot's check: where the agent's losses sit)


def frame(split: str, agent_file: Path) -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as tmp:
        base = P.baseline_frame(main_tasks(split), Path(tmp) / "b.jsonl", split)
    return P.with_agents(base, agent_file)


def moves(df: pd.DataFrame, method: str) -> pd.DataFrame:
    df = df[df.valid]
    k, a = df[df.method == "keep_z"].set_index("key"), df[df.method == method].set_index("key")
    ix = a.index.intersection(k.index)
    o = pd.DataFrame({"child": k.loc[ix, "child_id"], "sex": k.loc[ix, "sex"], "measure": k.loc[ix, "measure"],
                      "t": k.loc[ix, "target_age_months"], "cut_y": k.loc[ix, "cutoff_months"] / 12,
                      "true": k.loc[ix, "true"], "kz": k.loc[ix, "pred_z"], "az": a.loc[ix, "pred_z"],
                      "k_err": k.loc[ix, "abs_err"], "a_err": a.loc[ix, "abs_err"], "tz": k.loc[ix, "true_z"]})
    o = o.dropna(subset=["kz", "az", "tz"])
    o["move"], o["real"] = o.az - o.kz, o.tz - o.kz
    o["band"] = pd.cut(o.cut_y, [b[0] for b in BANDS] + [BANDS[-1][1]], right=False, labels=[b[2] for b in BANDS])
    return o


def by_band(o: pd.DataFrame) -> list[dict]:
    out = []
    for (band, meas), g in o.groupby(["band", "measure"], observed=True):
        moved = g.move.abs() > MOVED
        out.append({"band": band, "measure": meas, "targets": int(len(g)), "moved": float(moved.mean()),
                    "upward_of_moved": float((g.move[moved] > 0).mean()) if moved.any() else None,
                    "mean_move": float(g.move.mean()), "mean_real_move": float(g.real.mean()),
                    "mae_keep_z": float(g.k_err.mean()), "mae_method": float(g.a_err.mean()),
                    "mae_moved_keep_z": float(g.k_err[moved].mean()) if moved.any() else None,
                    "mae_moved_method": float(g.a_err[moved].mean()) if moved.any() else None})
    return out


def big_moves(o: pd.DataFrame) -> dict:
    """Height: share of targets moved more than BIG z, and their share of the method's extra error over keep_z."""
    h = o[o.measure == "height"]
    big, extra = h.move.abs() > BIG, h.a_err - h.k_err
    return {"targets": int(len(h)), "big": float(big.mean()),
            "share_of_extra_error": float(extra[big].sum() / extra.sum()) if extra.sum() > 0 else None,
            "mae_big_keep_z": float(h.k_err[big].mean()) if big.any() else None,
            "mae_big_method": float(h.a_err[big].mean()) if big.any() else None}


def shrunk_mae(o: pd.DataFrame, s: float) -> dict:
    z = (o.kz + s * o.move).clip(-4, 4)
    err = np.abs(np.array([gr.forecast_value(x, t, m, v) for x, t, m, v in zip(o.sex, o.t, o.measure, z)]) - o.true)
    return {m: float(err[(o.measure == m).to_numpy()].mean()) for m in ("height", "weight")}


def table(rows: list[dict]) -> list[str]:
    f = lambda x, p=False: "–" if x is None else (f"{x:.0%}" if p else f"{x:+.2f}" if abs(x) < 1 and x != 0 else f"{x:.2f}")
    lines = ["| Age at cutoff | Measure | Moved | Of those, upward | Mean move (z) | Real mean move (z) | MAE keep-percentile → method | On moved targets |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        moved = (f"{r['mae_moved_keep_z']:.2f} → {r['mae_moved_method']:.2f}" if r["mae_moved_method"] is not None else "–")
        lines.append(f"| {r['band']} | {r['measure']} | {f(r['moved'], True)} | {f(r['upward_of_moved'], True)} | "
                     f"{r['mean_move']:+.2f} | {r['mean_real_move']:+.2f} | {r['mae_keep_z']:.2f} → {r['mae_method']:.2f} | {moved} |")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="evaluation/results/<run>/main.jsonl holds the test rows")
    ap.add_argument("--dev", help="a file with a strategy's dev rows, for the shrinkage check")
    ap.add_argument("--out", default=str(ROOT / "evaluation" / "analysis" / "agent" / "test"))
    a = ap.parse_args(argv)
    test = frame("test", ROOT / "evaluation" / "results" / a.run / "main.jsonl")
    methods = sorted(m for m in set(test.method) if P.is_model_method(m))
    res, md = {"moved_threshold_z": MOVED, "big_move_z": BIG, "methods": {}}, ["# Moves off the percentile line, by age (test, exploratory)", "",
              f"A move is the method's forecast z minus keep-percentile's (|move| > {MOVED} z counts as moved); the real "
              "move is the child's true z minus keep-percentile's. Generated by `evaluation/scripts/move_analysis.py`.", ""]
    for m in methods:
        o = moves(test, m)
        rows, b = by_band(o), big_moves(o)
        res["methods"][m] = {"by_band": rows, "big_moves_height": b}
        share = "–" if b["share_of_extra_error"] is None else f"{b['share_of_extra_error']:.0%}"
        md += [f"## {P.lab(m)}", "", *table(rows), "",
               f"Height moves bigger than {BIG} z: {b['big']:.0%} of {b['targets']} targets, carrying {share} of the "
               "method's extra error over keep-percentile.", ""]
    if a.dev:
        dev = frame("dev", Path(a.dev))
        for m in sorted(x for x in set(dev.method) if P.is_model_method(x)):
            od, ot = moves(dev, m), moves(test, m) if m in methods else None
            sh = {str(s): {"dev": shrunk_mae(od, s), **({"test": shrunk_mae(ot, s)} if ot is not None else {})} for s in SHRINK}
            best = min(SHRINK, key=lambda s: sh[str(s)]["dev"]["height"])
            res["methods"].setdefault(m, {})["shrink"] = {"by_factor": sh, "best_on_dev": best}
            md += [f"## Shrinking {P.lab(m)}'s moves (factor chosen on dev)", "",
                   "| Factor (0 = keep-percentile, 1 = as answered) | Dev height / weight MAE | Test height / weight MAE |", "|---|---|---|"]
            for s in SHRINK:
                d, t = sh[str(s)]["dev"], sh[str(s)].get("test")
                md.append(f"| {s} | {d['height']:.3f} / {d['weight']:.3f} | " + (f"{t['height']:.3f} / {t['weight']:.3f} |" if t else "– |"))
            md += ["", f"Best factor on dev: {best}.", ""]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "moves_by_age.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    (out / "moves_by_age.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out / 'moves_by_age.md'} and .json ({len(methods)} methods)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
