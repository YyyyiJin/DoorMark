"""Three offline analyses of the forecast agent's saved answers (no model calls).

    python scripts/agent_analysis.py --from results/ollama_qwen3_pilot              # the dev pilot
    python scripts/agent_analysis.py --from results/qwen3-8b_final/main.jsonl --out paper/extra/test

1. Explanations vs numbers. The agent writes a short explanation for parents, often with percentiles ("147.5 cm (69th
   percentile)", "near the 50th percentile for weight"). Each percentile claim is checked by code:
     - attached to a value ("147.5 cm (69th percentile)"): the value's real percentile at the child's current age or a
       target age must be within TOL_POINT points (TOL_SIDE for "above"/"below");
     - free-standing ("near the 50th percentile for height"): it must match the child's current or forecast
       percentile for the measure the sentence names (any measure when it names none), within the same tolerances;
       a range ("50th-97th percentile") must contain one of them.
   A claim no reading supports is "unsupported": a silent error in text a parent reads, Study B in the wild. The
   check is lenient (any age, any matching measure), so the unsupported share is a lower bound.
2. Moves off the line. For every valid value: agent move = agent z minus keep_z's z (how far the agent moved the
   child off their percentile line); real move = true z minus keep_z's z. Correlation, direction hit rate on big
   moves (> BIG_Z) and their error against keep_z: does the agent have skill at predicting change, or only adds noise?
3. Cost per tier, from the agent logs: turns, tool calls, tokens and seconds per forecast, beside height MAE.

Writes <out>/agent_analysis.md, agent_analysis.json and fig_moves.png (default paper/extra/, outside the report).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from evaluation.tasks import build_tasks  # noqa: E402
from growth import growth_ref as gr  # noqa: E402

TOL_POINT, TOL_SIDE, BIG_Z = 5.0, 2.0, 0.5
# Calibrated agent: keep_z's z plus SHRINK x the agent's move, converted back to cm/kg in code. SHRINK is the dev
# pilot's tier-2 slope (real move per unit of agent move), fixed here on Dec 1 before any test answer is analysed.
SHRINK = 0.35
AGENT_PREFIXES = ("agent_", "strat_")
PCT = r"(\d{1,2}(?:\.\d+)?)(?:st|nd|rd|th)?\s*(?:percentile|centile)"
ATTACHED = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*(cm|kg)\b[^()]{0,30}?\(\s*(?:~|about|approx\.?|approximately|around|"
                      r"near|at|the)?\s*(?:(above|below|over|under|exceeds?|exceeding|greater than|higher than|more than|less than|lower than|beneath)\s+)?(?:the\s+)?" + PCT, re.I)
RANGE = re.compile(r"(\d{1,2})(?:st|nd|rd|th)?\s*(?:-|–|to|and)\s*(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s*"
                   r"(?:percentile|centile)", re.I)
FREE = re.compile(r"(?:(above|below|over|under|exceeds?|exceeding|greater than|higher than|more than|less than|lower than|beneath)\s+(?:the\s+)?)?" + PCT, re.I)
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
MEASURE_WORDS = {"height": ("height", "length", "stature", "tall"), "weight": ("weight", "kg", "heav"),
                 "bmi": ("bmi", "body mass")}


def _pct(sex: str, age: float, measure: str, value: float | None) -> float | None:
    if value is None or not 0 <= age <= gr.MAX_AGE_M:
        return None
    try:
        return gr.compute_zscore(sex, age, measure, value)["percentile"]
    except gr.GrowthRefError:
        return None


def _ok(stated: float, side: str | None, actual: float) -> bool:
    side = (side or "").lower()
    side = "below" if side in ("under", "less than", "lower than", "beneath") else "above" if side and side != "below" else side
    if side == "above":
        return actual > stated - TOL_SIDE
    if side == "below":
        return actual < stated + TOL_SIDE
    return abs(actual - stated) <= TOL_POINT


def task_sex(tasks: dict, r: dict) -> str:
    return r.get("sex") or tasks[r["task_id"]].sex


def _value(sex: str, age: float, measure: str, z: float) -> float | None:
    try:
        return gr.value_from_zscore(sex, age, measure, max(-4.0, min(4.0, z)))["value"]
    except gr.GrowthRefError:
        return None


def candidates(task, preds: dict) -> dict[str, list[float]]:
    """measure -> the child's current and forecast percentiles. preds: {(target_age, measure): value}."""
    out = {m: [] for m in ("height", "weight", "bmi")}
    last = {}
    for r in task.history:
        for m, key in gr.MEASURE_KEY.items():
            if r.get(key):
                last[m] = (r["age_months"], r[key])
    for m, (a, v) in last.items():
        out[m].append(_pct(task.sex, a, m, v))
    lh, lw = task.history[-1].get("height_cm"), task.history[-1].get("weight_kg")
    if lh and lw and task.history[-1]["age_months"] >= gr.SWITCH_AGE_M:
        out["bmi"].append(_pct(task.sex, task.history[-1]["age_months"], "bmi", gr.bmi(lh, lw)))
    for t in task.target_ages:
        h, w = preds.get((t, "height")), preds.get((t, "weight"))
        out["height"].append(_pct(task.sex, t, "height", h))
        out["weight"].append(_pct(task.sex, t, "weight", w))
        if h and w and t >= gr.SWITCH_AGE_M:
            out["bmi"].append(_pct(task.sex, t, "bmi", gr.bmi(h, w)))
    return {m: [p for p in v if p is not None] for m, v in out.items()}


def check_explanation(text: str, task, preds: dict) -> list[dict]:
    """Every percentile claim in the text with its verdict."""
    cands = candidates(task, preds)
    ages = [task.history[-1]["age_months"], *task.target_ages]
    claims = []
    for sent in SENT.split(text or ""):
        used = []
        for m in ATTACHED.finditer(sent):
            value, unit, side, stated = float(m.group(1)), m.group(2).lower(), m.group(3), float(m.group(4))
            measure = "height" if unit == "cm" else "weight"
            actual = [p for a in ages if (p := _pct(task.sex, a, measure, value)) is not None]
            claims.append({"kind": "value", "text": m.group(0), "ok": any(_ok(stated, side, p) for p in actual)})
            used.append(m.span())
        named = [k for k, words in MEASURE_WORDS.items() if any(w in sent.lower() for w in words)]
        pool = [p for k in (named or cands) for p in cands.get(k, [])]
        for m in RANGE.finditer(sent):
            if any(a <= m.start() < b for a, b in used):
                continue
            lo, hi = sorted((float(m.group(1)), float(m.group(2))))
            claims.append({"kind": "range", "text": m.group(0),
                           "ok": any(lo - TOL_SIDE <= p <= hi + TOL_SIDE for p in pool)})
            used.append(m.span())
        for m in FREE.finditer(sent):
            if any(a <= m.start() < b for a, b in used):
                continue
            claims.append({"kind": "free", "text": m.group(0),
                           "ok": any(_ok(float(m.group(2)), m.group(1), p) for p in pool)})
    return claims


def load(sources: list[str]) -> tuple[list[dict], list[dict]]:
    rows, logs = [], []
    for s in sources:
        p = Path(s)
        files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p, p.with_name(p.stem + "_agent_log.jsonl")]
        for f in files:
            if not f.exists():
                continue
            target = logs if f.name.endswith("_agent_log.jsonl") else rows
            target += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return rows, logs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="sources", nargs="+", required=True, help="run folders or prediction files")
    ap.add_argument("--out", default=str(ROOT / "paper" / "extra"))
    a = ap.parse_args(argv)
    rows, logs = load(a.sources)
    rows = [r for r in rows if r.get("rep", 0) == 0]
    logs = [r for r in logs if not r.get("infra_error") and r.get("rep", 0) == 0]
    tasks = {t.task_id: t for t in build_tasks(include_crossing=True)}
    agents = sorted({r["method"] for r in rows if r["method"].startswith(AGENT_PREFIXES)})
    keep = {(r["task_id"], r["target_age_months"], r["measure"]): r for r in rows if r["method"] == "keep_z"}
    if not keep:   # the run holds agent rows only: recompute keep_z on the same tasks
        from evaluation.runner import score_rows
        from growth.baselines import baseline_forecast
        for tid in {r["task_id"] for r in rows}:
            t = tasks[tid]
            for r in score_rows(t, "keep_z", 0, baseline_forecast("keep_z", t.sex, t.history, t.target_ages)):
                keep[(r["task_id"], r["target_age_months"], r["measure"])] = r
    out: dict = {"sources": [Path(s).name for s in a.sources], "methods": {}}

    for m in agents:
        mr = [r for r in rows if r["method"] == m]
        preds = {}
        for r in mr:
            if r.get("valid") and r.get("pred") is not None:
                preds.setdefault(r["task_id"], {})[(r["target_age_months"], r["measure"])] = r["pred"]
        # 1. explanations
        claims, n_expl, n_with, bad_expl, examples = [], 0, 0, 0, []
        for lg in (x for x in logs if x["method"] == m and x.get("valid") and x.get("explanation")):
            t = tasks.get(lg["task_id"])
            if not t:
                continue
            n_expl += 1
            c = check_explanation(lg["explanation"], t, preds.get(lg["task_id"], {}))
            claims += c
            n_with += bool(c)
            if any(not x["ok"] for x in c):
                bad_expl += 1
                examples += [{"task_id": lg["task_id"], "claim": x["text"]} for x in c if not x["ok"]][:1]
        # 2. moves
        mv = []
        for r in mr:
            k = keep.get((r["task_id"], r["target_age_months"], r["measure"]))
            if r.get("valid") and r.get("pred_z") is not None and k and k.get("pred_z") is not None:
                shrunk = _value(task_sex(tasks, r), r["target_age_months"], r["measure"],
                                k["pred_z"] + SHRINK * (r["pred_z"] - k["pred_z"]))
                mv.append((r["measure"], r["pred_z"] - k["pred_z"], r["true_z"] - k["pred_z"],
                           abs(r["true"] - r["pred"]), abs(k["true"] - k["pred"]),
                           abs(r["true"] - shrunk) if shrunk is not None else np.nan))
        am, tm = np.array([x[1] for x in mv]), np.array([x[2] for x in mv])
        big = np.abs(am) > BIG_Z
        # 3. cost
        lg = [x for x in logs if x["method"] == m]
        h_err = [x[3] for x in mv if x[0] == "height"]
        out["methods"][m] = {
            "explanations": {"n": n_expl, "with_percentile_claims": n_with, "claims": len(claims),
                             "unsupported_claims": sum(not c["ok"] for c in claims),
                             "explanations_with_unsupported": bad_expl, "examples": examples[:5],
                             "by_kind": {k: [sum(1 for c in claims if c["kind"] == k),
                                             sum(1 for c in claims if c["kind"] == k and not c["ok"])]
                                         for k in ("value", "range", "free")}},
            "moves": {"values": len(mv), "corr": float(np.corrcoef(am, tm)[0, 1]) if len(mv) > 2 else None,
                      # real move per unit of agent move (least squares through 0): under 1 = the agent moves too far
                      "slope": float(am @ tm / (am @ am)) if len(mv) > 2 and am @ am > 0 else None,
                      "big_moves": int(big.sum()), "big_share": float(big.mean()) if len(mv) else None,
                      "big_direction_right": float(np.mean(np.sign(am[big]) == np.sign(tm[big]))) if big.any() else None,
                      "big_err_agent": float(np.mean([x[3] for x, b in zip(mv, big) if b and x[0] == "height"] or [np.nan])),
                      "big_err_keep": float(np.mean([x[4] for x, b in zip(mv, big) if b and x[0] == "height"] or [np.nan])),
                      "small_err_agent": float(np.mean([x[3] for x, b in zip(mv, big) if not b and x[0] == "height"] or [np.nan])),
                      "small_err_keep": float(np.mean([x[4] for x, b in zip(mv, big) if not b and x[0] == "height"] or [np.nan]))},
            "cost": {"forecasts": len(lg), "median_turns": float(np.median([x["turns"] for x in lg])) if lg else None,
                     "mean_tool_calls": float(np.mean([len(x.get("tool_calls") or []) for x in lg])) if lg else None,
                     "median_output_tokens": float(np.median([x["output_tokens"] for x in lg])) if lg else None,
                     "median_input_tokens": float(np.median([x["input_tokens"] for x in lg])) if lg else None,
                     "median_seconds": float(np.median([x["seconds"] for x in lg])) if lg else None,
                     "height_mae": float(np.mean(h_err)) if h_err else None},
            "calibrated": {"shrink": SHRINK,
                           "height_mae_agent": float(np.nanmean([x[3] for x in mv if x[0] == "height"])) if mv else None,
                           "height_mae_calibrated": float(np.nanmean([x[5] for x in mv if x[0] == "height"])) if mv else None,
                           "height_mae_keep_z": float(np.nanmean([x[4] for x in mv if x[0] == "height"])) if mv else None,
                           "weight_mae_agent": float(np.nanmean([x[3] for x in mv if x[0] == "weight"])) if mv else None,
                           "weight_mae_calibrated": float(np.nanmean([x[5] for x in mv if x[0] == "weight"])) if mv else None,
                           "weight_mae_keep_z": float(np.nanmean([x[4] for x in mv if x[0] == "weight"])) if mv else None},
            "_moves": mv,
        }

    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, max(len(agents), 1), figsize=(2.6 * max(len(agents), 1), 2.8), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], agents):
        mv = out["methods"][m]["_moves"]
        h = [(x[1], x[2]) for x in mv if x[0] == "height"]
        if h:
            ax.scatter([x[0] for x in h], [x[1] for x in h], s=6, alpha=0.5, color="#C25A1C", linewidths=0)
        ax.axhline(0, color="#999", lw=0.6)
        ax.axvline(0, color="#999", lw=0.6)
        ax.plot([-2, 2], [-2, 2], color="#2F6497", lw=0.8, ls="--")
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_title(m.replace("agent_", "").replace("strat_", ""), fontsize=9)
        ax.set_xlabel("agent's move off the line (z)")
    axes[0][0].set_ylabel("child's real move (z)")
    fig.suptitle("Height: when the agent moves a child off their percentile line, does the child move that way?",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / "fig_moves.png", dpi=200)
    plt.close(fig)
    for m in agents:
        out["methods"][m].pop("_moves")
    (outdir / "agent_analysis.json").write_text(json.dumps(out, indent=1) + "\n")
    (outdir / "agent_analysis.md").write_text(report(out))
    print(report(out))
    return 0


def _p(x, d=1, pct=False):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{100 * x:.{d}f}%" if pct else f"{x:.{d}f}")


def report(out: dict) -> str:
    ms = out["methods"]
    lines = [f"# Agent analysis ({', '.join(out['sources'])})", "",
             "## 1. Do the explanations match the numbers?", "",
             "| Method | Explanations | With a percentile claim | Claims | Unsupported claims | Explanations with one |",
             "|---|---|---|---|---|---|"]
    for m, d in ms.items():
        e = d["explanations"]
        lines.append(f"| {m} | {e['n']} | {e['with_percentile_claims']} | {e['claims']} | "
                     f"{e['unsupported_claims']} ({_p(e['unsupported_claims'] / e['claims'] if e['claims'] else None, pct=True)}) | "
                     f"{e['explanations_with_unsupported']} ({_p(e['explanations_with_unsupported'] / e['n'] if e['n'] else None, pct=True)}) |")
    lines += ["", f"Tolerance ±{TOL_POINT:g} percentile points (±{TOL_SIDE:g} for above/below and ranges), any age and "
              "any matching measure, so this is a lower bound. Examples of unsupported claims:", ""]
    for m, d in ms.items():
        for ex in d["explanations"]["examples"][:2]:
            lines.append(f"- {m}, {ex['task_id']}: \"{ex['claim']}\"")
    lines += ["", "## 2. When the agent moves a child off the line, is it right?", "",
              "| Method | Values | Corr(agent move, real move) | Real move per unit of agent move | Big moves (> 0.5 z) | Right direction | Height error on big moves: agent / keep_z (cm) | On the rest: agent / keep_z (cm) |",
              "|---|---|---|---|---|---|---|---|"]
    for m, d in ms.items():
        v = d["moves"]
        lines.append(f"| {m} | {v['values']} | {_p(v['corr'], 2)} | {_p(v['slope'], 2)} | {v['big_moves']} ({_p(v['big_share'], pct=True)}) | "
                     f"{_p(v['big_direction_right'], pct=True)} | {_p(v['big_err_agent'], 2)} / {_p(v['big_err_keep'], 2)} | "
                     f"{_p(v['small_err_agent'], 2)} / {_p(v['small_err_keep'], 2)} |")
    lines += ["", "Figure: fig_moves.png (height values; dashed line = a perfect move).", "",
              f"**Calibrated agent** (keep_z plus {SHRINK:g} x the agent's move, on the same valid values; {SHRINK:g} is "
              "the dev pilot's tier-2 slope, so on dev this is in-sample and optimistic; the test answers are the real check):", "",
              "| Method | Height MAE: agent / calibrated / keep_z (cm) | Weight MAE: agent / calibrated / keep_z (kg) |",
              "|---|---|---|"]
    for m, d in ms.items():
        c = d["calibrated"]
        lines.append(f"| {m} | {_p(c['height_mae_agent'], 2)} / {_p(c['height_mae_calibrated'], 2)} / {_p(c['height_mae_keep_z'], 2)} | "
                     f"{_p(c['weight_mae_agent'], 2)} / {_p(c['weight_mae_calibrated'], 2)} / {_p(c['weight_mae_keep_z'], 2)} |")
    lines += ["",
              "## 3. What do the tools cost?", "",
              "| Method | Forecasts | Median turns | Tool calls per forecast | Median output tokens | Median seconds | Height MAE (cm) |",
              "|---|---|---|---|---|---|---|"]
    for m, d in ms.items():
        c = d["cost"]
        lines.append(f"| {m} | {c['forecasts']} | {_p(c['median_turns'], 0)} | {_p(c['mean_tool_calls'])} | "
                     f"{_p(c['median_output_tokens'], 0)} | {_p(c['median_seconds'], 0)} | {_p(c['height_mae'], 2)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
