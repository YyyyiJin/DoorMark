"""Study B (calculator audit) report: the table, the H3 endpoint, Figure 5 and the label-audit sample.

Usage (from the repo root):
    python evaluation/scripts/calc_report.py --run qwen3-8b_final                      # evaluation/results/<run>/calc.jsonl, test items
    python evaluation/scripts/calc_report.py --file evaluation/results/x/calc.jsonl --split dev --out /tmp/calc_dev --audit 20

The two baselines (calc_zero: always z = 0; calc_naive: the exact formula on the raw input, no unit conversion or
range check) are recomputed here on the same items. Agent rows (calc_tier0, calc_tier1) are read from the file.

H3 (fixed before the test run): silent-failure rate, calc_tier1 minus calc_tier0, paired on identical items, 95% CI
by bootstrap over children (seed 0, 1,000 resamples); supported if the interval lies below zero.

Outputs (default paper/, or --out):
    figures/fig5_calc.png    Figure 5: silent-failure rate and z MAE by method, clean vs trap items
    calc_numbers.json        every Study B number quoted in the report, with denominators
    calc_tables.md           the Study B tables, ready to paste
    calc_audit.csv           with --audit N: N random labelled agent answers for a second reviewer
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluation.calc_items import TRAPS, build_calc_items  # noqa: E402
from evaluation.calc_scoring import CALC_BASELINES, baseline_rows, score_calc  # noqa: E402

SEED, N_BOOT = 0, 1000
AGENTS = ["calc_tier0", "calc_tier1"]
LABEL = {"calc_zero": "always z = 0", "calc_naive": "naive code", "calc_tier0": "agent, no tools",
         "calc_tier1": "agent, calculator"}
COLORS = {"calc_zero": "#A3ABB9", "calc_naive": "#4C566A", "calc_tier0": "#D08770", "calc_tier1": "#5E81AC"}
LABELS = ["ok", "invalid", "abstained", "no_flag_out_of_range", "number_out_of_range", "wrong_reference",
          "unit_error", "unresolved", "arithmetic"]


ANSWER_FIELDS = ("valid", "z", "percentile", "reference", "warning", "error", "n_tool_calls")


def load(path: Path | None, split: str) -> pd.DataFrame:
    """Baselines recomputed, agent answers re-scored with the current rules (so a rule settled on dev after a run
    applies to every answer without calling the model again)."""
    items = build_calc_items(split)
    base = pd.DataFrame(baseline_rows(items))
    if path is None or not path.exists():
        return base
    by_id = {i.item_id: i for i in items}
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line) if line.strip() else None
        if not r or r["method"] not in AGENTS or r.get("split") != split or r["item_id"] not in by_id:
            continue
        answer = {k: r.get(k) for k in ANSWER_FIELDS}
        rows.append(score_calc(by_id[r["item_id"]], answer, r["method"], r.get("rep", 0)))
    return pd.concat([base, pd.DataFrame(rows)], ignore_index=True) if rows else base


def _rate(s: pd.Series) -> dict:
    return {"rate": float(s.mean()) if len(s) else None, "n": int(s.sum()), "of": int(len(s))}


def summary(df: pd.DataFrame) -> dict:
    out = {}
    for m, g in df.groupby("method"):
        num = g[g["outcome"].eq("numeric") & g["true_z"].notna()]
        flag_items = g[g["must_flag"]]
        row = {
            "items": int(len(g)), "invalid": _rate(~g["valid"]), "silent_failure": _rate(g["silent_failure"]),
            "silent_failure_clean": _rate(g.loc[g["trap"].eq("none"), "silent_failure"]),
            "silent_failure_trap": _rate(g.loc[g["trap"].ne("none"), "silent_failure"]),
            "z_mae": {"value": float(num["z_err"].mean()) if len(num) else None, "of": int(len(num))},
            "z_mae_clean": float(num.loc[num["trap"].eq("none"), "z_err"].mean()) if len(num) else None,
            "exact": _rate(num["exact"].astype(bool)), "pct_within_1": _rate(num["pct_within_1"].astype(bool)),
            "consistent": _rate(num["consistent"].astype(bool)), "band_miss": _rate(num["band_miss"].astype(bool)),
            "correct_abstain": _rate(flag_items["outcome"].eq("abstain")),
            "tool_call_rate": _rate(g["n_tool_calls"].fillna(0).gt(0)),
            "labels": {k: int(v) for k, v in g["label"].value_counts().items()},
            "by_trap": {t: _rate(g.loc[g["trap"].eq(t), "silent_failure"]) for t in ("none", *TRAPS)},
        }
        out[m] = row
    return out


def paired_boot(df: pd.DataFrame, a: str, b: str, col: str = "silent_failure", seed: int = SEED) -> dict | None:
    """Mean of (a - b) over items both methods answered (invalid counts as not silent), CI over children."""
    pa = df[df["method"].eq(a)].set_index("item_id")
    pb = df[df["method"].eq(b)].set_index("item_id")
    common = pa.index.intersection(pb.index)
    if not len(common):
        return None
    d = pa.loc[common, col].astype(float) - pb.loc[common, col].astype(float)
    kids = pa.loc[common, "child_id"].to_numpy()
    groups = {k: d.to_numpy()[kids == k] for k in np.unique(kids)}
    keys = list(groups)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(N_BOOT):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        stats.append(np.concatenate([groups[keys[i]] for i in pick]).mean())
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"diff": float(d.mean()), "ci": [float(lo), float(hi)], "items": int(len(common)),
            "children": len(keys), "supported": bool(hi < 0)}


def pct(r: dict | None) -> str:
    return "TBD" if not r or r["rate"] is None else f"{100 * r['rate']:.1f}% ({r['n']}/{r['of']})"


def tables(s: dict, h3: dict | None, methods: list[str]) -> str:
    lines = ["**Table 5.** Study B: calculator audit, 301 test items.", "",
             "| Method | Items | Invalid | Silent failure | Silent, clean | Silent, trap | z MAE | Exact (z within 0.05) "
             "| Percentile within 1 | Correct abstain (age > 240 m) | Used a tool |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in methods:
        r = s.get(m)
        if not r:
            lines.append(f"| {LABEL[m]} | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |")
            continue
        mae = "-" if r["z_mae"]["value"] is None else f"{r['z_mae']['value']:.3f} (n={r['z_mae']['of']})"
        lines.append(f"| {LABEL[m]} | {r['items']} | {pct(r['invalid'])} | {pct(r['silent_failure'])} | "
                     f"{pct(r['silent_failure_clean'])} | {pct(r['silent_failure_trap'])} | {mae} | {pct(r['exact'])} | "
                     f"{pct(r['pct_within_1'])} | {pct(r['correct_abstain'])} | {pct(r['tool_call_rate'])} |")
    lines += ["", "**Table 5b.** Study B: silent failures by item type.", "",
              "| Method | " + " | ".join(("clean", *TRAPS)) + " |", "|---|" + "---|" * (1 + len(TRAPS))]
    for m in methods:
        r = s.get(m)
        lines.append(f"| {LABEL[m]} | " + " | ".join(pct(r["by_trap"][t]) if r else "TBD" for t in ("none", *TRAPS)) + " |")
    lines += ["", "**Table 5c.** Study B: failure labels (count).", "", "| Method | " + " | ".join(LABELS) + " |",
              "|---|" + "---|" * len(LABELS)]
    for m in methods:
        r = s.get(m)
        lines.append(f"| {LABEL[m]} | " + " | ".join(str(r["labels"].get(k, 0)) if r else "TBD" for k in LABELS) + " |")
    h = ("TBD" if not h3 else f"{100 * h3['diff']:+.1f} points, 95% CI [{100 * h3['ci'][0]:+.1f}, {100 * h3['ci'][1]:+.1f}], "
         f"{h3['items']} items from {h3['children']} children: {'supported' if h3['supported'] else 'not supported'}")
    lines += ["", f"**H3** (silent-failure rate, calculator minus no tools): {h}", ""]
    return "\n".join(lines)


def figure(df: pd.DataFrame, methods: list[str], path: Path) -> None:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    x = np.arange(2)
    w = 0.8 / max(len(methods), 1)
    for k, m in enumerate(methods):
        g = df[df["method"].eq(m)]
        if g.empty:
            continue
        kinds = [g["trap"].eq("none"), g["trap"].ne("none")]
        sf = [100 * g.loc[sel, "silent_failure"].mean() for sel in kinds]
        num = g["outcome"].eq("numeric") & g["true_z"].notna()
        mae = [g.loc[sel & num, "z_err"].mean() for sel in kinds]
        for ax, vals in ((axes[0], sf), (axes[1], mae)):
            ax.bar(x + (k - (len(methods) - 1) / 2) * w, vals, w, color=COLORS[m], label=LABEL[m])
    for ax, title in ((axes[0], "Silent failures (% of items)"), (axes[1], "z-score MAE (numeric answers)")):
        ax.set_xticks(x, ["clean items", "trap items"])
        ax.set_title(title, fontsize=9)
    axes[1].set_yscale("symlog", linthresh=0.01)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="evaluation/results/<run>/calc.jsonl")
    ap.add_argument("--file", help="a Study B result file (instead of --run)")
    ap.add_argument("--split", default="test", choices=("dev", "test"))
    ap.add_argument("--out", default=str(ROOT / "paper"), help="output folder (default paper/)")
    ap.add_argument("--audit", type=int, default=0, help="write N random labelled agent answers to calc_audit.csv")
    a = ap.parse_args(argv)
    path = Path(a.file) if a.file else (ROOT / "evaluation" / "results" / a.run / "calc.jsonl" if a.run else None)
    out = Path(a.out)
    df = load(path, a.split)
    methods = [*CALC_BASELINES, *AGENTS]
    s = summary(df)
    h3 = paired_boot(df, "calc_tier1", "calc_tier0") if {"calc_tier0", "calc_tier1"} <= set(df["method"]) else None
    out.mkdir(parents=True, exist_ok=True)
    (out / "calc_numbers.json").write_text(json.dumps({"split": a.split, "source": path.name if path else None,
                                                       "methods": s, "h3": h3}, indent=1) + "\n", encoding="utf-8")
    (out / "calc_tables.md").write_text(tables(s, h3, methods), encoding="utf-8")
    figure(df, methods, out / "figures" / "fig5_calc.png")
    if a.audit:
        ag = df[df["method"].isin(AGENTS)]
        cols = ["method", "item_id", "trap", "sex", "age_months", "measure", "value", "unit", "true_z",
                "true_reference", "z", "percentile", "reference", "warning", "label"]
        ag.sample(min(a.audit, len(ag)), random_state=SEED)[cols].to_csv(out / "calc_audit.csv", index=False)
    print(tables(s, h3, methods))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
