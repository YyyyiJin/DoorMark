"""Fills the report's number slots from the result files, so no number is typed by hand.

paper/report.md holds slots like {{mae:agent_tier2:height:12}}. evaluation/scripts/build_paper.py fills them from
paper/numbers.json (evaluation/scripts/paper_results.py) and paper/calc_numbers.json (evaluation/scripts/calc_report.py); a slot whose
number is not there yet becomes a highlighted [[TBD: slot]]. Sentences that need judgment (which "CHOOSE ONE" option
the numbers support) stay [[TBD ...]] for a person to write.

    python evaluation/scripts/fill_numbers.py            # every slot in the report with its value, or "missing"
    python evaluation/scripts/fill_numbers.py --sheet    # also write paper/numbers_sheet.md (for the slides and the app text)

Slots (method = keep_z, agent_tier0, ...; measure = height | weight; h = 6 | 12):
    mae:<method>:<measure>:<h>              MAE (cm or kg), test split
    bias:<method>:<measure>:<h>             mean signed error
    ctl:<crossing|noise|shuffled>:<method>:<measure>:<h>        MAE in a control run
    ctlbias:<crossing|noise|shuffled>:<method>:<measure>:<h>    bias in a control run
    pair:<a>:<b>:<measure>:<h>:<d|lo|hi>    paired difference a minus b and its 95% CI
    primary:<H1|H2>:<measure>:<d|lo|hi|half>   the primary endpoints (pooled over horizons); half = CI half-width
    invalid:<method>                        % of forecasts that were invalid
    tools:<method>                          mean tool calls per forecast
    calc:<method>:<metric>                  Study B rate in % (silent_failure, silent_failure_trap, exact, ...)
    calc:<method>:by_trap:<trap>            Study B silent-failure rate in % on one item type (imperial, boundary, ...)
    h3:<d|lo|hi>                            H3 difference in percentage points and its CI
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "paper"
SLOT = re.compile(r"\{\{([A-Za-z0-9_:|]+)\}\}")
MINUS = "−"


def _signed(v: float, nd: int = 2) -> str:
    s = f"{v:+.{nd}f}"
    return s.replace("-", MINUS)


def _row(rows: list[dict], **want) -> dict | None:
    for r in rows or []:
        if all(str(r.get(k)) == str(v) for k, v in want.items()):
            return r
    return None


def resolve(slot: str, nums: dict, calc: dict) -> str | None:
    """The slot's text, or None when its number is not in the result files (yet)."""
    kind, *a = slot.split(":")
    try:
        if kind in ("mae", "bias"):
            m, meas, h = a
            r = _row(nums.get("summary"), method=m, measure=meas, horizon_m=h)
            return None if r is None or r.get("MAE") is None else (
                f"{r['MAE']:.2f}" if kind == "mae" else _signed(r["bias"]))
        if kind in ("ctl", "ctlbias"):
            run, m, meas, h = a
            r = _row(nums.get(run), method=m, measure=meas, horizon_m=h)
            return None if r is None or r.get("MAE") is None else (
                f"{r['MAE']:.2f}" if kind == "ctl" else _signed(r["bias"]))
        if kind == "pair":
            x, y, meas, h, f = a
            r = _row(nums.get("paired"), a=x, b=y, measure=meas, horizon_m=h)
            return None if r is None else _signed(r[{"d": "mean_diff", "lo": "CI_low", "hi": "CI_high"}[f]])
        if kind == "primary":
            which, meas, f = a
            key = next((k for k in (nums.get("primary") or {}) if k.startswith(which + " ")), None)
            r = ((nums.get("primary") or {}).get(key) or {}).get(meas) if key else None
            if not r:
                return None
            if f == "half":
                return f"{(r['CI_high'] - r['CI_low']) / 2:.2f}"
            return _signed(r[{"d": "mean_diff", "lo": "CI_low", "hi": "CI_high"}[f]])
        if kind == "invalid":
            v = (nums.get("validity") or {}).get(a[0])
            return None if not v else f"{100 * (1 - v['valid_forecasts']):.1f}"
        if kind == "tools":
            r = _row(nums.get("tool_usage"), method=a[0])
            return None if r is None else f"{r['mean_tool_calls']:.1f}"
        if kind == "calc":
            m, metric, *trap = a
            r = ((calc.get("methods") or {}).get(m) or {}).get(metric)
            if trap:
                r = (r or {}).get(*trap)
            return None if not r or r.get("rate") is None else f"{100 * r['rate']:.1f}"
        if kind == "h3":
            h3 = calc.get("h3")
            if not h3:
                return None
            v = {"d": h3["diff"], "lo": h3["ci"][0], "hi": h3["ci"][1]}[a[0]]
            return _signed(100 * v, 1)
    except (KeyError, ValueError, TypeError):
        raise ValueError(f"malformed slot {{{{{slot}}}}}") from None
    raise ValueError(f"unknown slot kind in {{{{{slot}}}}}")


def load(paper: Path = P) -> tuple[dict, dict]:
    read = lambda n: json.loads((paper / n).read_text(encoding="utf-8")) if (paper / n).exists() else {}
    calc = read("calc_numbers.json")
    if calc and calc.get("split") != "test":   # a dev audit must never fill the report
        calc = {}
    return read("numbers.json"), calc


def fill(md: str, nums: dict, calc: dict) -> tuple[str, list[str]]:
    """(text with every slot filled or marked [[TBD: slot]], the slots still missing)."""
    missing = []

    def sub(m):
        v = resolve(m.group(1), nums, calc)
        if v is None:
            missing.append(m.group(1))
            return f"[[TBD: {m.group(1)}]]"
        return v
    return SLOT.sub(sub, md), missing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", action="store_true", help="write paper/numbers_sheet.md")
    a = ap.parse_args(argv)
    nums, calc = load()
    md = (P / "report.md").read_text(encoding="utf-8")
    slots = list(dict.fromkeys(SLOT.findall(md)))
    rows = [(s, resolve(s, nums, calc)) for s in slots]
    for s, v in rows:
        print(f"{s:55s} {v if v is not None else 'missing'}")
    n_missing = sum(v is None for _, v in rows)
    print(f"\n{len(rows) - n_missing} of {len(rows)} slots filled; "
          f"{len(re.findall(r'\[\[(?:TBD|CHOOSE)', md))} sentences still need a person ([[TBD ...]] / [[CHOOSE ONE ...]])")
    if a.sheet:
        (P / "numbers_sheet.md").write_text(
            "# Report numbers (from evaluation/scripts/fill_numbers.py; do not edit by hand)\n\n| Slot | Value |\n|---|---|\n"
            + "".join(f"| `{s}` | {v if v is not None else 'missing'} |\n" for s, v in rows), encoding="utf-8")
        print(f"wrote {P / 'numbers_sheet.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
