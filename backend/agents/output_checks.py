"""Code checks on a forecast agent's answer, beyond the form check in agent.py: shared by the app and the analyses.

1. Explanation claims. The agent's explanation for parents often states percentiles ("147.5 cm (69th
   percentile)", "near the 50th percentile for weight"). `check_explanation` checks each claim against the growth
   formula:
     - attached to a value ("147.5 cm (69th percentile)"): the value's real percentile at the child's current age or a
       target age must be within TOL_POINT points (TOL_SIDE for "above"/"below");
     - free-standing ("near the 50th percentile for height"): it must match the child's current or forecast
       percentile for the measure the sentence names (any measure when it names none), within the same tolerances;
       a range ("50th-97th percentile") must contain one of them.
   A claim no reading supports is "unsupported". The check is lenient (any age, any matching measure), so it misses
   some wrong claims but rarely flags a right one. evaluation/scripts/agent_analysis.py measures how often this happens; the
   app marks such claims in the text a parent reads.

2. Move limit. `limit_moves` pulls a forecast that moves the child more than MOVE_LIMIT_Z off their current
   percentile line (keep_z's forecast) back to that limit, in z, converted to cm/kg by the growth formula. On the dev
   pilot the agent moved children about 3x too far, and capping at 0.5 lowered every tier's error without making it
   beat keep_z. The test run agrees: per unit of the agent's move the child really moved 0.09-0.19 (tier 2: 0.11),
   and on its big moves the agent got the direction right only 59-66% of the time (evaluation/analysis/agent/test).
   App only: the study's agent tiers are never capped.
"""
from __future__ import annotations

import re
from types import SimpleNamespace

from growth import growth_ref as gr
from growth.baselines import baseline_forecast

TOL_POINT, TOL_SIDE = 5.0, 2.0
MOVE_LIMIT_Z = 0.5   # = BIG_Z in evaluation/scripts/agent_analysis.py, fixed before any test answer was analysed

_SIDE = r"above|below|over|under|exceeds?|exceeding|greater than|higher than|more than|less than|lower than|beneath"
PCT = r"(\d{1,2}(?:\.\d+)?)(?:st|nd|rd|th)?\s*(?:percentile|centile)"
ATTACHED = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*(cm|kg)\b[^()]{0,30}?\(\s*(?:~|about|approx\.?|approximately|around|"
                      r"near|at|the)?\s*(?:(" + _SIDE + r")\s+)?(?:the\s+)?" + PCT, re.I)
RANGE = re.compile(r"(\d{1,2})(?:st|nd|rd|th)?\s*(?:-|–|to|and)\s*(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s*"
                   r"(?:percentile|centile)", re.I)
FREE = re.compile(r"(?:(" + _SIDE + r")\s+(?:the\s+)?)?" + PCT, re.I)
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
    """Every percentile claim in the text with its verdict. task: .sex, .history, .target_ages."""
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


def explanation_report(text: str | None, sex: str, history: list[dict], predictions: list[dict]) -> dict:
    """For the app: how many percentile claims the explanation makes and which ones the formula does not support."""
    if not text:
        return {"claims": 0, "unsupported": []}
    task = SimpleNamespace(sex=sex, history=history, target_ages=[p["target_age_months"] for p in predictions])
    preds = {}
    for p in predictions:
        preds[(p["target_age_months"], "height")] = p.get("height_cm")
        preds[(p["target_age_months"], "weight")] = p.get("weight_kg")
    claims = check_explanation(text, task, preds)
    return {"claims": len(claims), "unsupported": [c["text"] for c in claims if not c["ok"]]}


def limit_moves(sex: str, history: list[dict], predictions: list[dict],
                limit: float = MOVE_LIMIT_Z) -> tuple[list[dict], list[dict]]:
    """(predictions with every move off the percentile line capped at `limit` z, the changes made)."""
    targets = [p["target_age_months"] for p in predictions]
    keep = baseline_forecast("keep_z", sex, history, targets)["predictions"]
    out, changes = [], []
    for p, k in zip(predictions, keep):
        p, t, changed = dict(p), p["target_age_months"], False
        for measure, key, nd in (("height", "height_cm", 1), ("weight", "weight_kg", 2)):
            v, kv = p.get(key), k.get(key)
            if v is None or kv is None:
                continue
            try:
                move = gr.compute_zscore(sex, t, measure, v)["z"] - gr.compute_zscore(sex, t, measure, kv)["z"]
                if abs(move) <= limit:
                    continue
                kz = gr.compute_zscore(sex, t, measure, kv)["z"]
                new = round(gr.value_from_zscore(sex, t, measure, kz + (limit if move > 0 else -limit))["value"], nd)
            except gr.GrowthRefError:
                continue
            changes.append({"target_age_months": t, "measure": measure, "original": v, "capped": new,
                            "move_z": round(move, 2)})
            p[key], changed = new, True
        if changed:   # the agent's own categories describe the uncapped values
            p.update(gr.categories(sex, t, p.get("height_cm"), p.get("weight_kg")))
        out.append(p)
    return out, changes
