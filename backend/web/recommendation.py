"""The app's recommended forecast, read from results/recommendation.json (written by scripts/make_recommendation.py).

The config is the only link between the evaluation and the app. Without it the app recommends keep_z and shows no
range. A range is attached only when:
  - the forecast came from the configured method itself (never from a fallback);
  - an AI method ran on the evaluated model (same name and digest);
  - the target is 6 or 12 months after the last visit and does not cross the 24-month WHO/CDC switch;
  - the last visit is within a year of one of the study's cutoff ages;
  - the study group (age band, horizon, measure) has enough values (see evaluation/recommend.py).
Otherwise the card shows the forecast with no range and says why.

The app's forecast endpoint and the MCP server both build the recommended forecast from the functions here
(`servable_method`, `non_ai_forecast`, `card`), so the two always agree.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from evaluation import recommend as R   # the frozen selection and range rules (pure; no data, no fitting)
from growth import growth_ref as gr
from growth import ridge
from growth.baselines import baseline_forecast

ROOT = Path(__file__).resolve().parents[2]
_cache: dict = {}


def config_path() -> Path:
    return Path(os.environ.get("TINYTREND_RECOMMENDATION", ROOT / "results" / "recommendation.json"))


def load_config() -> dict | None:
    """The config, re-read when the file changes; None when it is missing or unreadable."""
    p = config_path()
    try:
        mtime = p.stat().st_mtime
    except OSError:
        return None
    if _cache.get("key") != (str(p), mtime):
        try:
            _cache.update(key=(str(p), mtime), cfg=json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            _cache.update(key=(str(p), mtime), cfg=None)
    return _cache["cfg"]


def recommended_method(cfg: dict | None, age: float | None = None) -> str:
    """The configured method; with a per-age config (cfg["by_age"]) the method of the age band of `age`."""
    if not cfg:
        return "keep_z"
    if age is not None and cfg.get("by_age"):
        band = _band(cfg, age)
        if band and band.get("method"):
            return band["method"]
    return cfg["method"]


def ridge_weights(cfg: dict | None) -> dict | None:
    r = (cfg or {}).get("ridge") or {}
    return r.get("weights") if r.get("feature_version") == ridge.FEATURE_VERSION else None


NON_AI = ("keep_z", ridge.METHOD)


def agent_tier(method: str) -> int | None:
    """3 for "agent_tier3"; None for any other method."""
    return int(method[-1]) if method.startswith("agent_tier") and method[-1].isdigit() else None


def servable_method(cfg: dict | None, age: float | None = None) -> str:
    """The configured method (for this age) if this code can run it (keep_z, ridge_z, an agent tier); keep_z otherwise
    (e.g. a strategy, which the app does not serve yet)."""
    m = recommended_method(cfg, age)
    return m if m in NON_AI or agent_tier(m) is not None else "keep_z"


def forecast_targets(last_age: float) -> list[float] | None:
    """The forecast ages, 6 and 12 months after the last visit; None when they go past the 20-year charts."""
    targets = [round(last_age + 6, 2), round(last_age + 12, 2)]
    return None if targets[-1] > gr.MAX_AGE_M else targets


def non_ai_forecast(method: str, sex: str, history: list[dict], targets: list[float],
                    cfg: dict | None) -> tuple[str, dict, str | None]:
    """(method used, forecast, notice). ridge_z uses the weights saved with the recommendation, the ones that were
    evaluated; without them it falls back to keep_z and says why (the app never fits a model while answering).
    Raises GrowthRefError when a measurement is outside the reference."""
    if method == ridge.METHOD:
        weights = ridge_weights(cfg)
        if weights is not None:
            return method, ridge.predict(weights, sex, history, targets), None
        notice = ("Showing the keep-percentile baseline instead: no ridge_z weights saved "
                  "(run scripts/make_recommendation.py).")
        return "keep_z", baseline_forecast("keep_z", sex, history, targets), notice
    return "keep_z", baseline_forecast("keep_z", sex, history, targets), None


def _band(cfg: dict, age: float) -> dict | None:
    b = R.band_of(age)
    return next((x for x in cfg["bands"] if tuple(x["ages_months"]) == b), None) if b else None


EXTREME_Z = 3.09   # beyond the 0.1st / 99.9th percentile the study has almost no children like this one
EXTREME_NOTE = ("is outside the 0.1st-99.9th percentile, where the study has almost no comparable children, so no range "
                "is shown; please talk to a doctor about this measurement")


def extreme_measures(sex: str, records: list[dict]) -> set[str]:
    """Measures whose latest value lies beyond the 0.1st or 99.9th percentile."""
    out = set()
    for m in gr.MEASURE_KEY:
        zs = gr.z_series(sex, records, m)
        if zs and abs(zs[-1][1]) > EXTREME_Z:
            out.add(m)
    return out


def ranges(cfg: dict | None, method_used: str, last_age: float, predictions: list[dict],
           served: dict | None = None, extreme: set[str] = frozenset()) -> tuple[list[dict] | None, str | None, dict | None]:
    """(per-target ranges, reason when there is none, evidence {n, children}). Each range entry:
    {"target_age_months", "height_cm": [lo, hi] | None, "weight_kg": [lo, hi] | None}."""
    if extreme == set(gr.MEASURE_KEY):
        return None, "the latest height and weight " + EXTREME_NOTE.replace("is outside", "are outside"), None
    if not cfg:
        return None, "no recommendation file yet (run scripts/make_recommendation.py)", None
    if method_used != recommended_method(cfg, last_age):
        return None, "the recommended method did not produce this forecast", None
    model = cfg.get("model")
    if model and (not served or served.get("model") != model["name"] or served.get("digest") != model["digest"]):
        return None, "the model running now is not the one that was evaluated", None
    if not R.near_study_age(last_age):
        return None, "the study has no forecasts from this age, so there is no measured error range", None
    band = _band(cfg, last_age)
    if band is None:
        return None, "the study has no forecasts from this age, so there is no measured error range", None
    out, missing, evid = [], [], {"n": 0, "children": 0}
    for p in predictions:
        t = p["target_age_months"]
        h = str(int(round(t - last_age)))
        entry = {"target_age_months": t, "height_cm": None, "weight_kg": None}
        crosses = (last_age < gr.SWITCH_AGE_M) != (t < gr.SWITCH_AGE_M)
        for m, key in gr.MEASURE_KEY.items():
            if m in extreme:
                continue
            g = band["range"][m].get(h) if h in ("6", "12") else None
            if crosses or not g or g["p10"] is None or p.get(key) is None:
                missing.append(f"{h} months")
                continue
            entry[key] = [round(p[key] + g["p10"], 2), round(p[key] + g["p90"], 2)]
            evid = {"n": max(evid["n"], g["n"]), "children": max(evid["children"], g["children"])}
        out.append(entry)
    if all(e["height_cm"] is None and e["weight_kg"] is None for e in out):
        if extreme:
            return None, "; ".join(f"the latest {m} " + EXTREME_NOTE for m in sorted(extreme)), None
        return None, "too few comparable study forecasts for this age and horizon", None
    notes = []
    if missing:
        notes.append("no range where the study had too few comparable forecasts (" + ", ".join(sorted(set(missing))) + ")")
    for m in sorted(extreme):
        notes.append(f"the latest {m} " + EXTREME_NOTE)
    note = "; ".join(notes) or None
    return out, note, evid


def ordinal(n: int) -> str:
    """1st, 2nd, 3rd, 4th, ..., 11th-13th, 21st, ..."""
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _ordinal(p: float) -> str:
    return ordinal(max(1, min(99, int(round(p)))))


def _pct(sex: str, age: float, measure: str, value: float | None) -> float | None:
    if value is None:
        return None
    try:
        return gr.compute_zscore(sex, age, measure, value)["percentile"]
    except gr.GrowthRefError:
        return None


def explain(name: str, sex: str, records: list[dict], predictions: list[dict], method: str) -> str | None:
    """One or two sentences from the z-scores (no model), naming the child rather than guessing a pronoun."""
    last = {}
    for r in records:
        for m, key in gr.MEASURE_KEY.items():
            if r.get(key) is not None:
                last[m] = (r["age_months"], r[key])
    now = {m: _pct(sex, a, m, v) for m, (a, v) in last.items()}
    now = {m: p for m, p in now.items() if p is not None}
    if not now or not predictions:
        return None
    parts = [f"the {_ordinal(now[m])} percentile for {m}" for m in ("height", "weight") if m in now]
    first = f"{name} is near {' and '.join(parts)}."
    if method == "keep_z":
        return first + " The forecast keeps " + ("both measures" if len(now) == 2 else "this") + \
            " on the same percentile line, which is what most children do."
    end = predictions[-1]
    later = [(m, _pct(sex, end["target_age_months"], m, end.get(key))) for m, key in gr.MEASURE_KEY.items() if m in now]
    later = [f"about the {_ordinal(p)} for {m}" for m, p in later if p is not None]
    if method == ridge.METHOD:
        return first + " The forecast follows a small statistical model of how percentiles drifted for children in" \
            " the study with similar recent growth" + (f" ({', '.join(later)} in a year)." if later else ".")
    return first + (f" The AI forecast puts {name} at {', '.join(later)} in a year." if later else "")


def card(cfg: dict | None, name: str, sex: str, history: list[dict], method_used: str, last_age: float,
         predictions: list[dict], served: dict | None = None) -> dict:
    """What the recommended forecast shows besides the values: the measured range (or why there is none), the
    evidence behind it, and a plain-language summary."""
    rng, note, evid = ranges(cfg, method_used, last_age, predictions, served, extreme=extreme_measures(sex, history))
    return {"ranges": rng, "range_note": note, "range_evidence": evid, "coverage": (cfg or {}).get("coverage"),
            "test_children": (cfg or {}).get("test_children"),
            "summary": explain(name, sex, history, predictions, method_used)}
