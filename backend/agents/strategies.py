"""Forecast strategies: variants of the forecast agent that change HOW it works, not which tools it has.

The tool tiers (agent.py, tools.py) answer "do tools help?" and stay frozen. A strategy answers "what does help?".
Every strategy runs the same model, loop, growth tools and tasks, so it is scored exactly like a tier.

recipe        tier-2 tools, the prompt spells out a method (current z -> target z with a reason -> convert with tools)
anchor        tier-2 tools, the prompt also shows the keep-percentile (keep_z) forecast to adjust only with a reason
pct           the agent answers with a CHANGE in z-score per target; code converts it to cm/kg (no arithmetic)
pct_bounded   as pct, but each change is limited to +/-PCT_CAP z (big moves off the percentile line were the
              main source of error in the dev pilot)
pct_retry     as pct, but a malformed answer (in the screen: a missing target age) gets its validation error back
              once and may be resubmitted; the frozen tiers never get this
pct_forced    as pct, but a run that would end without a usable answer (no submit, a malformed one, the last turn) gets
              one more model call whose reply is constrained to the answer's JSON schema, with every target age a
              required key (Ollama `format`; ToolAgent.forced_answer). Ollama only
pct_neutral   as pct_retry, but the prompt no longer names puberty as a reason to move: on test, 85-100% of pct_retry's
              moves at 9 y and older were upward although those children's z did not rise on average (the references
              already contain the average spurt). Only the background paragraph differs from pct_retry

SelfConsistentAgent wraps any agent: N independent answers, the median value per target and measure.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass

from agents.agent import SYSTEM_PROMPT, AgentResult, ForecastAgent, make_agent, match_target
from agents.error_codes import INVALID_FORECAST, is_infra_error, run_error
from agents.tools import TOOL_SPECS, tools_for_tier
from growth import growth_ref as gr
from growth.baselines import predict_baseline

PCT_CAP = 0.5   # pct_bounded: largest allowed change of z between the last visit and a target

RECIPE_RULES = """

Method (follow these steps in order):
1. Call compute_zscore for the child's most recent height and weight to find where the child is now.
2. Decide a target z-score for each requested age. Start from the current z-score: most children stay close to
   their own percentile line. Move away from it only for a reason you can state from the history (a steady trend
   over several visits, or the expected timing of the pubertal spurt), and keep such moves small.
3. Call value_from_zscore for EVERY requested age and measure to turn the target z-scores into cm and kg.
   Never convert z-scores to cm or kg in your head.
4. Call submit_forecast with those values. In the explanation, say whether you kept the child on their percentile
   line and, if not, why."""

ANCHOR_RULES = """

The user message also gives a reference forecast from a simple rule that keeps the child on their current
percentile line. This rule is hard to beat: most children stay close to their own percentile line. Use it as your
starting point. Change it only for a reason you can state from the history (a steady trend over several visits, or
the expected timing of the pubertal spurt), keep such changes small, and use the tools for any number you change.
In the explanation, say whether you kept the reference values and, if not, why."""

PCT_PROMPT = """You are a pediatric growth forecasting assistant.
You receive one child's sex, past measurements (age in months, height in cm, weight in kg) and the child's current
z-score (percentile position) for height and weight. You must forecast how the child's z-score will CHANGE between
the last visit and each requested future age. Code turns your z-scores into cm and kg with the WHO/CDC growth
references, so never write cm or kg values yourself.

Background you can rely on: healthy children usually track along their own centile line, so a change of 0 is the
usual answer; growth velocity changes with age (fast in infancy, slower in childhood, a pubertal spurt around 10-14
years for girls and 12-16 for boys), and early or late puberty moves a child's percentile temporarily.
Under 24 months the WHO standard applies (recumbent length), from 24 months the CDC 2000 reference applies.

Move away from 0 only for a reason you can state from the history (a steady trend over several visits, or the
expected timing of the pubertal spurt). Use the tools if they help you look at the history or at normal growth.
When you are done, call `submit_percentile_forecast` exactly once with one entry per requested target age.
Do not stop without calling `submit_percentile_forecast`."""

PCT_BACKGROUND = """Background you can rely on: healthy children usually track along their own centile line, so a change of 0 is the
usual answer; growth velocity changes with age (fast in infancy, slower in childhood, a pubertal spurt around 10-14
years for girls and 12-16 for boys), and early or late puberty moves a child's percentile temporarily.
Under 24 months the WHO standard applies (recumbent length), from 24 months the CDC 2000 reference applies.

Move away from 0 only for a reason you can state from the history (a steady trend over several visits, or the
expected timing of the pubertal spurt). Use the tools if they help you look at the history or at normal growth."""
PCT_NEUTRAL_BACKGROUND = """Background you can rely on: healthy children usually track along their own centile line, so a change of 0 is the
usual answer. The z-score already allows for normal growth at every age, including the average pubertal spurt, so age
alone is never a reason to change it: an average child stays at z change 0 through puberty. Around puberty a child's
percentile rises if they mature early and falls if they mature late, and the history rarely shows which, so a coming
spurt is not a reason to move up.
Under 24 months the WHO standard applies (recumbent length), from 24 months the CDC 2000 reference applies.

Move away from 0 only for a reason you can state from the history (a steady trend over several visits). Use the tools
if they help you look at the history or at normal growth."""
PCT_NEUTRAL_PROMPT = PCT_PROMPT.replace(PCT_BACKGROUND, PCT_NEUTRAL_BACKGROUND)

assert PCT_NEUTRAL_PROMPT != PCT_PROMPT

PCT_BOUND_RULE = "\n\nEach change must be between -{cap} and +{cap}; larger changes are cut to that limit."

_PCT_PRED = {
    "type": "object",
    "properties": {
        "target_age_months": {"type": "number"},
        "height_z_change": {"anyOf": [{"type": "number"}, {"type": "null"}],
                            "description": "Target height z minus current height z (null if height has no history)"},
        "weight_z_change": {"anyOf": [{"type": "number"}, {"type": "null"}],
                            "description": "Target weight z minus current weight z (null if weight has no history)"},
    },
    "required": ["target_age_months", "height_z_change", "weight_z_change"],
    "additionalProperties": False,
}
PCT_SUBMIT_SPEC = {
    "name": "submit_percentile_forecast",
    "description": ("Submit the final forecast as z-score changes from the child's current z-score. Call exactly once. "
                    "One entry per requested target age. 0 means the child stays on the same percentile line."),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "predictions": {"type": "array", "items": _PCT_PRED},
            "explanation": {"type": "string", "description": "2-4 sentences for a parent, in the requested language"},
        },
        "required": ["predictions", "explanation"],
        "additionalProperties": False,
    },
}
PCT_TOOLS = ("compute_zscore", "get_reference_curve")


@dataclass(frozen=True)
class Strategy:
    name: str
    description: str
    kind: str                 # "values": answers in cm/kg like the tiers; "pct": answers in z-score changes
    tier: int = 2             # tool tier for "values" strategies
    cap: float | None = None  # "pct" only: largest allowed |change| in z
    retries: int = 0          # invalid submissions the agent may fix after seeing the validation error
    forced: bool = False      # a last constrained-JSON answer instead of an invalid run (backends with forced_answers)
    prompt: str | None = None  # "pct" only: a system prompt other than PCT_PROMPT


STRATEGIES = {
    "recipe": Strategy("recipe", "tier-2 tools + a step-by-step method in the prompt", "values"),
    "anchor": Strategy("anchor", "tier-2 tools + the keep_z forecast shown as a starting point", "values"),
    "pct": Strategy("pct", "agent picks the z-score change, code converts it", "pct"),
    "pct_bounded": Strategy("pct_bounded", f"pct with each change capped at +/-{PCT_CAP} z", "pct", cap=PCT_CAP),
    "pct_retry": Strategy("pct_retry", "pct; a malformed answer gets its validation error back once", "pct", retries=1),
    "pct_forced": Strategy("pct_forced", "pct; a missing or malformed answer is asked for once more as schema-checked "
                           "JSON", "pct", forced=True),
    "pct_neutral": Strategy("pct_neutral", "pct_retry without puberty as a reason to move", "pct", retries=1,
                            prompt=PCT_NEUTRAL_PROMPT),
}


def current_z(sex: str, records: list[dict], measure: str) -> tuple[float, float] | None:
    """(age_months, z) of the child's latest measurement of `measure`, or None without one."""
    zs = gr.z_series(sex, records, measure)
    return zs[-1] if zs else None


def _fmt_z(z: float) -> str:
    return f"{z:+.2f} (percentile {statistics.NormalDist().cdf(z) * 100:.0f})"


def anchor_lines(sex: str, records: list[dict], target_ages: list[float]) -> str:
    lines = ["Reference forecast from the keep-percentile rule (the child stays on the current percentile line):"]
    for t in target_ages:
        h = predict_baseline("keep_z", sex, records, "height", t)
        w = predict_baseline("keep_z", sex, records, "weight", t)
        hs = f"height {h:.1f} cm" if h is not None else "height: no history"
        ws = f"weight {w:.2f} kg" if w is not None else "weight: no history"
        lines.append(f"- at {t:.1f} months: {hs}, {ws}")
    return "\n".join(lines)


def current_z_lines(sex: str, records: list[dict]) -> str:
    lines = ["Current z-scores (computed from the latest measurement of each):"]
    for m in ("height", "weight"):
        cz = current_z(sex, records, m)
        lines.append(f"- {m}: no measurement" if cz is None else f"- {m}: z = {_fmt_z(cz[1])} at {cz[0]:.1f} months")
    return "\n".join(lines)


def z_to_value(sex: str, age_months: float, measure: str, z: float) -> float:
    """Same safeguards as ridge_z: |z| <= 4, and below the LMS upper limit when L < 0 (growth_ref.forecast_value)."""
    return gr.forecast_value(sex, age_months, measure, max(-4.0, min(4.0, z)))


class StrategyAgent(ForecastAgent):
    """The forecast agent with a strategy's prompt, tools and output channel. Built on any provider's backend."""

    def __init__(self, backend, strategy: Strategy):
        super().__init__(backend, strategy.tier)
        self.strategy = strategy
        self.max_resubmits = strategy.retries
        self.forced_answer = strategy.forced
        if strategy.forced and backend is not None and not backend.forced_answers:
            raise ValueError(f"strategy {strategy.name} needs a backend with forced answers (Ollama), "
                             f"not {type(backend).__name__}")
        if strategy.kind == "pct":
            self.tools = [TOOL_SPECS[n] for n in PCT_TOOLS] + [PCT_SUBMIT_SPEC]
            self.submit_name = PCT_SUBMIT_SPEC["name"]
            self.system_prompt = (strategy.prompt or PCT_PROMPT) + (PCT_BOUND_RULE.format(cap=strategy.cap) if strategy.cap else "")
        else:
            self.tools = tools_for_tier(strategy.tier)
            self.system_prompt = SYSTEM_PROMPT + {"recipe": RECIPE_RULES, "anchor": ANCHOR_RULES}[strategy.name]

    def user_prompt(self, sex, records, target_ages, language):
        base = super().user_prompt(sex, records, target_ages, language)
        if self.strategy.name == "anchor":
            return base + "\n\n" + anchor_lines(sex, records, target_ages)
        if self.strategy.kind == "pct":
            return base + "\n\n" + current_z_lines(sex, records)
        return base

    def parse_submit(self, args, sex, records, target_ages, res: AgentResult):
        if self.strategy.kind != "pct":
            return super().parse_submit(args, sex, records, target_ages, res)
        preds = args.get("predictions")
        if not isinstance(preds, list) or not preds:
            return None, "no predictions"
        now = {m: current_z(sex, records, m) for m in ("height", "weight")}
        out, clipped, changes = [], 0, []
        for t in target_ages:
            p, vals = match_target(preds, t), {}
            if p is None:
                return None, f"missing target age {t}"
            for m, key in (("height", "height_cm"), ("weight", "weight_kg")):
                dz = p.get(f"{m}_z_change")
                if now[m] is None:
                    vals[key] = None
                    continue
                if not isinstance(dz, (int, float)):
                    return None, f"no {m}_z_change at {t}"
                if self.strategy.cap is not None and abs(dz) > self.strategy.cap:
                    dz, clipped = max(-self.strategy.cap, min(self.strategy.cap, dz)), clipped + 1
                changes.append(round(float(dz), 3))
                try:
                    vals[key] = z_to_value(sex, t, m, now[m][1] + dz)
                except gr.GrowthRefError as e:
                    return None, f"{m} at {t}: {e}"
            out.append({"target_age_months": t, **vals, **gr.categories(sex, t, vals["height_cm"], vals["weight_kg"])})
        res.extra.update({"z_changes": changes, "clipped": clipped})
        return out, None


class SelfConsistentAgent:
    """N independent answers from `make_one()`; the median value per target and measure. Valid when most answers are."""

    def __init__(self, make_one, n: int = 3):
        self.agents, self.n = [make_one() for _ in range(n)], n

    @property
    def model(self) -> str:
        return self.agents[0].model

    def forecast(self, sex, records, target_ages, language="English") -> AgentResult:
        runs = [a.forecast(sex, records, target_ages, language) for a in self.agents]
        res = AgentResult(valid=False, turns=sum(r.turns for r in runs), served_model=runs[0].served_model,
                          input_tokens=sum(r.input_tokens for r in runs), output_tokens=sum(r.output_tokens for r in runs),
                          seconds=round(sum(r.seconds for r in runs), 2),
                          tool_calls=[c for r in runs for c in r.tool_calls])
        ok = [r for r in runs if r.valid]
        res.extra = {"samples": self.n, "valid_samples": len(ok), "sample_errors": [r.error for r in runs if not r.valid]}
        infra = [r.error for r in runs if is_infra_error(r.error)]
        if len(ok) * 2 <= self.n:
            res.error = infra[0] if infra else (runs[0].error or run_error(INVALID_FORECAST, "most samples invalid"))
            return res
        preds = []
        for i, t in enumerate(target_ages):
            vals = {}
            for key in ("height_cm", "weight_kg"):
                xs = [r.predictions[i][key] for r in ok if r.predictions[i].get(key) is not None]
                vals[key] = statistics.median(xs) if xs else None
            preds.append({"target_age_months": t, **vals, **gr.categories(sex, t, vals["height_cm"], vals["weight_kg"])})
        res.valid, res.predictions, res.explanation = True, preds, ok[0].explanation
        return res


def make_strategy_agent(name: str):
    """A strategy agent on the configured provider (TINYTREND_PROVIDER, same rules as make_agent)."""
    strategy = STRATEGIES[name]
    return StrategyAgent(make_agent(tier=strategy.tier).backend, strategy)
