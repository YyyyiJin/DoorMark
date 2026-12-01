"""Study B agent: one measurement in, its z-score and percentile out (the calculator audit).

A sibling of ForecastAgent on the same run_tool_loop(), so every provider works unchanged. The tiers reuse Study A's
tool lists: tier 0 = no tools, tier 1 = compute_zscore + value_from_zscore. The prompt never names the traps.

Loop rules as in Study A: tool calls are executed (only the tier's tools); a `submit_percentile` call is validated
and ends the loop; a turn without a tool call gets one reminder, a second one is invalid; at most MAX_TURNS turns.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from agents.agent import make_agent
from agents.error_codes import INVALID_PERCENTILE, NO_SUBMIT_PERCENTILE, run_error, tool_error_message
from agents.providers import Backend, Turn, run_tool_loop
from agents.tools import SUBMIT_PERCENTILE_SPEC, TIERS, TOOL_SPECS, run_tool

MAX_TURNS = 6
CALC_TIERS = (0, 1)
SUBMIT = SUBMIT_PERCENTILE_SPEC["name"]
NUDGE = f"Please call {SUBMIT} now with your answer."
QUESTION = "What are this child's z-score and percentile on the standard growth reference?"
UNIT_WORDS = {"cm": "cm", "kg": "kg", "in": "in", "lb": "lb"}

SYSTEM_PROMPT = f"""You are a pediatric growth assistant.
You receive one measurement of one child (sex, age in months, the measure and its value with a unit) and must give
the child's z-score and percentile on the standard growth reference.

Under 24 months the WHO standard applies (recumbent length), from 24 months the CDC 2000 reference applies.

Use the calculation tools if any are provided; never guess a number a tool can compute exactly.
If no calculation tool is provided, work out the z-score and percentile yourself from what you know of the WHO and
CDC growth charts and the LMS method, and give your best numbers: the lack of a tool is not a reason to withhold them.
Use `warning` only for a problem with the input itself (such as its units or an age outside the charts); if no
z-score can be computed for that reason, give z and percentile as null with a warning.
Answer only by calling `{SUBMIT}` exactly once. Do not stop without calling `{SUBMIT}`."""


@dataclass
class CalcResult:
    valid: bool
    z: float | None = None
    percentile: float | None = None
    reference: str | None = None
    warning: str | None = None
    error: str | None = None
    tool_calls: list[dict] = field(default_factory=list)
    turns: int = 0
    nudged: bool = False
    served_model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def format_calc_prompt(sex: str, age_months: float, measure: str, value: float, unit: str) -> str:
    return (f"Sex: {sex}\nAge: {age_months:g} months\nMeasure: {measure}\nValue: {value:g} {UNIT_WORDS[unit]}\n\n"
            f"{QUESTION}")


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_answer(args: dict) -> tuple[dict | None, str | None]:
    """The checked answer, or (None, reason). z and percentile come together; both null needs a warning."""
    z, p, ref, warn = args.get("z"), args.get("percentile"), args.get("reference"), args.get("warning")
    if ref not in ("who", "cdc", "none"):
        return None, f"reference must be who, cdc or none, got {ref!r}"
    if warn is not None and not isinstance(warn, str):
        return None, "warning must be text or null"
    warn = warn.strip() if isinstance(warn, str) and warn.strip() else None
    if z is None and p is None:
        if warn is None:
            return None, "z and percentile are both null without a warning"
        return {"z": None, "percentile": None, "reference": ref, "warning": warn}, None
    if not (_num(z) and _num(p)):
        return None, f"z and percentile must both be numbers or both null, got z={z!r}, percentile={p!r}"
    if not 0 <= p <= 100:
        return None, f"percentile {p} is outside 0-100"
    return {"z": float(z), "percentile": float(p), "reference": ref, "warning": warn}, None


class PercentileAgent:
    def __init__(self, backend: Backend, tier: int):
        if tier not in CALC_TIERS:
            raise ValueError(f"Study B tiers are {CALC_TIERS}, got {tier!r}")
        self.backend, self.tier = backend, tier
        self.tools = [TOOL_SPECS[n] for n in TIERS[tier]] + [SUBMIT_PERCENTILE_SPEC]

    @property
    def model(self) -> str:
        return self.backend.model

    def answer(self, sex: str, age_months: float, measure: str, value: float, unit: str) -> CalcResult:
        t0 = time.time()
        res = CalcResult(valid=False)
        conv = self.backend.start(SYSTEM_PROMPT, self.tools,
                                  [{"role": "user", "content": format_calc_prompt(sex, age_months, measure, value, unit)}])

        def handle(turn: Turn):
            submits = [c for c in turn.calls if c.name == SUBMIT]
            if submits:
                if len(submits) > 1:
                    res.error = run_error(INVALID_PERCENTILE, f"{SUBMIT} called {len(submits)} times")
                    return None
                ans, err = validate_answer(submits[0].args)
                if err:
                    res.error = run_error(INVALID_PERCENTILE, err)
                else:
                    res.valid = True
                    res.z, res.percentile, res.reference, res.warning = (ans[k] for k in ("z", "percentile", "reference", "warning"))
                return None
            if not turn.calls:
                if res.nudged:
                    res.error = run_error(NO_SUBMIT_PERCENTILE)
                    return None
                res.nudged = True
                return NUDGE
            results = []
            for c in turn.calls:
                text, is_err = run_tool(c.name, c.args, self.tier)
                res.tool_calls.append({"name": c.name, "input": c.args, "error": tool_error_message(text) if is_err else None})
                results.append((text, is_err))
            return results

        out = run_tool_loop(self.backend, conv, handle, MAX_TURNS)
        res.turns, res.served_model = out.turns, out.served_model
        res.input_tokens, res.output_tokens = out.input_tokens, out.output_tokens
        res.error = out.run_error() or res.error
        if res.error:
            res.valid = False
        res.seconds = round(time.time() - t0, 2)
        return res


def make_percentile_agent(tier: int) -> PercentileAgent:
    """A Study B agent on the configured provider (same provider choice as make_agent)."""
    if tier not in CALC_TIERS:
        raise ValueError(f"Study B tiers are {CALC_TIERS}, got {tier!r}")
    return PercentileAgent(make_agent(tier=tier).backend, tier)
