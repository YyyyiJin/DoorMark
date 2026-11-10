"""LLM growth-forecast agent (Claude, manual tool-use loop).

The same agent runs at every ablation tier. Only the tool list changes:
model, system prompt, user prompt format, and output channel (`submit_forecast`) stay fixed.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import anthropic

from tools import TIERS, run_tool, tools_for_tier

DEFAULT_MODEL = os.environ.get("TINYTREND_MODEL", "claude-opus-5-5")
DEFAULT_EFFORT = os.environ.get("TINYTREND_EFFORT", "medium")
MAX_TURNS = 12

SYSTEM_PROMPT = """You are a pediatric growth forecasting assistant.
You receive one child's sex and past measurements (age in months, height in cm, weight in kg) and must forecast
height and weight at the requested future ages.

Background you can rely on: healthy children usually track along their own centile line; growth velocity changes
with age (fast in infancy, slower in childhood, a pubertal spurt around 10-14 years for girls and 12-16 for boys).
Under 24 months the WHO standard applies (recumbent length), from 24 months the CDC 2000 reference applies.

Use the calculation tools if any are provided; never guess a number a tool can compute exactly.
When you are done, call `submit_forecast` exactly once with one entry per requested target age.
Do not stop without calling `submit_forecast`."""


@dataclass
class AgentResult:
    valid: bool
    predictions: list[dict] = field(default_factory=list)
    explanation: str | None = None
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


def format_user_prompt(sex: str, records: list[dict], target_ages: list[float], language: str = "English") -> str:
    lines = ["age_months | height_cm | weight_kg"]
    for r in sorted(records, key=lambda r: r["age_months"]):
        h = "" if r.get("height_cm") in (None, "") else f"{r['height_cm']:.1f}"
        w = "" if r.get("weight_kg") in (None, "") else f"{r['weight_kg']:.2f}"
        lines.append(f"{r['age_months']:.1f} | {h} | {w}")
    targets = ", ".join(f"{t:.1f}" for t in target_ages)
    return (f"Sex: {sex}\nMeasurement history (blank = not measured):\n" + "\n".join(lines) +
            f"\n\nForecast height_cm and weight_kg at these ages (months): {targets}.\n"
            f"Write the explanation in {language}.")


def _validate(inp: dict, target_ages: list[float]) -> tuple[list[dict] | None, str | None]:
    preds = inp.get("predictions")
    if not isinstance(preds, list) or not preds:
        return None, "no predictions"
    out = []
    for t in target_ages:
        match = [p for p in preds if isinstance(p, dict) and isinstance(p.get("target_age_months"), (int, float))
                 and abs(p["target_age_months"] - t) <= 0.6]
        if not match:
            return None, f"missing target age {t}"
        p = dict(match[0])
        h, w = p.get("height_cm"), p.get("weight_kg")
        if not isinstance(h, (int, float)) or not (30 <= h <= 230):
            return None, f"implausible height {h!r} at {t}"
        if not isinstance(w, (int, float)) or not (1 <= w <= 250):
            return None, f"implausible weight {w!r} at {t}"
        p["target_age_months"] = t
        out.append(p)
    return out, None


class GrowthAgent:
    def __init__(self, tier: int = 2, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT,
                 use_fallbacks: bool = False, client=None):
        if tier not in TIERS:
            raise ValueError(f"tier must be one of {list(TIERS)}")
        self.tier, self.model, self.effort, self.use_fallbacks = tier, model, effort, use_fallbacks
        self.client = client or anthropic.Anthropic(max_retries=4)
        self.tools = tools_for_tier(tier)

    def _create(self, messages: list[dict]):
        kwargs = dict(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=self.tools,
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
        )
        if self.use_fallbacks:
            # Server-side refusal fallback: on a policy decline the API re-runs the request on another model.
            # Off in the evaluation so every scored answer comes from the model under test.
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"
        return self.client.beta.messages.create(**kwargs)

    def forecast(self, sex: str, records: list[dict], target_ages: list[float], language: str = "English") -> AgentResult:
        t0 = time.time()
        res = AgentResult(valid=False)
        messages: list[dict] = [{"role": "user", "content": format_user_prompt(sex, records, target_ages, language)}]
        try:
            for _ in range(MAX_TURNS):
                resp = self._create(messages)
                res.turns += 1
                res.served_model = getattr(resp, "model", None)
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    res.input_tokens += getattr(usage, "input_tokens", 0) or 0
                    res.output_tokens += getattr(usage, "output_tokens", 0) or 0
                if resp.stop_reason == "refusal":
                    res.error = "refusal"
                    break
                if resp.stop_reason == "max_tokens":
                    res.error = "max_tokens"
                    break
                # Keep the full assistant content (thinking blocks included) unchanged.
                messages.append({"role": "assistant", "content": resp.content})
                if resp.stop_reason == "pause_turn":
                    continue
                uses = [b for b in resp.content if b.type == "tool_use"]
                submit = next((b for b in uses if b.name == "submit_forecast"), None)
                if submit is not None:
                    preds, err = _validate(submit.input if isinstance(submit.input, dict) else {}, target_ages)
                    if err:
                        res.error = f"invalid forecast: {err}"
                    else:
                        res.valid, res.predictions = True, preds
                        res.explanation = submit.input.get("explanation")
                    break
                if not uses:
                    if res.nudged:
                        res.error = "no submit_forecast call"
                        break
                    res.nudged = True
                    messages.append({"role": "user", "content": "Please call submit_forecast now with your forecast."})
                    continue
                results = []
                for b in uses:
                    args = b.input if isinstance(b.input, dict) else {}
                    text, is_err = run_tool(b.name, args, self.tier)
                    res.tool_calls.append({"name": b.name, "input": args, "error": text if is_err else None})
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": text, "is_error": is_err})
                messages.append({"role": "user", "content": results})
            else:
                res.error = "too many turns"
        except anthropic.APIStatusError as e:
            res.error = f"api error {e.status_code}: {getattr(e, 'message', e)}"
        except anthropic.APIConnectionError as e:
            res.error = f"connection error: {e}"
        res.seconds = round(time.time() - t0, 2)
        return res


def has_credentials() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


if __name__ == "__main__":  # quick manual check
    demo = [{"age_months": 36, "height_cm": 96.0, "weight_kg": 14.5},
            {"age_months": 48, "height_cm": 103.5, "weight_kg": 16.4}]
    r = GrowthAgent(tier=2).forecast("female", demo, [54, 60], "Chinese")
    print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2, default=str))
