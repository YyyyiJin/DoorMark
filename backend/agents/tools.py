"""Tool definitions exposed to the LLM agent, grouped into ablation tiers.

Tier 0: no calculation tools (only the `submit_forecast` output channel, which every tier has)
Tier 1: compute_zscore + value_from_zscore
Tier 2: tier 1 + get_reference_curve
Tier 3: tier 2 + check_growth_flags   (evaluated by classification accuracy, not MAE)
Tier 4: tier 2 + find_similar_children (retrieval of similar growth trajectories, see retrieval.py)

No tool returns a forecast directly: the agent must decide how the child will grow. find_similar_children returns
what happened to similar children, which is evidence the agent has to weigh, not a forecast for this child.
"""
from __future__ import annotations

import json

from growth import growth_ref as gr
from growth import retrieval
from agents.error_codes import bad_arguments, tool_error

SEX = {"type": "string", "enum": ["male", "female"]}
MEASURE = {"type": "string", "enum": ["height", "weight", "bmi"]}

TOOL_SPECS = {
    "compute_zscore": {
        "name": "compute_zscore",
        "description": (
            "Convert a measurement to a z-score and percentile against the growth reference. "
            "The reference is WHO for age < 24 months and CDC for age >= 24 months unless `reference` is given. "
            "height in cm (length when < 24 months), weight in kg, bmi in kg/m^2."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sex": SEX,
                "age_months": {"type": "number", "description": "Age in months, 0-240"},
                "measure": MEASURE,
                "value": {"type": "number"},
                "reference": {"type": "string", "enum": ["who", "cdc"], "description": "Optional override"},
            },
            "required": ["sex", "age_months", "measure", "value"],
            "additionalProperties": False,
        },
    },
    "value_from_zscore": {
        "name": "value_from_zscore",
        "description": (
            "Convert a z-score back to a measurement value at a given age (inverse of compute_zscore). "
            "Use it to turn an assumed future z-score into cm or kg."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sex": SEX,
                "age_months": {"type": "number", "description": "Age in months, 0-240"},
                "measure": MEASURE,
                "z": {"type": "number"},
                "reference": {"type": "string", "enum": ["who", "cdc"], "description": "Optional override"},
            },
            "required": ["sex", "age_months", "measure", "z"],
            "additionalProperties": False,
        },
    },
    "get_reference_curve": {
        "name": "get_reference_curve",
        "description": (
            "Return the 3rd/15th/50th/85th/97th centile curves between two ages, so you can see how fast "
            "children of this sex normally grow over the period."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sex": SEX,
                "measure": MEASURE,
                "start_month": {"type": "number"},
                "end_month": {"type": "number"},
                "step_months": {"type": "number", "description": "Spacing between points, default 3"},
            },
            "required": ["sex", "measure", "start_month", "end_month"],
            "additionalProperties": False,
        },
    },
    "check_growth_flags": {
        "name": "check_growth_flags",
        "description": (
            "Screen one set of measurements against WHO/CDC thresholds: height < 3rd or > 97th centile, "
            "weight-for-age < 3rd centile, BMI category (age >= 24 months), and large jumps since a previous "
            "measurement that suggest a measurement error."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sex": SEX,
                "age_months": {"type": "number"},
                "height_cm": {"type": "number"},
                "weight_kg": {"type": "number"},
                "previous": {
                    "type": "object",
                    "properties": {
                        "age_months": {"type": "number"},
                        "height_cm": {"type": "number"},
                        "weight_kg": {"type": "number"},
                    },
                    "required": ["age_months"],
                    "additionalProperties": False,
                },
            },
            "required": ["sex", "age_months"],
            "additionalProperties": False,
        },
    },
    "find_similar_children": {
        "name": "find_similar_children",
        "description": (
            "Find the children in a reference pool (Berkeley Growth Study) whose z-score history for one measure is "
            "most similar to this child's around the current age, and return how their z-scores changed between the "
            "child's current age and each target age. Pass the child's measurements as `history`. "
            "Use the neighbours' z changes as evidence; combine them with value_from_zscore to get cm or kg."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sex": SEX,
                "measure": {"type": "string", "enum": ["height", "weight"]},
                "history": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "age_months": {"type": "number"},
                            "height_cm": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                            "weight_kg": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                        },
                        "required": ["age_months"],
                        "additionalProperties": False,
                    },
                },
                "target_ages": {"type": "array", "items": {"type": "number"}, "description": "Ages in months"},
                "k": {"type": "integer", "description": "Number of neighbours, 1-10, default 5"},
            },
            "required": ["sex", "measure", "history", "target_ages"],
            "additionalProperties": False,
        },
    },
}

_PRED = {
    "type": "object",
    "properties": {
        "target_age_months": {"type": "number"},
        "height_cm": {"anyOf": [{"type": "number"}, {"type": "null"}]},
        "weight_kg": {"anyOf": [{"type": "number"}, {"type": "null"}]},
        "height_category": {"type": "string", "enum": ["short", "normal", "tall", "unknown"]},
        "bmi_category": {"type": "string", "enum": ["underweight", "healthy", "overweight", "obese", "unknown"]},
    },
    "required": ["target_age_months", "height_cm", "weight_kg", "height_category", "bmi_category"],
    "additionalProperties": False,
}

SUBMIT_SPEC = {
    "name": "submit_forecast",
    "description": (
        "Submit the final forecast. Call exactly once, after any calculations. One entry per requested target age. "
        "Use null for a measure that was not requested. Categories describe the predicted value at that age "
        "(height: <3rd centile short, >97th tall; BMI categories only from 24 months, otherwise 'unknown')."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "predictions": {"type": "array", "items": _PRED},
            "explanation": {"type": "string", "description": "2-4 sentences for a parent, in the requested language"},
        },
        "required": ["predictions", "explanation"],
        "additionalProperties": False,
    },
}

TIERS = {
    0: [],
    1: ["compute_zscore", "value_from_zscore"],
    2: ["compute_zscore", "value_from_zscore", "get_reference_curve"],
    3: ["compute_zscore", "value_from_zscore", "get_reference_curve", "check_growth_flags"],
    4: ["compute_zscore", "value_from_zscore", "get_reference_curve", "find_similar_children"],
}


def check_tier(tier: int) -> None:
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {list(TIERS)}, got {tier!r}")


def tools_for_tier(tier: int) -> list[dict]:
    check_tier(tier)
    return [TOOL_SPECS[n] for n in TIERS[tier]] + [SUBMIT_SPEC]


def run_tool(name: str, args: dict, tier: int) -> tuple[str, bool]:
    """Execute a calculation tool. Returns (json_text, is_error); errors follow error_codes.tool_error().
    Rejects tools outside the tier."""
    if name not in TIERS.get(tier, []):
        return tool_error(f"tool {name} is not available")
    try:
        if name == "compute_zscore":
            r = gr.compute_zscore(args["sex"], float(args["age_months"]), args["measure"], float(args["value"]),
                                  args.get("reference"))
            r = {"z": round(r["z"], 4), "percentile": round(r["percentile"], 2), "reference": r["reference"]}
        elif name == "value_from_zscore":
            r = gr.value_from_zscore(args["sex"], float(args["age_months"]), args["measure"], float(args["z"]),
                                     args.get("reference"))
            r = {"value": round(r["value"], 3), "percentile": round(r["percentile"], 2), "reference": r["reference"]}
        elif name == "get_reference_curve":
            r = gr.get_reference_curve(args["sex"], args["measure"], float(args["start_month"]),
                                       float(args["end_month"]), float(args.get("step_months") or 3.0))
        elif name == "check_growth_flags":
            r = gr.check_growth_flags(args["sex"], float(args["age_months"]), args.get("height_cm"),
                                      args.get("weight_kg"), args.get("previous"))
        elif name == "find_similar_children":
            r = retrieval.find_similar(args["sex"], args["history"], args["measure"], args["target_ages"],
                                       int(args.get("k") or retrieval.DEFAULT_K))
        else:
            return tool_error(f"unknown tool {name}")
        return json.dumps(r), False
    except gr.GrowthRefError as e:           # a readable message about the values (age out of range, ...)
        return tool_error(str(e))
    except (KeyError, TypeError, ValueError) as e:
        return bad_arguments(e)
