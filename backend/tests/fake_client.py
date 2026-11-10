"""A scripted stand-in for the Anthropic client, so the agent loop and eval pipeline can be tested offline."""
from types import SimpleNamespace as NS
import itertools, re

_ids = itertools.count()


def _block_tool(name, inp):
    return NS(type="tool_use", name=name, input=inp, id=f"toolu_{next(_ids)}")


class FakeMessages:
    """Behaves like a careful agent: z-score of last visit -> same z at each target -> submit.
    mode='no_submit' never calls submit_forecast; mode='bad' submits garbage."""
    def __init__(self, mode="good"):
        self.mode = mode

    def create(self, **kw):
        tools = {t["name"] for t in kw["tools"]}
        msgs = kw["messages"]
        prompt = msgs[0]["content"]
        sex = re.search(r"Sex: (\w+)", prompt).group(1)
        rows = re.findall(r"^([\d.]+) \| ([\d.]*) \| ([\d.]*)$", prompt, re.M)
        targets = [float(x) for x in re.search(r"ages \(months\): ([\d., ]+)\.", prompt).group(1).split(", ")]
        last = rows[-1]
        n_assistant = sum(1 for m in msgs if m["role"] == "assistant")
        usage = NS(input_tokens=100, output_tokens=50)
        mk = lambda content, stop: NS(content=content, stop_reason=stop, model=kw["model"], usage=usage)
        if self.mode == "no_submit":
            return mk([NS(type="text", text="I think about 110 cm.")], "end_turn")
        if self.mode == "bad":
            return mk([_block_tool("submit_forecast", {"predictions": [], "explanation": ""})], "tool_use")
        if "compute_zscore" in tools and n_assistant == 0:
            calls = [_block_tool("compute_zscore", {"sex": sex, "age_months": float(last[0]), "measure": m, "value": float(v)})
                     for m, v in (("height", last[1]), ("weight", last[2])) if v]
            return mk(calls, "tool_use")
        if "compute_zscore" in tools and n_assistant == 1:
            import json
            zs = [json.loads(r["content"])["z"] for r in msgs[-1]["content"]]
            self._z = zs
            calls = []
            for t in targets:
                for m, z in zip(("height", "weight"), zs):
                    calls.append(_block_tool("value_from_zscore", {"sex": sex, "age_months": t, "measure": m, "z": z}))
            return mk(calls, "tool_use")
        if "compute_zscore" in tools:
            import json
            vals = [json.loads(r["content"])["value"] for r in msgs[-1]["content"]]
            preds = [{"target_age_months": t, "height_cm": vals[2*i], "weight_kg": vals[2*i+1],
                      "height_category": "normal", "bmi_category": "healthy"} for i, t in enumerate(targets)]
        else:  # tier 0: naive guess, +3 cm / +1 kg per 6 months
            preds = [{"target_age_months": t, "height_cm": float(last[1] or 100) + 3 * (t - float(last[0])) / 6,
                      "weight_kg": float(last[2] or 15) + (t - float(last[0])) / 6,
                      "height_category": "normal", "bmi_category": "unknown"} for t in targets]
        return mk([NS(type="thinking", thinking=""), _block_tool("submit_forecast", {"predictions": preds, "explanation": "test"})], "tool_use")


class FakeClient:
    def __init__(self, mode="good"):
        self.beta = NS(messages=FakeMessages(mode))
