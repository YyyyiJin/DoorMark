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


class _Resp:
    def __init__(self, data):
        self._d = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._d


class FakeOllamaHttp:
    """Scripted stand-in for Ollama's /api/chat, same behaviour as FakeMessages (keep z with tools)."""
    def post(self, url, json=None):
        import json as js
        tools = {t["function"]["name"] for t in json["tools"]}
        msgs = json["messages"]
        prompt = msgs[1]["content"]
        sex = re.search(r"Sex: (\w+)", prompt).group(1)
        rows = re.findall(r"^([\d.]+) \| ([\d.]*) \| ([\d.]*)$", prompt, re.M)
        targets = [float(x) for x in re.search(r"ages \(months\): ([\d., ]+)\.", prompt).group(1).split(", ")]
        last = rows[-1]
        n_asst = sum(1 for m in msgs if m["role"] == "assistant")
        tool_msgs = [m for m in msgs if m["role"] == "tool"]
        call = lambda name, args, as_str=False: {"function": {"name": name, "arguments": js.dumps(args) if as_str else args}}
        out = lambda calls: _Resp({"message": {"role": "assistant", "content": "", "tool_calls": calls},
                                   "prompt_eval_count": 200, "eval_count": 40})
        if "compute_zscore" in tools and n_asst == 0:
            return out([call("compute_zscore", {"sex": sex, "age_months": float(last[0]), "measure": "height", "value": float(last[1])}),
                        call("compute_zscore", {"sex": sex, "age_months": float(last[0]), "measure": "weight", "value": float(last[2])}, True)])
        if "compute_zscore" in tools and n_asst == 1:
            zs = [js.loads(m["content"])["z"] for m in tool_msgs[-2:]]
            return out([call("value_from_zscore", {"sex": sex, "age_months": t, "measure": m, "z": z})
                        for t in targets for m, z in zip(("height", "weight"), zs)])
        if "compute_zscore" in tools:
            vals = [js.loads(m["content"])["value"] for m in tool_msgs[-2 * len(targets):]]
            preds = [{"target_age_months": t, "height_cm": vals[2*i], "weight_kg": vals[2*i+1],
                      "height_category": "normal", "bmi_category": "healthy"} for i, t in enumerate(targets)]
        else:
            preds = [{"target_age_months": t, "height_cm": float(last[1]) + 3, "weight_kg": float(last[2]) + 1,
                      "height_category": "normal", "bmi_category": "unknown"} for t in targets]
        return out([call("submit_forecast", {"predictions": preds, "explanation": "test"})])


class FakeGeminiModels:
    """Scripted stand-in for google-genai `client.models`, same behaviour as FakeMessages (keep z with tools).
    `fail_first=n` raises n retryable 429 errors before answering."""
    def __init__(self, fail_first=0):
        self.fail_first, self.calls = fail_first, 0

    available = None   # set to a list of names: other models answer 404, like an alias the key cannot use

    def list(self):
        return [NS(name=f"models/{n}", supported_actions=["generateContent"]) for n in self.available or []]

    def generate_content(self, model, contents, config):
        from google.genai import types as T, errors
        self.calls += 1
        if self.available is not None and model not in self.available:
            raise errors.ClientError(404, {"error": {"code": 404, "message": f"models/{model} is not found",
                                                     "status": "NOT_FOUND"}})
        if self.fail_first > 0:
            self.fail_first -= 1
            raise errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED",
                                                     "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo",
                                                                  "retryDelay": "2s"}]}})
        tools = {d.name for t in config.tools for d in t.function_declarations}
        prompt = contents[0].parts[0].text
        sex = re.search(r"Sex: (\w+)", prompt).group(1)
        rows = re.findall(r"^([\d.]+) \| ([\d.]*) \| ([\d.]*)$", prompt, re.M)
        targets = [float(x) for x in re.search(r"ages \(months\): ([\d., ]+)\.", prompt).group(1).split(", ")]
        last = rows[-1]
        n_model = sum(1 for c in contents if c.role == "model")
        results = [p.function_response.response for p in contents[-1].parts if p.function_response] if n_model else []

        def out(calls):
            fcs = [T.FunctionCall(name=n, args=a) for n, a in calls]
            content = T.Content(role="model", parts=[T.Part(function_call=fc) for fc in fcs])
            return NS(candidates=[NS(content=content)], function_calls=fcs, model_version=model,
                      usage_metadata=NS(prompt_token_count=150, candidates_token_count=30, thoughts_token_count=20))

        if "compute_zscore" in tools and n_model == 0:
            return out([("compute_zscore", {"sex": sex, "age_months": float(last[0]), "measure": m, "value": float(v)})
                        for m, v in (("height", last[1]), ("weight", last[2]))])
        if "compute_zscore" in tools and n_model == 1:
            zs = [r["z"] for r in results]
            return out([("value_from_zscore", {"sex": sex, "age_months": t, "measure": m, "z": z})
                        for t in targets for m, z in zip(("height", "weight"), zs)])
        if "compute_zscore" in tools:
            vals = [r["value"] for r in results]
            preds = [{"target_age_months": t, "height_cm": vals[2*i], "weight_kg": vals[2*i+1],
                      "height_category": "normal", "bmi_category": "healthy"} for i, t in enumerate(targets)]
        else:
            preds = [{"target_age_months": t, "height_cm": float(last[1]) + 3, "weight_kg": float(last[2]) + 1,
                      "height_category": "normal", "bmi_category": "unknown"} for t in targets]
        return out([("submit_forecast", {"predictions": preds, "explanation": "test"})])


class FakeGeminiClient:
    def __init__(self, fail_first=0):
        self.models = FakeGeminiModels(fail_first)
