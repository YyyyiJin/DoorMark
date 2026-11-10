"""Generate notebooks/evaluation.ipynb (kept as a script so the notebook is reproducible and diff-able)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# tinyTrend: accuracy evaluation of the growth-forecast agent

**Research question.** When we give an LLM agent growth-chart calculation tools step by step, how does its error in
forecasting a child's height and weight 6 and 12 months ahead change, and does it beat the simple
"stay on the same percentile" rule?

**Setup.** Berkeley Growth Study (136 children, birth to 21 y, `sitar::berkeley`). For each child we pick cutoff ages,
show every measurement up to the cutoff, hide everything after it, and ask each method for the real follow-up visits
about 6 and 12 months later.

| Method | What it is |
|---|---|
| `keep_z` | **main baseline**: last z-score carried forward |
| `keep_z_mean3` | mean z of the last 3 visits carried forward |
| `z_trend` | linear z trend over the last 3 visits, slope halved |
| `agent_tier0` | Claude agent, no calculation tools |
| `agent_tier1` | + `compute_zscore`, `value_from_zscore` |
| `agent_tier2` | + `get_reference_curve` |
| `agent_tier3` | + `check_growth_flags` (scored by **classification accuracy**, not MAE) |

The agent code in `backend/` is the same code the app runs. Only the tool list changes between tiers.

**Metrics.** MAE (cm, kg), z-score MAE, bias, hit rate, invalid output rate. Paired differences with 95% CIs from a
bootstrap that resamples children. LLM tiers run `REPS` times; errors are averaged over valid reps per target.
""")

md("""
### How to verify this notebook

1. Run section 0 (environment). In Google Colab it clones the repo and installs packages; locally it only checks paths.
2. Without an API key every cell still runs: you get the three baselines, the checks, and the figures.
   Cells marked **CHECK** print `PASS` or stop with an error.
3. With a key, section 3b runs the agent on **one** task, prints every tool call next to the true value, and
   estimates the cost of the full run before you start it.
4. Expected baseline numbers (dev split, 10 children) are in the README; `keep_z` height MAE at 12 months should be
   about 1 cm, and the shuffled-history control should be several times worse.
""")

md("""
## 0. Environment (Colab or local) and model provider

`PROVIDER = "anthropic"` uses Claude (`claude-opus-5-5`, needs `ANTHROPIC_API_KEY`, paid per use).
`PROVIDER = "ollama"` uses a free local model through Ollama (default `qwen2.5:7b`; install Ollama, run
`ollama pull qwen2.5:7b`, keep the Ollama app running). Local models are slower and weaker at tool calling, so expect
a higher invalid output rate. Use a different `RUN_NAME` per model so results do not mix.
""")
code("""
import os, sys, subprocess
from pathlib import Path

PROVIDER     = "anthropic"         # "anthropic" (Claude) or "ollama" (free, local)
OLLAMA_MODEL = "qwen2.5:7b"        # any Ollama model that supports tool calling, e.g. "llama3.1:8b", "qwen2.5:14b"
os.environ["TINYTREND_PROVIDER"] = PROVIDER
os.environ["TINYTREND_OLLAMA_MODEL"] = OLLAMA_MODEL

REPO_URL = "https://github.com/YyyyiJin/tinytrend"
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    if not Path("tinytrend").exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL], check=True)   # private repo: upload a zip instead
    os.chdir("tinytrend")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)

# API key (Claude only): read from the environment, otherwise ask (press Enter to skip and run baselines only)
if PROVIDER == "anthropic" and not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
    try:
        from getpass import getpass
        k = getpass("ANTHROPIC_API_KEY (Enter to skip): ").strip()
        if k:
            os.environ["ANTHROPIC_API_KEY"] = k
    except Exception:
        pass   # non-interactive run
print("provider:", PROVIDER)
""")

code("""
import os, sys, json
from pathlib import Path
ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
import growth_ref as gr
from agent import make_agent, has_credentials, current_model, provider, DEFAULT_EFFORT
from evaluation.tasks import build_tasks, add_noise, shuffle_histories
from evaluation.runner import run_baselines, run_agent
from evaluation import metrics as M
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40); pd.set_option("display.precision", 3)
""")

md("""
## 1. Configuration

Use `SPLIT = "dev"` while you change prompts or tools, and run `"test"` once at the end (children are split 30/70 by id).
`MAX_CHILDREN` limits cost; `None` uses every child in the split. The cell prints how many agent calls the run needs.
""")

code("""
RUN_NAME     = f"{PROVIDER}_run1"
SPLIT        = "dev"          # "dev" while iterating; switch to "test" once for the final numbers
MAX_CHILDREN = 10             # small first run to check cost; None = all children in the split
TIERS        = [0, 1, 2, 3]
REPS         = 1              # LLM repetitions per task; use 3 for the final test run
WORKERS      = 4 if PROVIDER == "anthropic" else 1   # parallel calls (Ollama answers one at a time by default)
RUN_LLM      = has_credentials()   # Claude: API key set; Ollama: server reachable
RUN_LLM_CONTROLS = False      # also run the noise / shuffled-history controls with the agent (more calls)

OUT = ROOT / "results" / RUN_NAME
OUT.mkdir(parents=True, exist_ok=True)
FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
print("provider:", provider(), "| model:", current_model(), "| effort:", DEFAULT_EFFORT if provider() == "anthropic" else "-",
      "| LLM tiers will run:", RUN_LLM)
if not RUN_LLM:
    print("Agent tiers will be skipped:", "set ANTHROPIC_API_KEY" if provider() == "anthropic" else
          "Ollama is not reachable at localhost:11434 (start the Ollama app)")
""")

md("## 2. CHECK: positive control, the tools reproduce the published references")
code("""
checks = pd.DataFrame([
    # WHO boys length-for-age median at 12 months = 75.7 cm -> z should be 0
    {"case": "WHO boy 12 m, 75.75 cm (median)", "z": gr.compute_zscore("male", 12, "height", 75.7488)["z"], "expected": 0.0},
    # CDC 2000 girls stature-for-age median at 10 y (M = 138.6 cm)
    {"case": "CDC girl 120 m, M value", "z": gr.compute_zscore("female", 120, "height", gr.lms("female", "height", 120)[1])["z"], "expected": 0.0},
    {"case": "97th centile -> z", "z": gr.percentile_to_z(97), "expected": 1.881},
])
checks["ok"] = (checks.z - checks.expected).abs() < 0.01
display(checks)
assert checks.ok.all(), "tool calculations do not match the reference"
print("CHECK positive control: PASS")
""")

md("## 3. Build forecasting tasks")
code("""
all_tasks = build_tasks(include_crossing=True)
tasks_all_split = [t for t in all_tasks if t.split == SPLIT]
children = sorted({t.child_id for t in tasks_all_split})
if MAX_CHILDREN:
    rng = np.random.default_rng(0)
    children = sorted(rng.choice(children, size=min(MAX_CHILDREN, len(children)), replace=False))
main_tasks  = [t for t in tasks_all_split if t.child_id in children and not t.crosses_24m]
cross_tasks = [t for t in tasks_all_split if t.child_id in children and t.crosses_24m]

print(f"{len(children)} children | main tasks: {len(main_tasks)} | tasks crossing 24 m: {len(cross_tasks)}")
print(f"targets in main set: {sum(len(t.targets) for t in main_tasks)}")
n_calls = len(main_tasks) * len([t for t in TIERS]) * REPS
print(f"agent calls for the main experiment: {n_calls} ({len(main_tasks)} tasks x {len(TIERS)} tiers x {REPS} reps)")
pd.Series([t.cutoff_months / 12 for t in main_tasks]).value_counts().sort_index().rename("tasks per cutoff age (y)")
""")

md("""
## 3b. Try the agent on one task (1 API call chain)

Shows exactly what the agent sees, which tools it calls, and its answer next to the hidden truth. The token count is
used to estimate the cost (Claude Opus 5.5 list price: $4 per million input tokens, $20 per million output tokens) or,
for Ollama, the running time of the full run. Tier 0 uses fewer tokens, so this is an upper-side estimate.
""")
code("""
PRICE_IN, PRICE_OUT = 4 / 1e6, 20 / 1e6
if RUN_LLM:
    from agent import format_user_prompt
    demo_task = main_tasks[len(main_tasks) // 2]
    print(format_user_prompt(demo_task.sex, demo_task.history, demo_task.target_ages)); print()
    r = make_agent(tier=2).forecast(demo_task.sex, demo_task.history, demo_task.target_ages)
    print("valid:", r.valid, "| error:", r.error, "| turns:", r.turns, "| model:", r.served_model)
    for c in r.tool_calls:
        print("  tool:", c["name"], json.dumps(c["input"]), "ERROR " + c["error"] if c["error"] else "")
    truth = {t["age_months"]: t for t in demo_task.targets}
    display(pd.DataFrame([{**{k: p[k] for k in ("target_age_months", "height_cm", "weight_kg")},
                           "true_height": truth[p["target_age_months"]]["height_cm"],
                           "true_weight": truth[p["target_age_months"]]["weight_kg"]} for p in r.predictions]))
    print("explanation:", r.explanation)
    print(f"tokens in/out: {r.input_tokens}/{r.output_tokens} | {r.seconds:.0f} s")
    if provider() == "anthropic":
        cost_one = r.input_tokens * PRICE_IN + r.output_tokens * PRICE_OUT
        print(f"estimated cost of section 4: ~${cost_one * n_calls:.0f} for {n_calls} agent calls (~${cost_one:.3f} each)")
    else:
        hours = r.seconds * n_calls / max(1, WORKERS) / 3600
        print(f"free, but section 4 will take roughly {hours:.1f} hours for {n_calls} agent calls")
else:
    print("skipped: no API key")
""")

md("## 4. Run baselines and agent tiers")
code("""
PRED = OUT / "main.jsonl"
run_baselines(main_tasks, PRED)
usage = {}
if RUN_LLM:
    for tier in TIERS:
        usage[tier] = run_agent(main_tasks, PRED, tier=tier, reps=REPS, workers=WORKERS)
    print(usage)
else:
    print("No API key: only baselines were run. Set ANTHROPIC_API_KEY and re-run this cell.")
df = M.load_predictions(PRED)
df.groupby("method").size().rename("rows")
""")

md("""
## 5. Main results

Lower MAE is better. `invalid_rate` counts agent runs that produced no usable forecast; those targets are excluded from
MAE, so always read the two columns together.
""")
code("""
summary = M.summary_table(df[df.method != "agent_tier3"])
summary.to_csv(OUT / "summary.csv", index=False)
summary[["method", "measure", "horizon_m", "n_targets", "n_children", "MAE", "MAE_CI_low", "MAE_CI_high",
         "z_MAE", "bias", "hit_tight_thr", "hit_rate_tight", "hit_rate_loose", "invalid_rate"]]
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
methods = [m for m in ["keep_z", "keep_z_mean3", "z_trend", "agent_tier0", "agent_tier1", "agent_tier2"] if m in set(summary.method)]
for ax, measure, unit in zip(axes, ["height", "weight"], ["cm", "kg"]):
    s = summary[summary.measure == measure]
    w = 0.38
    for j, h in enumerate([6, 12]):
        d = s[s.horizon_m == h].set_index("method").reindex(methods)
        x = np.arange(len(methods)) + (j - 0.5) * w
        ax.bar(x, d.MAE, w, label=f"{h} months", yerr=[d.MAE - d.MAE_CI_low, d.MAE_CI_high - d.MAE], capsize=3)
    ax.set_xticks(np.arange(len(methods)), methods, rotation=30, ha="right")
    ax.set_title(f"{measure} forecast error"); ax.set_ylabel(f"MAE ({unit}), 95% CI by child"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "mae_by_method.png", dpi=150); plt.show()
""")

md("""
## 6. Paired comparisons (the research question)

`mean_diff` = mean of |error A| - |error B| on the same targets. Negative means A is more accurate.
The verdict only says "better" when the 95% CI excludes 0.
""")
code("""
pairs = [("keep_z_mean3", "keep_z"), ("z_trend", "keep_z")]
present = set(df.method)
for t in [0, 1, 2]:
    if f"agent_tier{t}" in present:
        pairs.append((f"agent_tier{t}", "keep_z"))
for a, b in [("agent_tier1", "agent_tier0"), ("agent_tier2", "agent_tier1"), ("agent_tier2", "agent_tier0")]:
    if a in present and b in present:
        pairs.append((a, b))
paired = pd.concat([M.paired_compare(df, a, b) for a, b in pairs], ignore_index=True)
paired.to_csv(OUT / "paired.csv", index=False)
paired
""")

md("## 7. Run-to-run stability and tool usage (agent only)")
code("""
if RUN_LLM:
    display(M.rep_spread(df[df.method.str.startswith("agent")]))
    display(M.tool_usage(OUT / "main_agent_log.jsonl"))
else:
    print("skipped (no agent runs)")
""")

md("""
## 8. Tier 3: classification accuracy

Does the category the method states for the forecast (height: short / normal / tall; BMI: underweight / healthy /
overweight / obese, from 24 months) match the category of the real follow-up measurement? Baseline rows apply the
same thresholds to the baseline's forecast. Most children are "normal", so read `balanced_accuracy` and
`recall_abnormal`, not only accuracy.
""")
code("""
cls = M.classification_table(df)
cls.to_csv(OUT / "classification.csv", index=False)
cls
""")

md("""
## 9. Error by age

Growth is fastest in infancy and puberty; this shows where each method struggles.
""")
code("""
pt = M.per_target(df)
cut = df.drop_duplicates("key").set_index("key")["cutoff_months"]
pt["cutoff_y"] = pt["key"].map(cut) / 12
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, measure in zip(axes, ["height", "weight"]):
    d = pt[(pt.measure == measure) & (pt.horizon == 12)].groupby(["cutoff_y", "method"]).abs_err.mean().unstack()
    d[[m for m in methods if m in d]].plot(ax=ax, marker="o")
    ax.set_title(f"{measure}, 12-month horizon"); ax.set_xlabel("cutoff age (years)"); ax.set_ylabel("MAE")
plt.tight_layout(); plt.savefig(FIG / "mae_by_age.png", dpi=150); plt.show()
""")

md("""
## 10. Hard subset: forecasts that cross 24 months

Before 24 months the WHO standard applies (lying length), after it the CDC reference (standing height).
Carrying a z-score across the switch adds an artificial jump; this subset shows how large it is and whether the agent
notices.
""")
code("""
PRED_X = OUT / "crossing.jsonl"
run_baselines(cross_tasks, PRED_X)
if RUN_LLM:
    for tier in [t for t in TIERS if t != 3]:
        run_agent(cross_tasks, PRED_X, tier=tier, reps=1, workers=WORKERS)
dfx = M.load_predictions(PRED_X)
M.summary_table(dfx)[["method", "measure", "horizon_m", "n_targets", "MAE", "MAE_CI_low", "MAE_CI_high", "bias", "invalid_rate"]]
""")

md("""
## 11. Robustness: measurement noise in the history

Real clinic measurements are noisy. We add Gaussian noise (SD 1 cm, 0.3 kg) to the visible history only and compare
how much each method's error grows. The truth is not changed.
""")
code("""
noisy = add_noise(main_tasks, height_sd_cm=1.0, weight_sd_kg=0.3, seed=1)
PRED_N = OUT / "noise.jsonl"
run_baselines(noisy, PRED_N)
if RUN_LLM and RUN_LLM_CONTROLS:
    for tier in [0, 2]:
        run_agent(noisy, PRED_N, tier=tier, reps=1, workers=WORKERS)
dfn = M.load_predictions(PRED_N)
clean = M.summary_table(df[df.rep == 0]).set_index(["method", "measure", "horizon_m"]).MAE
noise = M.summary_table(dfn).set_index(["method", "measure", "horizon_m"]).MAE
pd.DataFrame({"MAE_clean_rep0": clean, "MAE_noisy": noise}).dropna().assign(increase=lambda d: d.MAE_noisy - d.MAE_clean_rep0)
""")

md("""
## 12. CHECK: negative control, another child's history

Each task gets the history of a different child of the same sex at the same cutoff. A method that really uses the
child's own history must get clearly worse. If it does not, the evaluation is not measuring what we think.
""")
code("""
shuffled = shuffle_histories(main_tasks, seed=2)
PRED_S = OUT / "shuffled.jsonl"
run_baselines(shuffled, PRED_S)
if RUN_LLM and RUN_LLM_CONTROLS:
    for tier in [0, 2]:
        run_agent(shuffled, PRED_S, tier=tier, reps=1, workers=WORKERS)
dfs = M.load_predictions(PRED_S)
sh = M.summary_table(dfs).set_index(["method", "measure", "horizon_m"]).MAE
neg = pd.DataFrame({"MAE_own_history": clean, "MAE_other_child": sh}).dropna()
display(neg)
for m in neg.index.get_level_values(0).unique():
    ratio = neg.loc[m].MAE_other_child.mean() / neg.loc[m].MAE_own_history.mean()
    print(f"{m}: error with another child's history is {ratio:.1f}x higher on average",
          "(PASS)" if ratio > 2 else "(WARNING: this method may ignore the child's own history)")
base = neg.loc["keep_z"]
assert base.MAE_other_child.mean() > 2 * base.MAE_own_history.mean(), "keep_z did not get worse with another child's history"
print("CHECK negative control (keep_z): PASS")
""")

md("## 13. Export results for the app's accuracy page")
code("""
export = {
    "run": RUN_NAME, "split": SPLIT, "n_children": len(children), "n_tasks": len(main_tasks), "reps": REPS,
    "model": current_model() if RUN_LLM else None,
    "summary": summary.replace({np.nan: None}).to_dict(orient="records"),
    "paired": paired.replace({np.nan: None}).to_dict(orient="records"),
    "classification": cls.replace({np.nan: None}).to_dict(orient="records"),
}
(ROOT / "results" / "latest_summary.json").write_text(json.dumps(export, indent=1, default=float))
print("wrote", ROOT / "results" / "latest_summary.json")
""")

md("""
## Limitations to report

* The "truth" is itself a measurement with error (roughly 0.5 cm for height), so no method can reach MAE 0.
* Berkeley children were born in the late 1920s in California; secular trends mean they are not representative of
  children today, and the CDC 2000 reference was built from later cohorts.
* Visits are yearly between 2 and 8 years, so only the 12-month horizon exists at those ages.
* Hit-rate thresholds (1/2 cm, 0.5/1 kg, 0.25 z) are our choice, not clinical standards.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "evaluation.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
