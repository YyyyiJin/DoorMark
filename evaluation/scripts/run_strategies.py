"""Run one forecasting method (a tool tier, a strategy, or the ridge baseline) on a named task set.

Examples (from the repository root, with Ollama running):
    python evaluation/scripts/run_strategies.py --method anchor --tasks screen --workers 4
    python evaluation/scripts/run_strategies.py --method pct_bounded --tasks screen --sc 3
    python evaluation/scripts/run_strategies.py --method tier2 --tasks test --shard 2/3 --workers 6
    python evaluation/scripts/run_strategies.py --method ridge --tasks screen
    python evaluation/scripts/run_strategies.py --method tier2 --tasks control --control noise --run final/parts/noise
    python evaluation/scripts/run_strategies.py --method calc1 --tasks test --shard 1/5 --run final/parts/calc   (Study B)

Methods: tier0-tier3 (the frozen tool tiers, method names agent_tier0-3), recipe, anchor, pct, pct_bounded
(method names strat_<name>), ridge (ridge_z; no model), calc0 and calc1 (Study B, the percentile agent at tiers 0
and 1, method names calc_tier0-1; --tasks dev or test picks the Study B items of that split). --sc N wraps a model method in self-consistency (N answers,
median), adding _sc<N> to the method name. --suffix tags the method name, e.g. _32b for a bigger model.

Output: evaluation/results/<run>/<method>[__shard-i-of-n].jsonl plus <same>_agent_log.jsonl and <same>_info.json. One file per
method and shard, so several machines can run at once and the files are simply copied together afterwards.
Resumable: re-running the same command skips finished tasks. Infrastructure errors are retried on the next run.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from agents.agent import current_model, make_agent, provider  # noqa: E402
from agents.strategies import STRATEGIES, SelfConsistentAgent, make_strategy_agent  # noqa: E402
from evaluation.calc_items import build_calc_items  # noqa: E402
from evaluation.runner import run_agent, run_calc  # noqa: E402
from evaluation.stat_baseline import run_ridge  # noqa: E402
from evaluation.task_sets import CONTROLS, TASK_SETS, control_tasks, main_tasks, shard, task_set  # noqa: E402

METHODS = ("tier0", "tier1", "tier2", "tier3", *STRATEGIES, "ridge", "calc0", "calc1")


def method_name(method: str, sc: int, suffix: str) -> str:
    if method == "ridge":
        return "ridge_z"
    if method.startswith("calc"):
        return f"calc_tier{method[-1]}" + suffix
    base = f"agent_{method}" if method.startswith("tier") else f"strat_{method}"
    return base + (f"_sc{sc}" if sc > 1 else "") + suffix


def agent_factory(method: str, sc: int):
    def one():
        return make_agent(tier=int(method[-1])) if method.startswith("tier") else make_strategy_agent(method)
    return (lambda _tier: SelfConsistentAgent(one, sc)) if sc > 1 else (lambda _tier: one())


def ollama_info(model: str) -> dict:
    """Ollama server version and the model's ID (first 12 characters of its digest, as `ollama list` shows it)."""
    from agents.providers import _Http
    from agents.providers.ollama_backend import _ollama_host
    out = {"ollama_version": None, "model_digest": None}
    try:
        http = _Http(timeout=5)
        out["ollama_version"] = http.get(f"{_ollama_host()}/api/version").json().get("version")
        for m in http.get(f"{_ollama_host()}/api/tags").json().get("models") or []:
            if model in (m.get("name"), m.get("model")):
                out["model_digest"] = (m.get("digest") or "")[:12] or None
    except (OSError, ValueError):
        pass
    return out


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--tasks", default="screen", choices=TASK_SETS)
    ap.add_argument("--shard", default="1/1", help="i/n: run only shard i of n (split by child)")
    ap.add_argument("--sc", type=int, default=1, help="self-consistency: answers per task (median), default 1")
    ap.add_argument("--suffix", default="", help="added to the method name, e.g. _32b")
    ap.add_argument("--run", default="strategies", help="evaluation/results/<run>/ folder")
    ap.add_argument("--workers", type=int, default=1, help="forecasts in parallel (match OLLAMA_NUM_PARALLEL)")
    ap.add_argument("--control", choices=CONTROLS, help="with --tasks control: perturb the subset (before sharding)")
    a = ap.parse_args(argv)
    if a.control and a.tasks != "control":
        ap.error("--control needs --tasks control")
    study_b = a.method.startswith("calc")
    if study_b and (a.tasks not in ("dev", "test") or a.sc > 1 or a.control):
        ap.error("calc0/calc1 take --tasks dev or test, without --sc or --control")

    i, n = (int(x) for x in a.shard.split("/"))
    if study_b:
        tasks = shard(build_calc_items(a.tasks), i, n)
    else:
        tasks = shard(control_tasks(a.control) if a.control else task_set(a.tasks), i, n)
    name = method_name(a.method, a.sc, a.suffix)
    stem = name + (f"__shard-{i}-of-{n}" if n > 1 else "")
    out = ROOT / "evaluation" / "results" / a.run / f"{stem}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    model = "none" if a.method == "ridge" else current_model()
    print(f"{name}: {len(tasks)} {'items' if study_b else 'tasks'} ({a.tasks}, shard {i}/{n}) | provider {provider()} | model {model} | "
          f"workers {a.workers} -> evaluation/results/{a.run}/{out.name}", flush=True)

    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if a.method == "ridge":
        rows = run_ridge(main_tasks("dev"), tasks, out)
        stats = {"rows": len(rows)}
    elif study_b:
        stats = run_calc(tasks, out, tier=int(a.method[-1]), workers=a.workers, method_name=name)
    else:
        stats = run_agent(tasks, out, tier=int(a.method[-1]) if a.method.startswith("tier") else 2, reps=1,
                          workers=a.workers, method_name=name, agent_factory=agent_factory(a.method, a.sc))
    info = {"method": name, "study": "B" if study_b else "A", "tasks": a.tasks, "control": a.control, "shard": a.shard, "n_tasks": len(tasks), "provider": provider(),
            "model": model, **(ollama_info(model) if provider() == "ollama" and a.method != "ridge" else {}),
            "thinking": "model default" if provider() == "ollama" else "on", "num_ctx": 16384 if provider() == "ollama" else None,
            "reps": 1, "children": sorted({t.child_id for t in tasks}), "started_utc": started, "sc": a.sc, "workers": a.workers, "commit": git_commit(),
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hours": round((time.time() - t0) / 3600, 3), "stats": stats}
    (out.parent / f"{stem}_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"DONE {name}: {json.dumps(stats)} in {info['hours']} h", flush=True)


if __name__ == "__main__":
    main()
