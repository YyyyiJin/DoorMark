"""Run every remaining planned model run in priority order on this machine; resumable, safe to start twice.

    python evaluation/scripts/run_queue.py --machine solo           # one machine: dev checks first, then every test run whole
    python evaluation/scripts/run_queue.py --machine max            # two machines: M1 Max does the dev checks and shards 1-3
    python evaluation/scripts/run_queue.py --machine mini           #               Mac mini does shards 4-5
    python evaluation/scripts/run_queue.py --machine max --dry-run  # print the steps only
    python evaluation/scripts/run_queue.py --machine max --with-strategy pct_retry   # also the strategy on test (a team decision)

The order follows the Team Plan's priorities (Must: crossing subset and Study B; Should: the strategy screen and a
strategy on test; Could: the controls), and the run plan in the Evaluation Design. Steps on the test split are split
by child with the same shards as the main test run (M1 Max 1-3 of 5, Mac mini 4-5), so the two machines finish
together and their files merge without overlap; the small dev steps run on the M1 Max only.

Every step calls evaluation/scripts/run_strategies.py (or evaluation/scripts/gate.py), which skips finished work, so the queue can be
stopped and started again at any time. Before anything runs, the Ollama model must have the evaluated model ID.
After both machines finish, copy the parts into one folder and merge them (the last lines printed say how).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

MODEL, MODEL_ID = "qwen3:8b", "500a1f067a9f"
MACHINES = {"solo": {"shards": (None,), "workers": 1, "dev": True},   # None: the whole set, no shard
            "max": {"shards": (1, 2, 3), "workers": 2, "dev": True},
            "mini": {"shards": (4, 5), "workers": 1, "dev": False}}
N_SHARDS = 5
FINAL = "qwen3-8b_final/parts"


def steps(machine: str, strategy: str | None) -> list[tuple[str, list[str]]]:
    """(label, command) in order. Commands are argument lists for this Python interpreter."""
    m = MACHINES[machine]
    rs, w = ["evaluation/scripts/run_strategies.py"], ["--workers", str(m["workers"])]
    out: list[tuple[str, list[str]]] = []
    if m["dev"]:
        out.append(("Should: pct_retry on the 24-task dev screen, checked by the gate against pct",
                    ["evaluation/scripts/gate.py", "--method", "pct_retry", "--baseline", "evaluation/results/gate/pct.json", *w]))
        for t in ("calc0", "calc1"):
            out.append((f"Must: Study B dev items, {t} (checks the prompt and the scorer before test)",
                        [*rs, "--method", t, "--tasks", "dev", "--run", "qwen3-8b_dev/calc", *w]))
    for s in m["shards"]:
        sh = ["--shard", f"{s}/{N_SHARDS}"] if s else []
        for t in ("tier2", "tier0"):
            out.append((f"Must: crossing subset, {t}{f", shard {s}" if s else ""}",
                        [*rs, "--method", t, "--tasks", "crossing", "--run", f"{FINAL}/crossing", *sh, *w]))
    for s in m["shards"]:
        sh = ["--shard", f"{s}/{N_SHARDS}"] if s else []
        for t in ("calc0", "calc1"):
            out.append((f"Must: Study B test items, {t}{f", shard {s}" if s else ""}",
                        [*rs, "--method", t, "--tasks", "test", "--run", f"{FINAL}/calc", *sh, *w]))
    if strategy:
        for s in m["shards"]:
            out.append((f"Should: strategy {strategy} on test{f", shard {s}" if s else ""}",
                        [*rs, "--method", strategy, "--tasks", "test", "--run", f"{FINAL}/main",
                         *(["--shard", f"{s}/{N_SHARDS}"] if s else []), *w]))
    for kind in ("noise", "shuffled"):
        for s in m["shards"]:
            out.append((f"Could: {kind} control, tier2{f", shard {s}" if s else ""}",
                        [*rs, "--method", "tier2", "--tasks", "control", "--control", kind, "--run", f"{FINAL}/{kind}",
                         *(["--shard", f"{s}/{N_SHARDS}"] if s else []), *w]))
    return out


def model_id() -> str | None:
    from agents.providers import _Http
    from agents.providers.ollama_backend import _ollama_host
    try:
        for m in _Http(timeout=5).get(f"{_ollama_host()}/api/tags").json().get("models") or []:
            if MODEL in (m.get("name"), m.get("model")):
                return (m.get("digest") or "")[:12]
    except (OSError, ValueError):
        return None
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True, choices=MACHINES)
    ap.add_argument("--with-strategy", help="also run this strategy on test (only after the team accepts it on dev)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    plan = steps(a.machine, a.with_strategy)
    for k, (label, cmd) in enumerate(plan, 1):
        print(f"{k:2d}. {label}\n    python {' '.join(cmd)}")
    if a.dry_run:
        return 0
    got = model_id()
    if got != MODEL_ID:
        print(f"STOP: Ollama's {MODEL} has ID {got!r}, expected {MODEL_ID} (is Ollama running? same model?)")
        return 1
    env = {**os.environ, "TINYTREND_PROVIDER": "ollama", "TINYTREND_OLLAMA_MODEL": MODEL}
    failed = []
    for k, (label, cmd) in enumerate(plan, 1):
        print(f"\n=== {k}/{len(plan)} {label} ({time.strftime('%a %H:%M')})", flush=True)
        r = subprocess.run([sys.executable, "-u", *cmd], cwd=ROOT, env=env)
        if r.returncode != 0:
            # the gate exits 1 when a check fails: that is a result, not a crash; anything else is retried next time
            failed.append(f"{k}. {label} (exit {r.returncode})")
    print("\nQUEUE DONE" + ("" if not failed else " with problems:\n  " + "\n  ".join(failed)))
    print("Next, once both machines are done: copy the other machine's evaluation/results/qwen3-8b_final/parts/ folders here,\n"
          "then merge each folder with evaluation/scripts/merge_runs.py (--tasks crossing / test / control), as in the README.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
