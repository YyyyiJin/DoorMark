"""Offline checks for the multi-machine evaluation queue."""
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "scripts"))
import run_queue as queue  # noqa: E402


def _flag(command, flag):
    return command[command.index(flag) + 1] if flag in command else None


def _test_jobs(plan):
    jobs = defaultdict(list)
    for _, command in plan:
        tasks = _flag(command, "--tasks")
        if tasks in {"crossing", "test", "control"}:
            key = (tasks, _flag(command, "--method"), _flag(command, "--control"), _flag(command, "--run"))
            jobs[key].append(_flag(command, "--shard"))
    return dict(jobs)


def test_two_machines_partition_every_solo_test_job():
    solo = queue.steps("solo", "pct_retry")
    maximum = queue.steps("max", "pct_retry")
    mini = queue.steps("mini", "pct_retry")
    solo_jobs, max_jobs, mini_jobs = map(_test_jobs, (solo, maximum, mini))
    assert set(solo_jobs) == set(max_jobs) == set(mini_jobs)
    assert len(solo_jobs) == 7
    for job in solo_jobs:
        assert solo_jobs[job] == [None]
        assert max_jobs[job] + mini_jobs[job] == ["1/5", "2/5", "3/5", "4/5", "5/5"]

    assert [command[0] for _, command in maximum[:3]] == [
        "evaluation/scripts/gate.py", "evaluation/scripts/run_strategies.py", "evaluation/scripts/run_strategies.py",
    ]
    assert [_flag(command, "--tasks") for _, command in maximum[1:3]] == ["dev", "dev"]
    assert all(_flag(command, "--shard") in {"4/5", "5/5"} for _, command in mini)


@pytest.mark.parametrize("digest", [None, "different-id"])
def test_queue_does_not_start_with_wrong_model(monkeypatch, capsys, digest):
    monkeypatch.setattr(queue, "model_id", lambda: digest)

    def spawn(*args, **kwargs):
        pytest.fail("Queue started jobs for an unverified model")

    monkeypatch.setattr(queue.subprocess, "run", spawn)
    assert queue.main(["--machine", "mini"]) == 1
    assert f"expected {queue.MODEL_ID}" in capsys.readouterr().out


def test_dry_run_does_not_check_model_or_spawn_work(monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("Dry run contacted the model or started jobs")

    monkeypatch.setattr(queue, "model_id", unexpected)
    monkeypatch.setattr(queue.subprocess, "run", unexpected)
    assert queue.main(["--machine", "mini", "--dry-run"]) == 0
    plan = capsys.readouterr().out
    assert "--shard 4/5" in plan and "--shard 5/5" in plan
    assert "--tasks dev" not in plan


def test_queue_keeps_running_after_a_failed_step(monkeypatch, capsys):
    calls = []

    def run(command, *, cwd, env):
        assert cwd == queue.ROOT
        assert env["TINYTREND_PROVIDER"] == "ollama"
        assert env["TINYTREND_OLLAMA_MODEL"] == queue.MODEL
        calls.append(command)
        return SimpleNamespace(returncode=1 if len(calls) == 1 else 0)

    monkeypatch.setattr(queue, "model_id", lambda: queue.MODEL_ID)
    monkeypatch.setattr(queue.subprocess, "run", run)
    assert queue.main(["--machine", "solo"]) == 0
    assert calls == [[sys.executable, "-u", *command] for _, command in queue.steps("solo", None)]
    log = capsys.readouterr().out
    assert "QUEUE DONE with problems" in log and "exit 1" in log
