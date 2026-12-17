"""Offline tests for the run-to-report pipeline: control task sets, the merge step and the report's endpoints."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation" / "scripts"))

from evaluation.task_sets import control_children, control_tasks, shard, task_set  # noqa: E402


def _row(method, task, target=60.0, measure="height", pred=110.0, valid=True, rep=0, child="c1", error=None):
    return {"method": method, "rep": rep, "task_id": task, "child_id": child, "target_age_months": target,
            "measure": measure, "pred": pred, "true": 111.0, "valid": valid, "error": error}


def _write(path: Path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_control_tasks_are_fixed_and_shard_invariant():
    kids = control_children()
    assert len(kids) == 30 and kids == control_children()
    assert {t.child_id for t in task_set("control")} == set(kids)
    for kind in ("noise", "shuffled"):
        whole = control_tasks(kind)
        parts = [shard(whole, i, 3) for i in (1, 2, 3)]
        merged = {t.task_id: t.history for p in parts for t in p}
        assert merged == {t.task_id: t.history for t in whole}   # same perturbation whichever machine runs it
    clean = {t.task_id: t.history for t in task_set("control")}
    assert any(t.history != clean[t.task_id] for t in control_tasks("noise"))
    assert all(t.crosses_24m for t in task_set("crossing")) and len(task_set("crossing")) == 100


def test_run_script_rejects_control_without_control_tasks():
    import run_strategies as rs
    with pytest.raises(SystemExit):
        rs.main(["--method", "ridge", "--tasks", "screen", "--control", "noise"])


def test_merge_dedupes_drops_baselines_and_checks_logs(tmp_path):
    import merge_runs as mr
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    _write(a / "agent_tier2__shard-1-of-2.jsonl", [_row("agent_tier2", "t1"), _row("keep_z", "t1")])
    _write(a / "agent_tier2__shard-1-of-2_agent_log.jsonl", [{"method": "agent_tier2", "rep": 0, "task_id": "t1"}])
    _write(b / "agent_tier2__shard-2-of-2.jsonl", [_row("agent_tier2", "t1"), _row("agent_tier2", "t2"),
                                                   _row("agent_tier2", "t3", error="api error: down")])
    _write(b / "agent_tier2__shard-2-of-2_agent_log.jsonl", [{"method": "agent_tier2", "rep": 0, "task_id": "t2"}])
    s = mr.merge([str(a), str(b)], tmp_path / "out" / "main.jsonl", None)
    assert not s["problems"]
    assert s["rows"] == 2 and s["dropped"] == {"infra": 1, "recomputed_baselines": 1, "exact_duplicates": 1}
    assert (tmp_path / "out" / "main_agent_log.jsonl").exists()


def test_merge_refuses_conflicts_missing_logs_and_partial_coverage(tmp_path):
    import merge_runs as mr
    d = tmp_path / "d"
    d.mkdir()
    _write(d / "x.jsonl", [_row("agent_tier0", "t1", pred=100.0), _row("agent_tier0", "t1", pred=101.0)])
    _write(d / "x_agent_log.jsonl", [])
    s = mr.merge([str(d)], tmp_path / "m.jsonl", None)
    assert any("conflicting" in p for p in s["problems"]) and not (tmp_path / "m.jsonl").exists()

    _write(d / "x.jsonl", [_row("agent_tier0", "t1")])
    s = mr.merge([str(d)], tmp_path / "m.jsonl", None)
    assert any("no log entry" in p for p in s["problems"])

    quick = task_set("quick")
    rows = [_row("agent_tier0", quick[0].task_id, child=quick[0].child_id)]
    _write(d / "x.jsonl", rows)
    _write(d / "x_agent_log.jsonl", [{"method": "agent_tier0", "rep": 0, "task_id": quick[0].task_id}])
    s = mr.merge([str(d)], tmp_path / "m.jsonl", "quick")
    assert any("7 of 8 tasks missing" in p for p in s["problems"])
    s = mr.merge([str(d)], tmp_path / "m.jsonl", "quick", allow_partial=True)
    assert not s["problems"] and s["coverage"]["agent_tier0"]["n_missing"] == 7


def _frame(rows):
    df = pd.DataFrame(rows)
    df["horizon"] = 6
    df["crosses_24m"] = False
    df["err"] = df["pred"] - df["true"]
    df["abs_err"] = df["err"].abs()
    df["abs_z_err"] = df["abs_err"] / 10
    df["key"] = df["task_id"] + "|" + df["target_age_months"].astype(str) + "|" + df["measure"]
    return df


def test_primary_endpoint_and_validity():
    import paper_results as pr
    rows = []
    for i, child in enumerate(["c1", "c2", "c3"]):
        for m, pred, valid in (("keep_z", 112.0, True), ("agent_tier2", 111.5, True), ("agent_tier0", 113.0, i != 2)):
            for meas in ("height", "weight"):
                rows.append(_row(m, f"t{i}", measure=meas, pred=pred, valid=valid, child=child))
    df = _frame(rows)
    p = pr.pooled_paired(df, "agent_tier2", "keep_z")
    assert p["height"]["mean_diff"] == pytest.approx(-0.5) and p["height"]["n_children"] == 3
    v = pr.validity(df, "agent_tier0")
    assert v["valid_forecasts"] == pytest.approx(2 / 3) and v["valid_values"] == pytest.approx(2 / 3)
    # the failed forecast is filled in with keep_z's error (1.0), the others keep their own (2.0)
    assert v["mae_keep_z_fallback"]["height"] == pytest.approx((2.0 + 2.0 + 1.0) / 3)
    assert np.isclose(pr.pooled_paired(df, "agent_tier2", "agent_tier0")["weight"]["mean_diff"], -1.5)
