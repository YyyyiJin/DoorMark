"""The validation gate's checks (evaluation/scripts/gate.py), on synthetic screen results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "scripts"))
import gate  # noqa: E402
from evaluation.task_sets import task_set  # noqa: E402


def _rows(keep, shift_cm=0.0, invalid=()):
    out = []
    for (tid, t, m), k in keep.items():
        bad = tid in invalid
        out.append({**k, "method": "strat_x", "valid": not bad, "pred": None if bad else k["pred"] + (shift_cm if m == "height" else 0),
                    "pred_z": None if bad else k["pred_z"]})
    return out


def test_gate_passes_an_equal_method_and_fails_a_worse_one():
    tasks = task_set("screen")
    ids = {t.task_id for t in tasks}
    keep = gate.keep_rows(tasks)
    logs = [{"task_id": i, "seconds": 60.0} for i in ids]
    base = gate.numbers(_rows(keep), logs, keep, ids)
    assert base["tasks"] == 24 and base["invalid_forecasts"] == 0 and base["big_move_share"] == 0.0
    assert all(ok for *_, ok in gate.checks(base, base))
    worse = gate.numbers(_rows(keep, shift_cm=3.0), logs, keep, ids)
    failed = [c for c, _, _, ok in gate.checks(worse, base) if not ok]
    assert "height MAE, paired valid" in failed and "valid answers" not in failed
    two_bad = gate.numbers(_rows(keep, invalid=sorted(ids)[:2]), logs, keep, ids)
    assert two_bad["invalid_forecasts"] == 2 and "valid answers" in [c for c, _, _, ok in gate.checks(two_bad, base) if not ok]
    slow = gate.numbers(_rows(keep), [dict(r, seconds=200.0) for r in logs], keep, ids)
    assert "median seconds per forecast" in [c for c, _, _, ok in gate.checks(slow, base) if not ok]


def test_incomplete_runs_are_not_scored():
    tasks = task_set("screen")
    ids = {t.task_id for t in tasks}
    keep = gate.keep_rows(tasks)
    part = [r for r in _rows(keep) if r["task_id"] in sorted(ids)[:8]]
    rows = gate.checks(gate.numbers(part, [], keep, ids), {"height_mae": 1.0})
    assert rows[0][3] is False and rows[-1][1] == "not scored" and len(rows) == 2
