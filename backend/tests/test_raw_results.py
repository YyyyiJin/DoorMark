"""evaluation/results/: the committed raw rows reproduce the report's headline numbers exactly (H1, a MAE, H3)."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation" / "scripts"))
import calc_report as C  # noqa: E402
import paper_results as P  # noqa: E402
from evaluation import metrics as M  # noqa: E402

RUN = ROOT / "evaluation" / "results" / "qwen3-8b_final"
NUMS = json.loads((ROOT / "paper" / "numbers.json").read_text(encoding="utf-8"))
CALC = json.loads((ROOT / "paper" / "calc_numbers.json").read_text(encoding="utf-8"))


def test_the_test_run_is_complete():
    main = pd.read_json(RUN / "main.jsonl", lines=True)
    log = pd.read_json(RUN / "main_agent_log.jsonl", lines=True)
    assert set(main.split) == {"test"} and main.child_id.nunique() == 102
    assert (main.groupby("method").task_id.nunique() == 791).all() and len(log) == 5 * 791
    assert not main.duplicated(["method", "rep", "task_id", "target_age_months", "measure"]).any()
    joined = main.merge(log, on=["method", "rep", "task_id"], how="left", indicator=True)
    assert (joined._merge == "both").all()   # every forecast row has its log row, as evaluation/results/README.md says


def test_raw_rows_reproduce_h1_and_a_reported_mae():
    df = M.load_predictions(RUN / "main.jsonl")
    assert P.pooled_paired(df, "agent_tier2", "agent_tier0")["height"] == NUMS["primary"]["H1 agent_tier2 - agent_tier0"]["height"]
    pt = M.per_target(df)
    mae = pt[(pt.method == "agent_tier2") & (pt.measure == "height") & (pt.horizon == 12) & ~pt.crosses_24m].abs_err.mean()
    (row,) = [r for r in NUMS["summary"] if r["method"] == "agent_tier2" and r["measure"] == "height" and r["horizon_m"] == 12]
    assert mae == row["MAE"]


def test_raw_answers_reproduce_h3_after_rescoring():
    df = C.load(RUN / "calc.jsonl", "test")
    assert C.paired_boot(df, "calc_tier1", "calc_tier0") == CALC["h3"]
    stored = pd.read_json(RUN / "calc.jsonl", lines=True)
    # the stored scores predate the "null"-warning fix (evaluation/results/README.md): one answer differs
    assert stored[stored.method == "calc_tier1"].silent_failure.sum() == 5
    assert df[df.method == "calc_tier1"].silent_failure.sum() == 6
