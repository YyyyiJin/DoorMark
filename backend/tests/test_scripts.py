"""The scripts that turn saved answers into the report and the app's settings, run end to end on small inputs."""
import json
import sys
from pathlib import Path

import pytest

from evaluation.runner import score_rows
from evaluation.task_sets import main_tasks
from growth import growth_ref as gr
from growth.baselines import baseline_forecast

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation" / "scripts"))
import agent_analysis  # noqa: E402
import fill_numbers  # noqa: E402
import make_recommendation  # noqa: E402


def test_the_saved_app_recommendation_is_reproduced_exactly(tmp_path):
    """evaluation/results/recommendation.json is what the app serves; rebuilding it from the data must give the same file."""
    out = tmp_path / "recommendation.json"
    assert make_recommendation.main(["--out", str(out)]) == 0
    saved = json.loads((ROOT / "evaluation" / "results" / "recommendation.json").read_text(encoding="utf-8"))
    rebuilt = json.loads(out.read_text(encoding="utf-8"))
    # the ridge weights come from a linear solve: their last digits differ between platforms' maths libraries
    w_saved, w_rebuilt = saved["ridge"].pop("weights"), rebuilt["ridge"].pop("weights")
    assert w_saved.keys() == w_rebuilt.keys()
    for m in w_saved:
        assert w_rebuilt[m] == pytest.approx(w_saved[m], rel=1e-9, abs=1e-12)
    assert {k: v for k, v in rebuilt.items() if k not in ("created_utc", "commit")} == \
           {k: v for k, v in saved.items() if k not in ("created_utc", "commit")}
    assert json.loads((tmp_path / "selection.json").read_text(encoding="utf-8")) == \
           json.loads((ROOT / "evaluation" / "results" / "selection.json").read_text(encoding="utf-8"))
    assert rebuilt["selected_on"] == "dev" and rebuilt["ranges_from"] == "test"


def test_make_recommendation_needs_a_run_for_an_ai_candidate(tmp_path):
    with pytest.raises(SystemExit):
        make_recommendation.main(["--strategy", "strat_pct", "--out", str(tmp_path / "r.json")])
    with pytest.raises(SystemExit, match="not found"):
        make_recommendation.read_rows(tmp_path / "missing.jsonl", "strat_pct")
    p = tmp_path / "dev.jsonl"
    p.write_text(json.dumps({"method": "keep_z", "rep": 0}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no strat_pct rows"):
        make_recommendation.read_rows(p, "strat_pct")


def _agent_run(folder: Path, n_tasks: int = 8, move_z: float = 1.0):
    """A saved agent run without keep_z rows: every forecast is keep_z moved `move_z` up, with one explanation each."""
    folder.mkdir()
    rows, logs = [], []
    for t in main_tasks("dev")[:n_tasks]:
        keep = baseline_forecast("keep_z", t.sex, t.history, t.target_ages)["predictions"]
        preds = []
        for p in keep:
            a = p["target_age_months"]
            z = gr.compute_zscore(t.sex, a, "height", p["height_cm"])["z"] + move_z
            preds.append({**p, "height_cm": round(gr.value_from_zscore(t.sex, a, "height", z)["value"], 1)})
        rows += score_rows(t, "agent_tier2", 0, {"valid": True, "predictions": preds})
        h = preds[-1]["height_cm"]
        right = round(gr.compute_zscore(t.sex, preds[-1]["target_age_months"], "height", h)["percentile"])
        logs.append({"method": "agent_tier2", "task_id": t.task_id, "rep": 0, "valid": True, "turns": 3,
                     "tool_calls": [{}, {}], "input_tokens": 900, "output_tokens": 300, "seconds": 20.0,
                     "explanation": f"Height will be {h:.1f} cm ({right}th percentile). "
                                    f"Later {h:.1f} cm ({(right + 45) % 100}th percentile)."})
    logs.append({**logs[0], "infra_error": True})   # infra failures are left out of the cost numbers
    (folder / "agent_tier2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (folder / "agent_tier2_agent_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in logs), encoding="utf-8")
    return rows


def test_agent_analysis_end_to_end_on_a_run_without_keep_z_rows(tmp_path):
    rows = _agent_run(tmp_path / "run")
    out = tmp_path / "out"
    assert agent_analysis.main(["--from", str(tmp_path / "run"), "--out", str(out)]) == 0
    res = json.loads((out / "agent_analysis.json").read_text(encoding="utf-8"))["methods"]["agent_tier2"]

    e = res["explanations"]
    assert (e["n"], e["claims"], e["unsupported_claims"], e["explanations_with_unsupported"]) == (8, 16, 8, 8)
    assert e["by_kind"]["value"] == [16, 8]

    heights = [r for r in rows if r["measure"] == "height"]
    m = res["moves"]
    assert m["values"] == len(rows) and m["big_moves"] == len(heights)   # every height moved 1 z; weights did not
    assert res["cost"] == {**res["cost"], "forecasts": 8, "median_turns": 3.0, "mean_tool_calls": 2.0,
                           "median_seconds": 20.0}
    c = res["calibrated"]
    assert c["height_mae_keep_z"] is not None   # keep_z was recomputed for the same tasks
    assert c["weight_mae_agent"] == pytest.approx(c["weight_mae_keep_z"])
    assert (out / "fig_moves.png").stat().st_size > 1000
    md = (out / "agent_analysis.md").read_text(encoding="utf-8")
    assert "| agent_tier2 | 8 | 8 | 16 | 8 (50.0%) | 8 (100.0%) |" in md


def test_agent_analysis_value_helper_stays_on_the_chart():
    at = lambda z: gr.value_from_zscore("male", 60.0, "height", z)["value"]
    assert agent_analysis._value("male", 60.0, "height", 0.3) == pytest.approx(at(0.3))
    assert agent_analysis._value("male", 60.0, "height", 9.0) == pytest.approx(at(4.0))   # capped at 4 z
    assert agent_analysis._value("male", 60.0, "height", -9.0) == pytest.approx(at(-4.0))
    assert agent_analysis._value("male", 300.0, "height", 0.0) is None   # past the reference: no value


def test_fill_numbers_cli_lists_every_slot_and_writes_the_sheet(tmp_path, monkeypatch, capsys):
    (tmp_path / "report.md").write_text("keep_z {{mae:keep_z:height:12}} cm, tier 2 {{mae:agent_tier2:height:12}}"
                                        " cm, again {{mae:keep_z:height:12}}. [[TBD: say why]] [[CHOOSE ONE: a | b]]", encoding="utf-8")
    (tmp_path / "numbers.json").write_text(json.dumps({"summary": [
        {"method": "keep_z", "measure": "height", "horizon_m": 12, "MAE": 1.094, "bias": 0.1}]}), encoding="utf-8")
    monkeypatch.setattr(fill_numbers, "P", tmp_path)
    real_load = fill_numbers.load
    monkeypatch.setattr(fill_numbers, "load", lambda paper=tmp_path: real_load(paper))
    assert fill_numbers.main(["--sheet"]) == 0
    printed = capsys.readouterr().out
    assert "1 of 2 slots filled; 2 sentences still need a person" in printed
    sheet = (tmp_path / "numbers_sheet.md").read_text(encoding="utf-8")
    assert "| `mae:keep_z:height:12` | 1.09 |" in sheet and "| `mae:agent_tier2:height:12` | missing |" in sheet


def test_move_analysis_counts_moves_by_age_band():
    import pandas as pd
    import move_analysis as MA
    o = pd.DataFrame({"band": ["9-13 y"] * 4, "measure": ["height"] * 4, "move": [0.0, 0.3, 0.2, -0.1],
                      "real": [0.0, -0.1, 0.0, 0.0], "k_err": [1.0, 1.0, 1.0, 1.0], "a_err": [1.0, 2.0, 1.5, 1.2]})
    o["band"] = pd.Categorical(o.band, categories=[b[2] for b in MA.BANDS])
    (r,) = MA.by_band(o)
    assert r["moved"] == 0.75 and r["upward_of_moved"] == 2 / 3 and r["mae_moved_method"] == pytest.approx(4.7 / 3)
    assert r["mean_move"] == pytest.approx(0.1) and r["mae_keep_z"] == 1.0


def test_move_analysis_big_moves_share_of_extra_error():
    import pandas as pd
    import move_analysis as MA
    o = pd.DataFrame({"measure": ["height"] * 4 + ["weight"], "move": [0.0, 0.7, -0.9, 0.1, 2.0],
                      "k_err": [1.0] * 5, "a_err": [1.0, 3.0, 2.0, 2.0, 9.0]})
    b = MA.big_moves(o)   # extra error 0 + 2 + 1 + 1 = 4, of which the two big moves carry 3; weight is ignored
    assert b["targets"] == 4 and b["big"] == 0.5 and b["share_of_extra_error"] == 0.75 and b["mae_big_method"] == 2.5
