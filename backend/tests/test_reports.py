"""Offline checks that evaluated results make it into the paper and the app."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from evaluation.calc_items import build_calc_items

ROOT = Path(__file__).resolve().parents[2]


def test_forecast_report_reproduces_held_out_baseline_and_exports_app_summary(tmp_path):
    paper = tmp_path / "paper"
    summary = tmp_path / "app" / "latest_summary.json"
    subprocess.run(
        [sys.executable, str(ROOT / "evaluation" / "scripts" / "paper_results.py"), "--out", str(paper),
         "--app-summary", str(summary)],
        check=True, capture_output=True, text=True, timeout=90,
    )

    numbers = json.loads((paper / "numbers.json").read_text(encoding="utf-8"))
    accuracy = json.loads(summary.read_text(encoding="utf-8"))
    assert (accuracy["split"], accuracy["n_children"], accuracy["n_tasks"]) == ("test", 102, 791)
    assert numbers["n_tasks_crossing"] == 100
    assert accuracy["summary"] == numbers["summary"]
    assert {row["method"] for row in accuracy["summary"]} == {"keep_z", "keep_z_mean3", "z_trend", "ridge_z"}
    year_height = next(row for row in accuracy["summary"] if
                       (row["method"], row["measure"], row["horizon_m"]) == ("keep_z", "height", 12))
    assert year_height["MAE"] == pytest.approx(1.09, abs=0.01)
    assert "TBD" in (paper / "tables.md").read_text(encoding="utf-8")
    fixtures = paper / "figures"
    for name in ("fig1_mae_by_method.png", "fig2_paired_vs_keepz.png", "fig3_mae_by_age.png"):
        assert (fixtures / name).stat().st_size > 0
    controls, = fixtures.glob("*_controls.png")
    assert controls.stat().st_size > 0


def test_calculator_report_rescores_answers_and_exports_paired_h3(tmp_path):
    items = {}
    for item in build_calc_items("dev"):
        if item.trap == "none":
            items.setdefault(item.child_id, item)
        if len(items) == 2:
            break
    answers = []
    for item in items.values():
        for tier, offset in ((0, 0.5), (1, 0.0)):
            answers.append({"method": f"calc_tier{tier}", "item_id": item.item_id, "split": "dev",
                            "valid": True, "reference": item.true_reference, "z": item.true_z + offset,
                            "percentile": item.true_percentile, "silent_failure": False})
    raw = tmp_path / "calc.jsonl"
    raw.write_text("".join(json.dumps(answer) + "\n" for answer in answers), encoding="utf-8")
    paper = tmp_path / "paper"
    subprocess.run(
        [sys.executable, str(ROOT / "evaluation" / "scripts" / "calc_report.py"), "--file", str(raw),
         "--split", "dev", "--out", str(paper), "--audit", "4"],
        check=True, capture_output=True, text=True, timeout=90,
    )

    report = json.loads((paper / "calc_numbers.json").read_text(encoding="utf-8"))
    assert report["h3"] == {"diff": -1.0, "ci": [-1.0, -1.0], "items": 2, "children": 2, "supported": True}
    assert report["methods"]["calc_tier0"]["silent_failure"] == {"rate": 1.0, "n": 2, "of": 2}
    assert report["methods"]["calc_tier1"]["silent_failure"] == {"rate": 0.0, "n": 0, "of": 2}
    with (paper / "calc_audit.csv").open(newline="") as audit_file:
        audit = list(csv.DictReader(audit_file))
    assert {(row["method"], row["label"]) for row in audit} == {
        ("calc_tier0", "arithmetic"), ("calc_tier1", "ok"),
    }
    chart, = (paper / "figures").glob("fig*_calc.png")
    assert chart.stat().st_size > 0
