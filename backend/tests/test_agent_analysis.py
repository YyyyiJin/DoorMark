"""The explanation checker in evaluation/scripts/agent_analysis.py: right claims pass, wrong ones are caught."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "scripts"))
from agent_analysis import check_explanation  # noqa: E402
from evaluation.tasks import Task  # noqa: E402
from growth import growth_ref as gr  # noqa: E402

TASK = Task("t@4y", "c1", "male", 48.0, [{"age_months": 36.0, "height_cm": 96.0, "weight_kg": 14.5},
                                        {"age_months": 48.0, "height_cm": 103.5, "weight_kg": 16.4}],
            [{"horizon": 12, "age_months": 60.0, "height_cm": 110.0, "weight_kg": 18.4}])
PRED = {(60.0, "height"): 110.0, (60.0, "weight"): 18.4}


def pct(age, measure, value):
    return round(gr.compute_zscore("male", age, measure, value)["percentile"])


def verdicts(text):
    return [c["ok"] for c in check_explanation(text, TASK, PRED)]


def test_value_claims_are_checked_against_the_formula():
    right = pct(60.0, "height", 110.0)
    assert verdicts(f"Height at 5 years is 110.0 cm ({right}th percentile).") == [True]
    assert verdicts(f"Height at 5 years is 110.0 cm ({(right + 30) % 100}th percentile).") == [False]


def test_free_claims_use_the_measure_the_sentence_names():
    h_now = pct(48.0, "height", 103.5)
    assert verdicts(f"His height is near the {h_now}th percentile.") == [True]
    assert verdicts("His height is above the 97th percentile.") == [h_now > 95 or pct(60.0, "height", 110.0) > 95]
    assert verdicts("His weight exceeds the 3rd percentile.") == [True]   # "exceeds" means above
    assert verdicts("Height falls within the 1st-97th percentile range.") == [True]


def test_decimals_do_not_split_sentences_and_text_without_claims_is_empty():
    assert verdicts("He grew 0.43 cm/month. Growth is steady.") == []
    assert len(verdicts("We project 109.7 cm. Height is near the 50th percentile.")) == 1
