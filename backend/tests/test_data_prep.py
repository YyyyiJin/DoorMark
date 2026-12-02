"""The reference data shipped by the pinned dependency must reproduce the published fixture."""
import data_prep


def test_lms_build_reproduces_the_pinned_checksum(tmp_path):
    output = tmp_path / "lms_tables.json"
    data_prep.build_lms_tables(output)

    assert data_prep.sha256(output) == data_prep.CHECKSUMS[output.name]


def test_data_verifier_distinguishes_missing_and_modified_files(tmp_path):
    (tmp_path / "berkeley.csv").write_text("changed", encoding="utf-8")
    problems = data_prep.verify(tmp_path)

    assert len(problems) == 2
    assert any(problem.startswith("berkeley.csv differs from the pinned version") for problem in problems)
    assert "lms_tables.json is missing" in problems
