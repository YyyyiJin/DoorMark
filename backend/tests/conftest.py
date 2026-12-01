"""Stop early, with the fix, when the data files have not been built (they are not committed; see data_prep.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_prep  # noqa: E402


def pytest_sessionstart(session):
    problems = data_prep.verify()
    if problems:
        pytest.exit("data files not ready (" + "; ".join(problems) + "). " + data_prep.MISSING_HINT, returncode=2)
