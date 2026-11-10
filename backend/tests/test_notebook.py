"""Runs the whole evaluation notebook with the scripted fake client (no API key, no cost).
Checks that every cell, including the agent cells, executes. Takes about a minute."""
import shutil
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[2]


def test_notebook_runs_with_fake_agent():
    nb = nbformat.read(ROOT / "notebooks" / "evaluation.ipynb", 4)
    i = next(k for k, c in enumerate(nb.cells) if "from agent import" in c.source)
    nb.cells.insert(i + 1, nbformat.v4.new_code_cell(
        'import os, sys\n'
        'os.environ["ANTHROPIC_API_KEY"] = "fake"\n'
        'sys.path.insert(0, str(ROOT / "backend" / "tests"))\n'
        'from fake_client import FakeClient\n'
        'import agent as _a\n'
        '_a.anthropic.Anthropic = lambda **k: FakeClient()'))
    for c in nb.cells:
        c.source = (c.source.replace('RUN_NAME     = "run1"', 'RUN_NAME     = "pytest_fake"')
                    .replace('RUN_LLM_CONTROLS = False', 'RUN_LLM_CONTROLS = True')
                    .replace("MAX_CHILDREN = 10 ", "MAX_CHILDREN = 4 "))
    summary = ROOT / "results" / "latest_summary.json"
    saved = summary.read_bytes() if summary.exists() else None
    try:
        NotebookClient(nb, timeout=600, kernel_name="python3",
                       resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    finally:
        shutil.rmtree(ROOT / "results" / "pytest_fake", ignore_errors=True)
        if saved is not None:
            summary.write_bytes(saved)
