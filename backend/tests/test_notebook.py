"""Runs the whole evaluation notebook with the scripted fake client (no API key, no cost).
Checks that every cell, including the agent cells, executes. Takes about a minute."""
import shutil
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[2]


def test_notebook_runs_with_fake_agent():
    nb = nbformat.read(ROOT / "evaluation" / "evaluation.ipynb", 4)
    i = next(k for k, c in enumerate(nb.cells) if "from agents.agent import" in c.source)
    nb.cells.insert(i + 1, nbformat.v4.new_code_cell(
        'import os, sys\n'
        'os.environ["ANTHROPIC_API_KEY"] = "fake"\n'
        'sys.path.insert(0, str(ROOT / "backend" / "tests"))\n'
        'from fake_client import FakeClient\n'
        'from agents import agent as _a\n'
        '_a.anthropic.Anthropic = lambda **k: FakeClient()'))
    replaced = 0
    for c in nb.cells:
        if 'RUN_NAME     = f"{PROVIDER}_run1"' in c.source:
            replaced += 1
        c.source = (c.source.replace('PROVIDER     = "gemini"', 'PROVIDER     = "anthropic"')
                    .replace('RUN_NAME     = f"{PROVIDER}_run1"', 'RUN_NAME     = "pytest_fake"')
                    .replace('RUN_LLM_CONTROLS = False', 'RUN_LLM_CONTROLS = True')
                    .replace("MAX_CHILDREN = 10 ", "MAX_CHILDREN = 6 "))
    assert replaced == 1, "RUN_NAME line changed; update this test so it never writes to a real run folder"
    summary = ROOT / "evaluation" / "results" / "latest_summary.json"
    saved = summary.read_bytes() if summary.exists() else None
    try:
        NotebookClient(nb, timeout=600, kernel_name="python3",
                       resources={"metadata": {"path": str(ROOT / "evaluation")}}).execute()
    finally:
        shutil.rmtree(ROOT / "evaluation" / "results" / "pytest_fake", ignore_errors=True)
        if saved is not None:
            summary.write_bytes(saved)
