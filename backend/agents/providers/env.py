"""Load the repo's .env file. Imported first by providers/__init__.py, before any module reads a setting."""
from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: Path = Path(__file__).resolve().parents[3] / ".env") -> None:
    """Read KEY=value lines from the repo's .env file (gitignored). Variables already set in the shell win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v
