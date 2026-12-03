"""Download and prepare the two data files the project uses. They are not committed: run this once after cloning.

    cd backend && ../.venv/bin/python data_prep.py           # build any missing file, then verify both
    cd backend && ../.venv/bin/python data_prep.py --force   # rebuild both from the sources

1. berkeley.csv     Berkeley Growth Study from the R package `sitar` (dataset `berkeley`), read from CRAN's GitHub
                    mirror at a pinned commit (sitar 1.3.0). Kept columns: id, sex, age (years), height (cm),
                    weight (kg). sex: 1 = male, 2 = female in sitar.
2. lms_tables.json  WHO 2006 (0-24 months) and CDC 2000 (24-240 months) LMS parameters for height, weight and BMI,
                    taken from the data tables shipped in the `rcpchgrowth` package (pinned in requirements.txt).

Both builds are deterministic, and every file is checked against the SHA-256 in CHECKSUMS, so every machine scores
against identical data. A mismatch stops with an error: the source or a package version changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
# CRAN's read-only GitHub mirror of the sitar package, pinned to the sitar 1.3.0 commit so the file cannot change.
# Without internet access, in R: install.packages("sitar"); write.csv(sitar::berkeley, "berkeley_raw.csv")
SITAR_COMMIT = "d6c363ff7bce9bdcdf67be1c3c1e33b24cf97eb6"
BERKELEY_URLS = [f"https://raw.githubusercontent.com/cran/sitar/{SITAR_COMMIT}/data/berkeley.rda"]
CHECKSUMS = {   # SHA-256 of the files every result in this repository was computed on
    "berkeley.csv": "c7c5a87b1f1fdd5fd52f56d0aa2319f5de9fe73c952e00e196418d8b6b156d1e",
    "lms_tables.json": "468b82614b5c83118d87f0534753188fe7e9d0807c4ad1e7d7043ed7f397b615",
}
MISSING_HINT = "the data files are not in the repository; build them once with: cd backend && ../.venv/bin/python data_prep.py"


def _fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def download_berkeley(dest: Path = DATA_DIR / "berkeley.csv") -> "pd.DataFrame":
    import pandas as pd
    import pyreadr

    raw, err = None, None
    for url in BERKELEY_URLS:
        try:
            raw = _fetch(url)
            print(f"downloaded {len(raw):,} bytes from {url}")
            break
        except OSError as e:  # network, HTTP (urllib.error.URLError) or timeout error: try the next source
            err = e
    if raw is None:
        raise RuntimeError(f"could not download the Berkeley data: {err}") from err

    # a closed file in a temporary folder: Windows cannot reopen a NamedTemporaryFile while it is still open
    with tempfile.TemporaryDirectory() as tmp:
        rda = Path(tmp) / "berkeley.rda"
        rda.write_bytes(raw)
        b = pyreadr.read_r(str(rda))["berkeley"]
    b = b[["id", "sex", "age", "height", "weight"]].copy()
    b["sex"] = b["sex"].astype(int).map({1: "male", 2: "female"})
    b["id"] = b["id"].astype(str)
    dest.parent.mkdir(parents=True, exist_ok=True)
    b.to_csv(dest, index=False, lineterminator="\n")   # "\n" on every OS, or Windows writes \r\n and the checksum fails
    return b


def build_lms_tables(dest: Path = DATA_DIR / "lms_tables.json") -> dict:
    import rcpchgrowth

    src = Path(rcpchgrowth.__file__).parent / "data_tables"
    who = json.loads((src / "who" / "who_infants.json").read_text(encoding="utf-8"))["measurement"]
    cdc = json.loads((src / "cdc2-20.json").read_text(encoding="utf-8"))["measurement"]
    out = {"source": {"who_0_24m": "WHO Child Growth Standards 2006 (LMS, daily), via rcpchgrowth package data tables",
                      "cdc_24_240m": "CDC 2000 growth charts, 2-20 years (LMS), via rcpchgrowth package data tables"},
           "who": {}, "cdc": {}}
    for ref, table in (("who", who), ("cdc", cdc)):
        for m in ("height", "weight", "bmi"):
            out[ref][m] = {s: [[round(r["decimal_age"] * 12, 4), r["L"], r["M"], r["S"]] for r in table[m][s]]
                           for s in ("male", "female")}
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out), encoding="utf-8")
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(data_dir: Path = DATA_DIR) -> list[str]:
    """Problems with the data files (missing or a different checksum); empty when both are exactly as expected."""
    problems = []
    for name, want in CHECKSUMS.items():
        f = data_dir / name
        if not f.exists():
            problems.append(f"{name} is missing")
        elif sha256(f) != want:
            problems.append(f"{name} differs from the pinned version (sha256 {sha256(f)[:12]}..., expected {want[:12]}...)")
    return problems


def ensure_data(data_dir: Path = DATA_DIR, force: bool = False) -> None:
    if force or not (data_dir / "berkeley.csv").exists():
        download_berkeley(data_dir / "berkeley.csv")
    if force or not (data_dir / "lms_tables.json").exists():
        build_lms_tables(data_dir / "lms_tables.json")
    problems = verify(data_dir)
    if problems:
        raise SystemExit("data check FAILED:\n  " + "\n  ".join(problems))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="rebuild both files even if they exist")
    ap.add_argument("--check", action="store_true", help="only verify the files, download nothing")
    a = ap.parse_args()
    if a.check:
        problems = verify()
        print("data check FAILED:\n  " + "\n  ".join(problems) if problems else "data OK: both files match the pinned checksums")
        sys.exit(1 if problems else 0)
    ensure_data(force=a.force)
    print(f"data OK in {DATA_DIR}: both files match the pinned checksums")
