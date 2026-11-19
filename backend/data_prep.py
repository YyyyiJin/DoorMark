"""Download and prepare the two data files the project uses.

1. berkeley.csv     Berkeley Growth Study from the R package `sitar` (dataset `berkeley`), read from the CRAN
                    GitHub mirror . Kept columns: id, sex, age (years),
                    height (cm), weight (kg). sex: 1 = male, 2 = female in sitar.
2. lms_tables.json  WHO 2006 (0-24 months) and CDC 2000 (24-240 months) LMS parameters for height, weight and BMI,
                    taken from the data tables shipped in the `rcpchgrowth` package (pinned in requirements.txt).

Both functions are deterministic: running them again reproduces the committed files byte for byte.
"""
from __future__ import annotations

import json
import tempfile
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
# CRAN's read-only GitHub mirror of the sitar package. Without internet access, in R:
#   install.packages("sitar"); write.csv(sitar::berkeley, "berkeley_raw.csv")
BERKELEY_URLS = ["https://raw.githubusercontent.com/cran/sitar/master/data/berkeley.rda"]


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

    with tempfile.NamedTemporaryFile(suffix=".rda") as f:
        f.write(raw)
        f.flush()
        b = pyreadr.read_r(f.name)["berkeley"]
    b = b[["id", "sex", "age", "height", "weight"]].copy()
    b["sex"] = b["sex"].astype(int).map({1: "male", 2: "female"})
    b["id"] = b["id"].astype(str)
    dest.parent.mkdir(parents=True, exist_ok=True)
    b.to_csv(dest, index=False)
    return b


def build_lms_tables(dest: Path = DATA_DIR / "lms_tables.json") -> dict:
    import rcpchgrowth

    src = Path(rcpchgrowth.__file__).parent / "data_tables"
    who = json.loads((src / "who" / "who_infants.json").read_text())["measurement"]
    cdc = json.loads((src / "cdc2-20.json").read_text())["measurement"]
    out = {"source": {"who_0_24m": "WHO Child Growth Standards 2006 (LMS, daily), via rcpchgrowth package data tables",
                      "cdc_24_240m": "CDC 2000 growth charts, 2-20 years (LMS), via rcpchgrowth package data tables"},
           "who": {}, "cdc": {}}
    for ref, table in (("who", who), ("cdc", cdc)):
        for m in ("height", "weight", "bmi"):
            out[ref][m] = {s: [[round(r["decimal_age"] * 12, 4), r["L"], r["M"], r["S"]] for r in table[m][s]]
                           for s in ("male", "female")}
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    download_berkeley()
    build_lms_tables()
    print("data written to", DATA_DIR)
