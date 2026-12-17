"""Build paper/project_report.pdf, the two-page report the course rubric asks for, from paper/project_report.md.

Numbers are slots ({{mae:keep_z:height:12}}) filled from paper/numbers.json and paper/calc_numbers.json, as in
evaluation/scripts/build_paper.py. Needs pandoc and Chrome/Chromium (set CHROME if it is not on the PATH) and pypdf.
Fails if the PDF is longer than two pages.

    python evaluation/scripts/build_project_report.py
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "paper"
MAX_PAGES = 2

CSS = """
@page { size: Letter; margin: 0.6in 0.7in; }
body { font-family: 'Times New Roman', 'Liberation Serif', serif; font-size: 10pt; line-height: 1.28; color: #111;
       max-width: none; margin: 0; }
header { text-align: center; margin-bottom: 6pt; }
h1.title { font-size: 14pt; margin: 0 0 2pt; }
p.subtitle { font-size: 9.5pt; margin: 0; color: #444; }
h2 { font-size: 11pt; margin: 7pt 0 2pt; }
p { margin: 0 0 4pt; text-align: justify; }
ul { margin: 0 0 4pt; padding-left: 14pt; }
li { margin-bottom: 1.5pt; text-align: justify; }
table { table-layout: fixed; border-collapse: collapse; font-size: 9pt; margin: 3pt 0 5pt; width: 100%; }
th, td { border-bottom: 1px solid #bbb; padding: 1.5pt 4pt; text-align: left; }
th { border-bottom: 1.5px solid #333; }
th:not(:first-child), td:not(:first-child) { text-align: center; }
th:first-child { width: 24%; }
code { font-size: 9pt; }
p.small { font-size: 8.5pt; color: #444; margin-top: 6pt; }
mark { background: #fff3a8; }
"""


def main() -> int:
    sys.path.insert(0, str(ROOT / "evaluation" / "scripts"))
    from fill_numbers import fill, load   # {{slots}} -> numbers from the result files

    md = (P / "project_report.md").read_text(encoding="utf-8")
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    md, missing = fill(md, *load(P))
    if missing:
        print(f"{len(missing)} number slots still missing (shown highlighted): {', '.join(missing[:6])}")
    work = P / "_work"
    work.mkdir(exist_ok=True)
    src, html_path, pdf = work / "project_report.md", work / "project_report.html", P / "project_report.pdf"
    src.write_text(md, encoding="utf-8")
    subprocess.run(["pandoc", str(src), "-s", "--from", "markdown", "--to", "html5", "--metadata", "lang=en",
                    "-o", str(html_path)], check=True)
    html = html_path.read_text(encoding="utf-8")
    html = re.sub(r"\[\[(TBD[^\]]*)\]\]", r"<mark>[\1]</mark>", html)
    html = html.replace("</head>", f"<style>{CSS}</style></head>", 1)
    html = re.sub(r"<style>\s*html \{.*?</style>", "", html, count=1, flags=re.S)   # drop pandoc's default style
    html = re.sub(r"<colgroup>.*?</colgroup>", "", html, flags=re.S)   # equal columns, not pandoc's dash widths
    html_path.write_text(html, encoding="utf-8")

    chrome = os.environ.get("CHROME") or shutil.which("google-chrome") or shutil.which("chromium") \
        or shutil.which("chromium-browser") or "/opt/pw-browsers/chromium"
    subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html_path.as_uri()], check=True, capture_output=True)
    from pypdf import PdfReader
    n = len(PdfReader(pdf).pages)
    print(f"{pdf.relative_to(ROOT)}: {n} pages (limit {MAX_PAGES})")
    return 0 if n <= MAX_PAGES and not missing else 1


if __name__ == "__main__":
    sys.exit(main())
