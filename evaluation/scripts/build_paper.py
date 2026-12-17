"""Build paper/report.pdf from paper/report.md (+ paper/tables.md, paper/figures/).

Needs pandoc and Playwright (Chromium). Run evaluation/scripts/paper_results.py first.
Prints the number of pages of main text (before References), which the course limits to 3.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "paper"

CSS = """
@page { size: Letter; margin: 0.8in 0.85in; }
body { font-family: 'Times New Roman', 'Liberation Serif', serif; font-size: 10.5pt; line-height: 1.32; color: #111; max-width: none; margin: 0; }
header { text-align: center; margin-bottom: 10pt; }
h1.title { font-size: 15pt; margin: 0 0 4pt; }
p.subtitle { font-size: 10.5pt; margin: 0; color: #444; }
p.author, p.date { margin: 2pt 0; font-size: 10pt; }
h2 { font-size: 12pt; margin: 10pt 0 3pt; }
p { margin: 0 0 5pt; text-align: justify; }
ul, ol { margin: 0 0 5pt; padding-left: 18pt; }
li { margin-bottom: 2pt; }
table { border-collapse: collapse; font-size: 8.5pt; margin: 4pt 0 10pt; width: 100%; }
th, td { border-bottom: 1px solid #bbb; padding: 2pt 4pt; text-align: left; }
th { border-bottom: 1.5px solid #333; }
figure { margin: 8pt 0 12pt; page-break-inside: avoid; }
figure img { width: 100%; }
figcaption { font-size: 9pt; }
mark { background: #fff3a8; padding: 0 1pt; }
#references { page-break-before: always; }
code { font-size: 9pt; }
"""


def main():
    md = (P / "report.md").read_text(encoding="utf-8")
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    tables = (P / "tables.md").read_text(encoding="utf-8") if (P / "tables.md").exists() else "(run evaluation/scripts/paper_results.py)"
    tables = re.sub(r"<!--.*?-->", "", tables, flags=re.S)
    if (P / "calc_tables.md").exists():   # Study B, from evaluation/scripts/calc_report.py
        tables += "\n\n" + (P / "calc_tables.md").read_text(encoding="utf-8")
    if (P / "subgroup_tables.md").exists():   # exploratory subgroups, from evaluation/analysis/subgroups/report_tables.py
        tables += "\n\n" + (P / "subgroup_tables.md").read_text(encoding="utf-8")
    md = md.replace("TABLES_PLACEHOLDER", tables)
    sys.path.insert(0, str(ROOT / "evaluation" / "scripts"))
    from fill_numbers import fill, load   # {{slots}} -> numbers from the result files
    md, missing = fill(md, *load(P))
    if missing:
        print(f"{len(missing)} number slots still missing (shown highlighted): {', '.join(missing[:6])}...")
    (P / "_work").mkdir(exist_ok=True)
    src = P / "_work" / "report_full.md"
    src.write_text(md, encoding="utf-8")
    css = P / "_work" / "paper.css"
    css.write_text(CSS, encoding="utf-8")
    html_path = P / "report.html"
    subprocess.run(["pandoc", str(src), "-s", "--from", "markdown", "--to", "html5", "--css", "_work/paper.css",
                    "--metadata", "lang=en", "-o", str(html_path)], check=True, cwd=P)
    html = html_path.read_text(encoding="utf-8")
    html = re.sub(r"\[\[(TBD[^\]]*|CHOOSE ONE:.*?)\]\]", r"<mark>[\1]</mark>", html, flags=re.S)
    html = html.replace('<link rel="stylesheet" href="_work/paper.css" />', f"<style>{CSS}</style>")
    html_path.write_text(html, encoding="utf-8")

    # main-text length: same HTML with everything from References on removed
    main_html = P / "_work" / "main_text.html"
    main_html.write_text(re.sub(r'<h2 id="references".*?</body>', "</body>", html, flags=re.S), encoding="utf-8")
    chrome = os.environ.get("CHROME") or shutil.which("google-chrome") or shutil.which("chromium") \
        or shutil.which("chromium-browser") or "/opt/pw-browsers/chromium"
    for src_html, pdf in [(html_path, P / "report.pdf"), (main_html, P / "_work" / "main_text.pdf")]:
        subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", src_html.as_uri()], check=True, capture_output=True)
    from pypdf import PdfReader
    n_all = len(PdfReader(P / "report.pdf").pages)
    n_main = len(PdfReader(P / "_work" / "main_text.pdf").pages)
    print(f"report.pdf: {n_all} pages in total, main text (before References): {n_main} pages (limit 3)")
    return 0 if n_main <= 3 else 1


if __name__ == "__main__":
    sys.exit(main())
