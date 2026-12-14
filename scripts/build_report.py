#!/usr/bin/env python3
"""Assemble the final report: the report itself, then the supporting pages as appendices.

    python scripts/build_report.py

Writes docs/final-report.md, and docs/final-report.pdf when pandoc and wkhtmltopdf are available.
The main report is the argument; the appendices carry the measurements it refers to, so a reader
who wants to check a number can follow it without leaving the document.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
OUT = DOCS / "final-report.md"
PDF = DOCS / "final-report.pdf"

MAIN = "implementation-report.md"
APPENDICES = [
    ("A", "coupled-network.md"),
    ("B", "decision-trace.md"),
    ("C", "evaluation-comparison.md"),
    ("D", "results-ppo.md"),
    ("E", "results-dqn.md"),
    ("F", "results-v2.md"),
    ("G", "results-varying-demand.md"),
    ("H", "explainability.md"),
    ("I", "explainability-dqn.md"),
    ("J", "what-the-policy-learned.md"),
    ("K", "results-skip.md"),
    ("L", "results-coordination.md"),
    ("M", "requirements-coverage.md"),
]

COVER = """# Reinforcement Learning project: traffic signal control with a four-member team

Final report, Phase 2 and Phase 3.

Faculty of Computers and Information, Helwan National University.

| Team member | Student ID |
| --- | --- |
| ابراهيم حمدى ابراهيم محمد | 931230009 |
| زينب احمد انور خليل | 931230127 |
| احمد رجب صابر عبدالجليل | 931230026 |
| افنان محمد امين سعد | 931250541 |

| Project details | |
| --- | --- |
| Repository | https://github.com/ZeinbAhmed21/rl-traffic-signal-control |
| Simulation | SUMO 1.29, 2 x 2 grid, four signalised junctions |

This document is the implementation report followed by its appendices. The main report is the
argument; the appendices are the measurements it refers to, kept in full so every number in the
report can be traced to the run that produced it.
"""


def strip_title(text: str) -> str:
    """Drop the first H1 so appendices can carry their own heading."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("# "):
            del lines[index]
            break
    return "\n".join(lines).strip()


def main() -> int:
    parts = [COVER, "\n\\newpage\n"]
    parts.append((DOCS / MAIN).read_text(encoding="utf-8"))
    for letter, name in APPENDICES:
        path = DOCS / name
        if not path.exists():
            print(f"missing appendix {name}, skipped")
            continue
        text = path.read_text(encoding="utf-8")
        title = next(line[2:] for line in text.splitlines() if line.startswith("# "))
        parts.append(f"\n\n## Appendix {letter}: {title}\n\n{strip_title(text)}")
    report = "\n".join(parts)
    OUT.write_text(report, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(report.splitlines())} lines)")

    if shutil.which("pandoc") and shutil.which("wkhtmltopdf"):
        css = (
            "body{font-family:Georgia,serif;max-width:52em;margin:2em auto;line-height:1.5;color:#1b1b1b}"
            "h1,h2{font-family:Helvetica,Arial,sans-serif}"
            "table{border-collapse:collapse;width:100%;font-size:0.84em;margin:1em 0}"
            "th,td{border:1px solid #bbb;padding:4px 6px;text-align:left}th{background:#f0f0f0}"
            # wkhtmltopdf splits a table row across a page break unless the table itself refuses
            # to break (page-break-inside on a row alone is not enough in this renderer), and it
            # repeats the head on each page only when the head is a real table head group. A table
            # taller than one page still breaks, with the head repeated.
            "table{page-break-inside:avoid}"
            "tr,td,th{page-break-inside:avoid}"
            "thead{display:table-header-group}"
            "h1,h2,h3,h4{page-break-after:avoid}"
            "img{max-width:100%}code{font-size:0.9em;background:#f4f4f4;padding:1px 3px}"
            ".page-break{page-break-after:always}"
        )
        with TemporaryDirectory(dir=DOCS) as scratch:
            html = Path(scratch) / "report.html"
            header = Path(scratch) / "style.html"
            header.write_text(f"<style>{css}</style>", encoding="utf-8")
            body = "\n".join(report.splitlines()[1:]).replace(
                r"\newpage", '<div class="page-break"></div>'
            )
            subprocess.run([
                "pandoc", "-f", "markdown", "-t", "html5", "-s",
                "--metadata", "title=Reinforcement Learning project: traffic signal control with a four-member team",
                "--include-in-header", str(header), "-o", str(html),
            ], check=True, input=body.encode("utf-8"), cwd=DOCS)
            # Relative figure paths in the report are based on docs/.
            html.write_text(html.read_text(encoding="utf-8").replace(
                "<head>", f'<head><base href="{DOCS.as_uri()}/">', 1
            ), encoding="utf-8")
            subprocess.run(["wkhtmltopdf", "--enable-local-file-access", "-q", str(html), str(PDF)], check=True)
        print(f"wrote {PDF.relative_to(ROOT)}")
    else:
        print("pandoc or wkhtmltopdf not found; the markdown report is written, the PDF is not")
    return 0


if __name__ == "__main__":
    sys.exit(main())
