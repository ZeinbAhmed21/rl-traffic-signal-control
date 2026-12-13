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
]

COVER = """# Reinforcement Learning project: traffic signal control with four agents

Final report, Phase 2 and Phase 3.

Faculty of Computers and Information, Helwan National University.

| | |
| --- | --- |
| Team member | Zeinab Ahmed (931230127) |
| Repository | https://github.com/ZeinbAhmed21/rl-traffic-signal-control |
| Code state | branch `feature/reward-v2`; it reaches `main` when the open pull request is merged |
| Simulation | SUMO 1.29, 2 x 2 grid, four signalised junctions |

This document is the implementation report followed by its appendices. The main report is the
argument; the appendices are the measurements it refers to, kept in full so every number in the
report can be traced to the run that produced it.
"""


def strip_title(text: str) -> str:
    """Drop the leading H1 so appendices can carry their own heading."""
    lines = text.splitlines()
    if lines and lines[0].startswith("# "):
        return "\n".join(lines[1:]).lstrip("\n")
    return text


def main() -> int:
    parts = [COVER, "\n\\newpage\n"]
    parts.append((DOCS / MAIN).read_text())
    for letter, name in APPENDICES:
        path = DOCS / name
        if not path.exists():
            print(f"missing appendix {name}, skipped")
            continue
        title = path.read_text().splitlines()[0].lstrip("# ").strip()
        parts.append(f"\n\n## Appendix {letter}: {title}\n\n{strip_title(path.read_text())}")
    OUT.write_text("\n".join(parts))
    print(f"wrote {OUT.relative_to(ROOT)} ({len(OUT.read_text().splitlines())} lines)")

    if shutil.which("pandoc") and shutil.which("wkhtmltopdf"):
        css = (
            "body{font-family:Georgia,serif;max-width:52em;margin:2em auto;line-height:1.5;color:#1b1b1b}"
            "h1,h2{font-family:Helvetica,Arial,sans-serif}"
            "table{border-collapse:collapse;width:100%;font-size:0.84em;margin:1em 0}"
            "th,td{border:1px solid #bbb;padding:4px 6px;text-align:left}th{background:#f0f0f0}"
            "img{max-width:100%}code{font-size:0.9em;background:#f4f4f4;padding:1px 3px}"
        )
        html = DOCS / "final-report.html"
        # the cover heading is already the document title; drop it for the PDF so it is not printed twice
        body = DOCS / "final-report-body.md"
        lines = OUT.read_text().splitlines()
        body.write_text("\n".join(lines[1:]) if lines and lines[0].startswith("# ") else OUT.read_text())
        subprocess.run([
            "pandoc", str(body), "-f", "markdown", "-t", "html5", "-s",
            "--metadata", "title=Traffic signal control with four agents: final report",
            "--include-in-header", "/dev/stdin", "-o", str(html),
            f"--resource-path={DOCS}",
        ], check=True, input=f"<style>{css}</style>".encode())
        subprocess.run(["wkhtmltopdf", "--enable-local-file-access", "-q", str(html), str(PDF)], check=True)
        print(f"wrote {PDF.relative_to(ROOT)}")
    else:
        print("pandoc or wkhtmltopdf not found; the markdown report is written, the PDF is not")
    return 0


if __name__ == "__main__":
    sys.exit(main())
