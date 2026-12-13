#!/usr/bin/env python3
"""Assemble gui/index.html from gui/page.html, gui/page.css, gui/page.js and gui/data.json.

The page is a recorded replay, not a simulation: every position, stage, queue and waiting
figure is read from the data file, and every attribution is a real integrated-gradients
result. This script only dresses it, and inlines everything so the page is one file.

    python gui/record_episode.py     # writes gui/data.json from a real SUMO episode
    python gui/build_page.py         # writes gui/index.html

The design is a printed lab report: warm paper with grain, a masthead and metadata strip,
engraved duotone plates for the networks, book serif figures against a clean text face.
Queue load is carried three ways so a hot junction still reads as hot on paper stock: the
fill colour, the weight of the ring, and an engraving hatch once the queue is long.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data.json"
OUT = HERE / "index.html"

MONO = '"DejaVu Sans Mono", ui-monospace, Menlo, Consolas, monospace'
SANS = 'Carlito, "DejaVu Sans", Helvetica, Arial, sans-serif'
BOOK = 'Caladea, "Century Schoolbook L", "DejaVu Serif", Georgia, serif'

VARS = f"""
    --paper: #f2ebdf;
    --paper-2: #ece2d2;
    --ink: #241c14;
    --dim: #6d6153;
    --dim-2: #948575;
    --hair: #d3c3ab;
    --hair-soft: #e0d3c0;
    --terracotta: #a8492a;
    --mono: {MONO};
    --sans: {SANS};
    --book: {BOOK};
"""


def main() -> int:
    data = json.loads(DATA.read_text())
    html = (HERE / "page.html").read_text()
    html = (html
            .replace("__VARS__", VARS)
            .replace("__CSS__", (HERE / "page.css").read_text())
            .replace("__JS__", (HERE / "page.js").read_text())
            .replace("__COUNT__", str(len(data["decisions"])))
            .replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    OUT.write_text(html)
    print(f"wrote {OUT.relative_to(HERE.parent)} ({OUT.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
