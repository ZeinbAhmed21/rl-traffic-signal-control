#!/usr/bin/env python3
"""Chart the coupled-network comparison from the recorded results.

    python scripts/plot_coupled.py
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "runs" / "coupled.json"
FIGURE = ROOT / "docs" / "coupled-comparison.png"

LABELS = {
    "fixed": "fixed-time\n(112 s cycle)",
    "fixed-short": "fixed\n(12 s green)",
    "min-cycle": "minimum\ncycle",
    "pressure": "queue\npressure",
    "ppo-shared": "PPO\n(shared)",
    "ppo-per-junction": "PPO\n(per junction)",
}
ORDER = list(LABELS)


def main() -> int:
    rows = json.loads(RESULTS.read_text())
    by = {}
    for row in rows:
        by.setdefault(row["controller"], []).append(row)

    names = [name for name in ORDER if name in by]
    waits = [[row["mean_waiting_time"] for row in by[name]] for name in names]
    means = [statistics.mean(values) for values in waits]
    spreads = [(max(values) - min(values)) / 2 for values in waits]
    shares = [statistics.mean(row["differing_share"] for row in by[name]) for name in names]

    figure, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150,
                                         gridspec_kw={"width_ratios": [1.55, 1.0]})
    colours = ["#9aa3b2", "#7fb08a", "#4f9fe0", "#c0504d", "#e0a94f", "#b07fd0"]
    bars = left.bar(range(len(names)), means, yerr=spreads, capsize=5,
                    color=colours[:len(names)], edgecolor="#333333", linewidth=0.6)
    for bar, mean, spread in zip(bars, means, spreads):
        left.text(bar.get_x() + bar.get_width() / 2, mean + spread + 3.0, f"{mean:.1f}",
                  ha="center", fontsize=9, color="#222222")
    left.set_xticks(range(len(names)))
    left.set_xticklabels([LABELS[name] for name in names], fontsize=8.5)
    left.set_ylabel("mean waiting time per vehicle (s)")
    left.set_title("Coupled network, three seeds, 900 s episodes\nbars are the mean, whiskers the half-spread",
                   fontsize=10, loc="left")
    left.grid(axis="y", alpha=0.2, linewidth=0.5)
    left.spines[["top", "right"]].set_visible(False)

    right.barh(range(len(names)), [share * 100 for share in shares], color=colours[:len(names)],
               edgecolor="#333333", linewidth=0.6)
    for index, share in enumerate(shares):
        right.text(share * 100 + 1.5, index, f"{share * 100:.0f}%", va="center", fontsize=9)
    right.set_yticks(range(len(names)))
    right.set_yticklabels([LABELS[name].replace("\n", " ") for name in names], fontsize=8.5)
    right.invert_yaxis()
    right.set_xlim(0, 100)
    right.set_xlabel("decision instants where the four junctions\nserved different stages (%)")
    right.set_title("Did the four agents differ?", fontsize=10, loc="left")
    right.grid(axis="x", alpha=0.2, linewidth=0.5)
    right.spines[["top", "right"]].set_visible(False)

    figure.tight_layout()
    figure.savefig(FIGURE)
    plt.close(figure)
    print(f"wrote {FIGURE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
