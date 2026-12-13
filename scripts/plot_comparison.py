#!/usr/bin/env python3
"""Chart the five-seed comparison from the recorded results.

    python scripts/plot_comparison.py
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
BASE = ROOT / "runs" / "multiseed.json"          # fixed-time and PPO, five seeds
DQN = ROOT / "runs" / "dqn-matched-all.json"     # DQN at the matched 110-episode budget
FIGURE = ROOT / "docs" / "comparison.png"
PROFILES = ("low", "moderate", "heavy", "asymmetric")


def series(rows, controller, profile):
    values = [row["mean_waiting_time"] for row in rows
              if row["controller"] == controller and row["profile"] == profile]
    return statistics.mean(values), statistics.stdev(values)


def main() -> int:
    base = json.loads(BASE.read_text())
    dqn = json.loads(DQN.read_text())
    data = {
        "fixed-time plan": [series(base, "fixed-time", profile) for profile in PROFILES],
        "PPO": [series(base, "ppo", profile) for profile in PROFILES],
        "DQN (110 episodes)": [series(dqn, "dqn", profile) for profile in PROFILES],
    }

    figure, axes = plt.subplots(figsize=(9.2, 4.6), dpi=150)
    width = 0.26
    colours = ("#9aa3b2", "#4f9fe0", "#e0a94f")
    for index, (label, values) in enumerate(data.items()):
        positions = [position + (index - 1) * width for position in range(len(PROFILES))]
        axes.bar(positions, [value[0] for value in values], width,
                 yerr=[value[1] for value in values], capsize=4, label=label,
                 color=colours[index], edgecolor="#333333", linewidth=0.5)
        for position, value in zip(positions, values):
            axes.text(position, value[0] + value[1] + 1.5, f"{value[0]:.0f}",
                      ha="center", fontsize=8, color="#222222")
    axes.set_xticks(range(len(PROFILES)))
    axes.set_xticklabels(PROFILES)
    axes.set_ylabel("mean waiting time per vehicle (s)")
    axes.set_title("Five seeds per profile, paired by seed\nbars are the mean, whiskers one standard deviation",
                   fontsize=10, loc="left")
    axes.legend(frameon=False, fontsize=9)
    axes.grid(axis="y", alpha=0.2, linewidth=0.5)
    axes.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(FIGURE)
    plt.close(figure)
    print(f"wrote {FIGURE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
