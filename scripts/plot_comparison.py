#!/usr/bin/env python3
"""Chart the five-seed comparison from the recorded results.

    python scripts/plot_comparison.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "runs" / "multiseed.json"
FIGURE = ROOT / "docs" / "comparison.png"
PROFILES = ("low", "moderate", "heavy", "asymmetric")


def series(rows, controller, profile):
    values = [row["mean_waiting_time"] for row in rows
              if row["controller"] == controller and row["profile"] == profile]
    if not values:
        raise SystemExit(f"no recorded result for {controller} on {profile}")
    # one seed is a legitimate smoke run, so the spread is zero rather than an error
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.mean(values), spread


def load():
    if not RESULTS.exists():
        raise SystemExit("no recorded results in runs/; run scripts/evaluate_all.py first")
    rows = json.loads(RESULTS.read_text())
    unique = {(row["controller"], row["profile"], row["seed"]): row for row in rows}
    return list(unique.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FIGURE)
    args = parser.parse_args()
    rows = load()
    labels = {"fixed-time": "fixed-time plan", "ppo": "PPO", "dqn": "DQN (110 episodes)"}
    data = {}
    for controller, label in labels.items():
        if any(row["controller"] == controller for row in rows):
            data[label] = [series(rows, controller, profile) for profile in PROFILES]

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
    axes.set_title("Paired comparison by seed\nbars are the mean, whiskers one standard deviation",
                   fontsize=10, loc="left")
    axes.legend(frameon=False, fontsize=9)
    axes.grid(axis="y", alpha=0.2, linewidth=0.5)
    axes.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out)
    plt.close(figure)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
