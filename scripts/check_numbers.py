#!/usr/bin/env python3
"""Check the printed three-seed means against the rows they come from.

The means table in README.md and in docs/results-dqn.md is the average of the seed 42, 43 and
44 runs in docs/results-data/seed42-44.json. Averaging the rounded per-seed cells instead of the
runs put five of the twelve printed means a tenth of a second out, so this check recomputes every
mean from the rows and fails when a printed table disagrees.

    python scripts/check_numbers.py
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "results-data" / "seed42-44.json"

PROFILES = ["low", "moderate", "heavy", "asymmetric"]
CONTROLLERS = ["fixed-time", "ppo", "dqn"]

# Each page is checked from the table that follows its marker line, so a table with the same
# shape elsewhere on the page cannot satisfy the check.
PAGES = [
    (ROOT / "README.md", "| Profile | Fixed-time | PPO | DQN |"),
    (ROOT / "docs" / "results-dqn.md", "Averaged over the three seeds:"),
]


def three_seed_means() -> dict[tuple[str, str], float]:
    """The mean waiting time per profile and controller over the committed seeds."""
    rows = json.loads(DATA.read_text(encoding="utf-8"))
    by: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        by.setdefault((row["profile"], row["controller"]), []).append(row["mean_waiting_time"])
    return {key: statistics.fmean(values) for key, values in by.items()}


def printed_rows(page: Path, marker: str) -> dict[str, list[float]]:
    """The numbers printed for each profile in the means table that follows the marker."""
    text = page.read_text(encoding="utf-8")
    start = text.find(marker)
    if start < 0:
        raise SystemExit(f"{page.relative_to(ROOT)}: no line {marker!r} to anchor the means table")
    table = text[start:]
    rows = {}
    for profile in PROFILES:
        match = re.search(rf"^\| {profile} \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$", table, re.MULTILINE)
        if match is None:
            raise SystemExit(f"{page.relative_to(ROOT)}: no means row for {profile}")
        rows[profile] = [float(value) for value in match.groups()]
    return rows


def main() -> int:
    means = three_seed_means()
    problems = []
    for page, marker in PAGES:
        for profile, values in printed_rows(page, marker).items():
            for controller, printed in zip(CONTROLLERS, values):
                expected = means.get((profile, controller))
                if expected is None:
                    problems.append(f"{page.relative_to(ROOT)}: no rows for {profile} {controller}")
                    continue
                if abs(printed - round(expected, 1)) > 1e-9:
                    problems.append(
                        f"{page.relative_to(ROOT)}: {profile} {controller} prints {printed:.1f}, "
                        f"the rows give {expected:.4f} ({round(expected, 1):.1f})"
                    )
    if problems:
        print("\n".join(problems))
        print(f"{len(problems)} printed mean(s) disagree with {DATA.relative_to(ROOT)}")
        return 1
    print(f"all {len(PROFILES) * len(CONTROLLERS)} printed means match {DATA.relative_to(ROOT)} on both pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
