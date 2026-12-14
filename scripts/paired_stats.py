#!/usr/bin/env python3
"""Paired comparison of two controllers over the same seeds.

Every controller in a sweep sees the same traffic for a given seed, so the honest
comparison is the per-seed difference rather than two means. This script reports the
mean and spread of each controller, the mean paired difference with its standard
deviation, and an exact sign-flip permutation test over the seeds.

With n seeds the smallest two-sided p-value an exact sign-flip test can produce is
2 / 2**n, so five seeds cannot reach 0.05 whatever the effect: the test is reported
with that limit rather than a p-value that hides it.

    python scripts/paired_stats.py --data docs/results-data/skip-sweep.json \
        --baseline ppo-skip --compare ppo-skip-team --metric mean_waiting_time
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

METRICS = ("mean_waiting_time", "mean_queue_length", "throughput", "mean_travel_time")
LOWER_IS_BETTER = {"mean_waiting_time": True, "mean_queue_length": True,
                   "throughput": False, "mean_travel_time": True}


def load(path: Path, skip_stages: bool | None = None) -> list[dict]:
    rows = json.loads(path.read_text())
    if skip_stages is None:
        return rows
    kept = []
    for row in rows:
        settings = row.get("settings")
        if settings is None:
            continue
        if bool(settings.get("skip_stages")) == skip_stages:
            kept.append(row)
    return kept


def by_controller(rows: list[dict], profile: str, metric: str) -> dict[str, dict[int, float]]:
    table: dict[str, dict[int, float]] = {}
    for row in rows:
        if row["profile"] != profile:
            continue
        table.setdefault(row["controller"], {})[row["seed"]] = float(row[metric])
    return table


def sign_flip_p(differences: list[float]) -> float:
    """Exact two-sided sign-flip permutation p-value for a paired mean difference."""
    if not differences:
        return float("nan")
    observed = abs(sum(differences) / len(differences))
    total = 0
    at_least = 0
    for signs in itertools.product((1, -1), repeat=len(differences)):
        statistic = abs(sum(sign * value for sign, value in zip(signs, differences)) / len(differences))
        total += 1
        if statistic >= observed - 1e-12:
            at_least += 1
    return at_least / total


def compare(rows: list[dict], baseline: str, compare_with: str, profiles: list[str]) -> dict:
    result = {"baseline": baseline, "compare": compare_with, "profiles": {}}
    for profile in profiles:
        table = by_controller(rows, profile, "mean_waiting_time")
        if baseline not in table or compare_with not in table:
            continue
        seeds = sorted(set(table[baseline]) & set(table[compare_with]))
        entry = {"seeds": seeds, "metrics": {}}
        for metric in METRICS:
            metric_table = by_controller(rows, profile, metric)
            first = [metric_table[baseline][seed] for seed in seeds]
            second = [metric_table[compare_with][seed] for seed in seeds]
            differences = [b - a for a, b in zip(first, second)]
            entry["metrics"][metric] = {
                "baseline_mean": statistics.mean(first),
                "baseline_sd": statistics.stdev(first) if len(first) > 1 else 0.0,
                "compare_mean": statistics.mean(second),
                "compare_sd": statistics.stdev(second) if len(second) > 1 else 0.0,
                "paired_difference": statistics.mean(differences),
                "paired_sd": statistics.stdev(differences) if len(differences) > 1 else 0.0,
                "p_value": sign_flip_p(differences),
                "lower_is_better": LOWER_IS_BETTER[metric],
            }
        result["profiles"][profile] = entry
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="docs/results-data/skip-sweep.json")
    parser.add_argument("--baseline", default="ppo-skip")
    parser.add_argument("--compare", default="ppo-skip-team")
    parser.add_argument("--profiles", default="low,moderate,heavy,asymmetric")
    parser.add_argument("--skip-stages", dest="skip_stages", action="store_true", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    rows = load(Path(args.data), args.skip_stages)
    result = compare(rows, args.baseline, args.compare, args.profiles.split(","))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1) + "\n")

    print(f"{args.baseline} vs {args.compare}, waiting time in s per vehicle, paired by seed")
    print(f"{'profile':<11} {'seeds':>5} {'baseline':>16} {'compare':>16} {'paired diff':>16} {'p':>7}")
    for profile, entry in result["profiles"].items():
        stats = entry["metrics"]["mean_waiting_time"]
        print(f"{profile:<11} {len(entry['seeds']):>5} "
              f"{stats['baseline_mean']:>9.2f} ± {stats['baseline_sd']:<4.2f} "
              f"{stats['compare_mean']:>9.2f} ± {stats['compare_sd']:<4.2f} "
              f"{stats['paired_difference']:>+9.2f} ± {stats['paired_sd']:<4.2f} "
              f"{stats['p_value']:>7.4f}")
    if result["profiles"]:
        seeds = len(next(iter(result["profiles"].values()))["seeds"])
        print(f"smallest two-sided p this test can produce with {seeds} seeds: "
              f"{2 / 2 ** seeds:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
