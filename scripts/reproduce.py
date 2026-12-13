#!/usr/bin/env python3
"""Run the project end to end from one command.

    python scripts/reproduce.py --quick      # checks, one comparison, the explanations: a few minutes
    python scripts/reproduce.py              # everything, including training: about half an hour

Each stage prints what it is doing and stops on the first failure, so a reader can see exactly
which part of the project a problem belongs to. Nothing here needs a network connection beyond the
initial pip install.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def stage(name: str, command: list[str]) -> None:
    print(f"\n=== {name}\n    {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="skip training and the full sweep; use the committed checkpoints")
    parser.add_argument("--skip-network", action="store_true",
                        help="do not rebuild the networks (they are committed)")
    parser.add_argument("--seeds", default="1,2,3,4,5",
                        help="seeds for the comparison; fewer seeds is a faster smoke test")
    args = parser.parse_args(argv)

    if not args.skip_network:
        stage("build the symmetric network", [PYTHON, "net/build_network.py"])
        stage("build the coupled network", [PYTHON, "net/build_network.py", "--spacing", "150", "--suffix=-short"])

    stage("environment checks", [PYTHON, "scripts/check_environment.py"])

    if not args.quick:
        stage("train PPO", [PYTHON, "-m", "rltsc.train", "--profile", "moderate", "--episodes", "110"])
        stage("train DQN", [PYTHON, "-m", "rltsc.dqn", "--profile", "moderate", "--episodes", "110",
                            "--duration", "500"])

    stage("five-seed comparison", [PYTHON, "scripts/evaluate_all.py",
                                   "--seeds", args.seeds,
                                   "--profiles", "low,moderate,heavy,asymmetric",
                                   "--controllers", "fixed,ppo,dqn",
                                   "--out", "runs/multiseed-reproduce.json"])
    stage("plot the comparison", [PYTHON, "scripts/plot_comparison.py"])
    stage("explain the PPO policy", [PYTHON, "scripts/explain.py"])
    stage("coordination ablation", [PYTHON, "scripts/ablation_check.py"])

    if not args.quick:
        stage("coupled network", [PYTHON, "scripts/evaluate_coupled.py", "--seeds", "1,2,3",
                                  "--out", "runs/coupled-reproduce.json"])
        stage("per-agent decision trace", [PYTHON, "scripts/decision_trace.py"])

    stage("build the final report", [PYTHON, "scripts/build_report.py"])
    print("\nall stages finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
