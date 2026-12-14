#!/usr/bin/env python3
"""Run the project end to end from one command.

    python scripts/reproduce.py --quick --skip-network   # checks, comparison, explanations, ablation, report
    python scripts/reproduce.py                          # the same, plus networks, training, coupled study, trace

Each stage prints what it is doing and stops on the first failure, so a reader can see exactly
which part of the project a problem belongs to. How long a run takes depends on the machine and on
the number of seeds, so the script prints each stage as it starts rather than promising a duration.
Nothing here needs a network connection beyond the initial pip install.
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
    try:
        subprocess.run(command, cwd=ROOT, check=True)
    except subprocess.CalledProcessError as error:
        print(
            f"\nFAILED: {name}.\n"
            f"  command: {' '.join(command)}\n"
            f"  exit status: {error.returncode}\n"
            f"  The stages before this one finished. Fix the failure above and run again; nothing\n"
            f"  later in the chain has run yet, so no results are half-written.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    except FileNotFoundError as error:
        print(f"\nFAILED: {name}.\n  {error}\n  Is the interpreter or a dependency missing?", file=sys.stderr)
        raise SystemExit(1)


def require(paths: list[Path], why: str) -> None:
    """Fail with a readable message when something the chain needs is not there."""
    missing = [path for path in paths if not path.exists()]
    if missing:
        print("\nCANNOT START: missing files this run needs:", file=sys.stderr)
        for path in missing:
            print(f"  {path.relative_to(ROOT)}", file=sys.stderr)
        print(f"  {why}", file=sys.stderr)
        raise SystemExit(1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="use the packaged checkpoints and skip the coupled-network study")
    parser.add_argument("--skip-network", action="store_true",
                        help="do not rebuild the networks (they are committed)")
    parser.add_argument("--seeds", default="1,2,3,4,5",
                        help="seeds for the comparison; fewer seeds is a faster smoke test")
    args = parser.parse_args(argv)

    require([ROOT / "net" / "build_network.py"], "the network builder is part of the repository")
    require([ROOT / "scripts" / "check_environment.py"], "the environment checks are part of the repository")
    if args.quick:
        require([ROOT / "checkpoints" / "ppo-moderate.pt", ROOT / "checkpoints" / "dqn-moderate.pt"],
                "the quick run uses the checkpoints packaged with the project")

    if not args.skip_network:
        stage("build the symmetric network", [PYTHON, "net/build_network.py"])
        stage("build the coupled network", [PYTHON, "net/build_network.py", "--spacing", "150", "--suffix=-short"])

    stage("environment checks", [PYTHON, "scripts/check_environment.py"])

    if not args.quick:
        stage("train PPO", [PYTHON, "-m", "rltsc.train", "--profile", "moderate", "--episodes", "110"])
        stage("train DQN", [PYTHON, "-m", "rltsc.dqn", "--profile", "moderate", "--episodes", "110",
                            "--duration", "500"])

    stage("paired comparison", [PYTHON, "scripts/evaluate_all.py",
                                   "--seeds", args.seeds,
                                   "--profiles", "low,moderate,heavy,asymmetric",
                                   "--controllers", "fixed,min-cycle,ppo,dqn",
                                   "--out", "docs/results-data/multiseed.json", "--fresh"])
    output = "docs/comparison.png" if args.seeds == "1,2,3,4,5" else "runs/comparison.png"
    stage("plot the comparison", [PYTHON, "scripts/plot_comparison.py", "--out", output])
    stage("explain the PPO policy", [PYTHON, "scripts/explain.py"])
    stage("explain the DQN policy", [PYTHON, "scripts/explain_dqn.py"])
    stage("coordination ablation", [PYTHON, "scripts/ablation_check.py"])

    if not args.quick:
        stage("train PPO with stage skipping", [PYTHON, "-m", "rltsc.train", "--profile", "moderate",
                                                "--profiles", "low,moderate,asymmetric,heavy",
                                                "--episodes", "110", "--skip-stages", "--turn-features",
                                                "--checkpoint", "checkpoints/ppo-skip-mixed.pt"])
        stage("train the team-reward variant", [PYTHON, "-m", "rltsc.train", "--profile", "moderate",
                                                "--profiles", "low,moderate,asymmetric,heavy",
                                                "--episodes", "110", "--skip-stages", "--turn-features",
                                                "--team-weight", "0.5",
                                                "--checkpoint", "checkpoints/ppo-skip-mixed-team.pt"])
        stage("train DQN with stage skipping", [PYTHON, "-m", "rltsc.dqn", "--profile", "moderate",
                                                "--episodes", "110", "--skip-stages", "--turn-features",
                                                "--checkpoint", "checkpoints/dqn-skip.pt"])

    stage("skipping study sweep", [PYTHON, "scripts/evaluate_all.py",
                                   "--seeds", args.seeds,
                                   "--profiles", "low,moderate,heavy,asymmetric",
                                   "--controllers", "fixed,min-cycle,skip-empty,ppo-skip,ppo-skip-mixed,ppo-skip-mixed-team,dqn-skip",
                                   "--skip-stages", "--turn-features",
                                   "--out", "docs/results-data/skip-sweep.json", "--fresh"])
    stage("coordination comparison", [PYTHON, "scripts/evaluate_all.py",
                                      "--seeds", "1,2,3,4,5,6,7,8",
                                      "--profiles", "low,moderate,heavy,asymmetric",
                                      "--controllers", "ppo-skip-mixed,ppo-skip-mixed-team",
                                      "--skip-stages", "--turn-features",
                                      "--out", "docs/results-data/coordination-8seed.json", "--fresh"])
    stage("paired statistics", [PYTHON, "scripts/paired_stats.py",
                                "--data", "docs/results-data/coordination-8seed.json",
                                "--baseline", "ppo-skip-mixed", "--compare", "ppo-skip-mixed-team",
                                "--out", "docs/results-data/coordination-stats.json"])
    stage("state dependence of the skipping policy", [PYTHON, "scripts/state_dependence.py",
                                                      "--checkpoint", "checkpoints/ppo-skip-mixed.pt",
                                                      "--profiles", "moderate,heavy,asymmetric",
                                                      "--seeds", "1,2,3",
                                                      "--out", "docs/results-data/state-dependence-skip-mixed.json"])
    stage("state dependence of the first PPO policy", [PYTHON, "scripts/state_dependence.py",
                                                       "--checkpoint", "checkpoints/ppo-moderate.pt",
                                                       "--profiles", "moderate,heavy,asymmetric",
                                                       "--seeds", "1,2,3",
                                                       "--out", "docs/results-data/state-dependence-ppo.json"])
    stage("two agents under the learned policy", [PYTHON, "scripts/demo_two_agents_learned.py",
                                                   "--checkpoint", "checkpoints/ppo-skip-mixed.pt",
                                                   "--out", "docs/demo-two-agents-learned.mp4"])

    if not args.quick:
        stage("coupled network", [PYTHON, "scripts/evaluate_coupled.py", "--seeds", "1,2,3",
                                  "--out", "runs/coupled-reproduce.json"])
        stage("divergence on the loose grid", [PYTHON, "scripts/evaluate_coupled.py",
                                               "--network", "grid2x2", "--profile", "moderate",
                                               "--controllers", "fixed,min-cycle,pressure,ppo,dqn",
                                               "--seeds", args.seeds,
                                               "--out", "docs/results-data/divergence-symmetric.json"])
        stage("per-agent decision trace", [PYTHON, "scripts/decision_trace.py"])

    stage("check the printed three-seed means", [PYTHON, "scripts/check_numbers.py"])
    stage("build the final report", [PYTHON, "scripts/build_report.py"])
    print("\nall stages finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
