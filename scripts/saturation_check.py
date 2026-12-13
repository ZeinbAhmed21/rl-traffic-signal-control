#!/usr/bin/env python3
"""Measure whether a policy's decisions depend on the traffic at all.

A policy whose probability of switching is near 1 in every state is not making a
judgement: it is asking to switch at the earliest legal moment, which is the shortest
cycle the safety rules allow. This script reports that distribution for one checkpoint.

    python scripts/saturation_check.py --checkpoint checkpoints/ppo-v2.pt --min-green 18
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rltsc.config import EnvConfig  # noqa: E402
from rltsc.env import TrafficSignalEnv  # noqa: E402
from rltsc.policy import PpoController, SharedPolicy  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/ppo-v2.pt")
    parser.add_argument("--min-green", type=float, default=18.0)
    parser.add_argument("--profiles", default="moderate,heavy")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    state = torch.load(ROOT / args.checkpoint, map_location="cpu", weights_only=False)
    policy = SharedPolicy(state["observation_size"], state["action_size"])
    policy.load_state_dict(state["model"])
    policy.eval()

    probabilities, actions = [], []
    for profile in args.profiles.split(","):
        env = TrafficSignalEnv(EnvConfig().with_overrides(duration=600, burn_in=0, profile=profile,
                                                          min_green=args.min_green),
                               workdir=ROOT / "runs")
        observations, _ = env.reset(seed=args.seed, profile=profile)
        controller = PpoController(ROOT / args.checkpoint)
        done = False
        while not done:
            if env.time >= 200:
                with torch.no_grad():
                    rows = torch.tensor([observations[a] for a in env.agents], dtype=torch.float32)
                    probabilities.extend(torch.softmax(policy(rows)[0], dim=1)[:, 1].tolist())
            chosen = controller.act(observations, env)
            actions.extend(chosen.values())
            observations, _, done, _ = env.step(chosen)
        env.close()

    share = sum(1 for p in probabilities if p > 0.5) / len(probabilities)
    print(f"{args.checkpoint}: {len(probabilities)} decisions, "
          f"P(switch) min {min(probabilities):.3f} median {sorted(probabilities)[len(probabilities)//2]:.3f} "
          f"max {max(probabilities):.3f}")
    print(f"switch preferred in {share * 100:.1f}% of decisions; "
          f"keep chosen in {actions.count(0)} of {len(actions)} executed decisions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
