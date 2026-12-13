#!/usr/bin/env python3
"""Check what the coordination ablation actually removed.

The ablation retrains the policy with the four neighbouring-queue entries of the
observation zeroed. If its evaluation reproduces the full policy exactly, there are two
possible reasons, and this script tells them apart:

    A  the environment switch does not work, so the "ablated" run still saw real
       neighbour values (a wiring fault), or
    B  the trained policy assigns no weight to those entries, so removing them cannot
       change a decision (a real result).

    python scripts/ablation_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rltsc.config import EnvConfig  # noqa: E402
from rltsc.env import TrafficSignalEnv  # noqa: E402
from rltsc.policy import PpoController, SharedPolicy  # noqa: E402

POLICIES = {"full": ROOT / "checkpoints" / "ppo-moderate.pt",
            "ablation": ROOT / "checkpoints" / "ppo-no-neighbours.pt"}


def collect_states(neighbours: bool, limit: int = 60):
    """Observations from one moderate episode, taken after the network has filled up."""
    env = TrafficSignalEnv(EnvConfig().with_overrides(duration=600, burn_in=0, profile="moderate",
                                                      neighbour_features=neighbours),
                           workdir=ROOT / "runs")
    observations, _ = env.reset(seed=1)
    controller = PpoController(POLICIES["full"])
    collected = []
    done = False
    while not done:
        if env.time >= 300 and len(collected) < limit:
            collected.append({agent: list(observations[agent]) for agent in env.agents})
        observations, _, done, _ = env.step(controller.act(observations, env))
    env.close()
    return collected


def switch_probabilities(policy, states):
    """P(switch) for every junction in every state."""
    out = []
    with torch.no_grad():
        for state in states:
            rows = [state[agent] for agent in sorted(state)]
            real = torch.tensor(rows, dtype=torch.float32)
            zeroed = real.clone()
            zeroed[:, -4:] = 0.0
            out.append((torch.softmax(policy(real)[0], dim=1)[:, 1],
                        torch.softmax(policy(zeroed)[0], dim=1)[:, 1]))
    return out


def load(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    policy = SharedPolicy(state["observation_size"], state["action_size"])
    policy.load_state_dict(state["model"])
    policy.eval()
    return policy


def main() -> int:
    # A: does the switch in the environment work?
    for neighbours in (True, False):
        env = TrafficSignalEnv(EnvConfig().with_overrides(duration=600, burn_in=0, profile="moderate",
                                                          neighbour_features=neighbours),
                               workdir=ROOT / "runs")
        observations, _ = env.reset(seed=1)
        controller = PpoController(POLICIES["full"])
        done, steps, non_zero = False, 0, 0
        while not done:
            observations, _, done, _ = env.step(controller.act(observations, env))
            if env.time >= 200:
                steps += 1
                if any(abs(value) > 1e-9 for value in observations["J00"][-4:]):
                    non_zero += 1
        env.close()
        print(f"A  neighbour inputs enabled={neighbours}: non-zero in {non_zero} of {steps} sampled states")

    states = collect_states(True)
    print(f"   collected {len(states)} states with real neighbour values")

    # B: how much do the neighbour entries move each policy's decision?
    policies = {name: load(path) for name, path in POLICIES.items()}
    for name, policy in policies.items():
        pairs = switch_probabilities(policy, states)
        deltas = [abs(float(real - zeroed)) for real, zeroed in
                  ((r[i], z[i]) for r, z in pairs for i in range(len(r)))]
        affected = sum(1 for delta in deltas if delta > 0.01)
        print(f"B  {name:<9} mean |P(switch) with - without neighbour inputs| = {sum(deltas)/len(deltas):.4f}, "
              f"max {max(deltas):.4f}, decisions moved by more than 0.01: {affected} of {len(deltas)}")

    # do the two policies take the same action on these states?
    with torch.no_grad():
        disagreements = 0
        total = 0
        for state in states:
            rows = torch.tensor([state[agent] for agent in sorted(state)], dtype=torch.float32)
            first = policies["full"](rows)[0].argmax(dim=1)
            second = policies["ablation"](rows)[0].argmax(dim=1)
            disagreements += int((first != second).sum())
            total += len(first)
    print(f"C  full and ablation policies disagree on {disagreements} of {total} decisions "
          f"({disagreements / total * 100:.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
