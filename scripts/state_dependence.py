#!/usr/bin/env python3
"""Measure whether a policy's decisions depend on the traffic it can see.

Two questions, both answered by counting decisions rather than by argument:

1. What does the policy actually do? The share of keep, switch and skip choices over a
   set of episodes, and how the skip choices line up with the demand on the movement
   they leave unserved.
2. Would a different state have produced a different action? For every decision, the
   observation entries that describe the movement the next stage would serve are
   replaced with a counterfactual value and the policy is asked again. If the action
   never changes, the policy is not reading those entries, whatever the shares say.

The counterfactual is the same probe used for the integrated-gradients explanations,
applied to the decision itself rather than to a score.

    python scripts/state_dependence.py --checkpoint checkpoints/ppo-skip.pt \
        --out docs/results-data/state-dependence.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rltsc.config import EnvConfig  # noqa: E402
from rltsc.env import TrafficSignalEnv  # noqa: E402
from rltsc.policy import SharedPolicy, legal_mask  # noqa: E402
from rltsc.signals import ACTION_NAMES, SKIP, STAGE_COUNT  # noqa: E402

APPROACHES = ("north", "east", "south", "west")
# which approaches each stage serves, in the order the observation lists them
STAGE_APPROACHES = {0: (0, 2), 1: (0, 2), 2: (1, 3), 3: (1, 3)}


def settings_from_checkpoint(state: dict) -> EnvConfig:
    """The environment the policy was trained in, read from the checkpoint.

    Older checkpoints record only the input and output widths, so the two settings that
    change them are inferred from those widths when the flags are absent: three actions
    means the policy was trained with skipping, and more than the 17 base inputs means
    it was trained with the left-turn queues.
    """
    observation_size = int(state.get("observation_size", 17))
    action_size = int(state.get("action_size", 2))
    return EnvConfig().with_overrides(
        skip_stages=bool(state.get("skip_stages", action_size >= 3)),
        turn_features=bool(state.get("turn_features", observation_size > 17)),
        neighbour_features=bool(state.get("neighbour_features", True)),
        team_weight=float(state.get("team_weight", 0.0)),
        min_green=float(state.get("min_green", EnvConfig.min_green)),
        switch_cost=float(state.get("switch_cost", EnvConfig.switch_cost)),
    )


def probe_indices(observation_size: int, stage: int, turn_features: bool) -> list[int]:
    """Observation entries that say whether the stage would have anyone to serve."""
    approaches = STAGE_APPROACHES.get(stage, (0, 2))
    if turn_features:
        return [observation_size - 4 + index for index in approaches]
    return list(approaches)


@torch.no_grad()
def choose(policy, vector, mask) -> int:
    logits, _ = policy(torch.tensor([vector], dtype=torch.float32))
    logits = SharedPolicy.masked_logits(logits, torch.tensor([mask], dtype=torch.float32))
    return int(logits.argmax(dim=1).item())


def load_policy(checkpoint: Path):
    """The policy in a checkpoint, whether it is an actor-critic or a Q-network."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "policy_head.weight" in state["model"]:
        policy = SharedPolicy(state["observation_size"], state["action_size"])
        policy.load_state_dict(state["model"])
        policy.eval()
        return policy, state, lambda vector, mask: choose(policy, vector, mask)

    from rltsc.dqn import QNetwork
    from rltsc.policy import NEGATIVE_INFINITY

    network = QNetwork(state["observation_size"], state["action_size"])
    network.load_state_dict(state["model"])
    network.eval()

    @torch.no_grad()
    def q_choice(vector, mask):
        values = network(torch.tensor([vector], dtype=torch.float32))
        values = values.masked_fill(torch.tensor([mask], dtype=torch.float32) <= 0, NEGATIVE_INFINITY)
        return int(values.argmax(dim=1).item())

    return network, state, q_choice


def recorded_path(path: Path) -> str:
    """The checkpoint as the repository names it: relative to the root when it is inside it."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def measure(checkpoint: Path, profiles: list[str], seeds: list[int], start: float = 200.0) -> dict:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    policy, state, pick = load_policy(checkpoint)
    settings = settings_from_checkpoint(state)
    turn_features = settings.turn_features

    actions = Counter()
    decisions = 0
    skip_by_demand = {0: 0, 1: 0}
    skip_demand_values: list[float] = []
    probe_changed = 0
    probe_changed_zero = 0
    probe_changed_high = 0
    per_profile: dict[str, dict] = {}

    for profile in profiles:
        counts = Counter()
        total = 0
        with TrafficSignalEnv(settings.with_overrides(profile=profile), workdir=ROOT / "runs") as env:
            observations, _ = env.reset(seed=seeds[0], profile=profile)
            for seed in seeds:
                observations, _ = env.reset(seed=seed, profile=profile)
                done = False
                while not done:
                    actions_now = {}
                    for agent in env.agents:
                        vector = observations[agent]
                        mask = [0.0] * env.action_size
                        for legal in env.legal_actions(agent):
                            mask[legal] = 1.0
                        chosen = pick(vector, mask)
                        actions_now[agent] = chosen
                        counts[chosen] += 1
                        total += 1
                        actions[chosen] += 1
                        decisions += 1
                        if env.time < start:
                            continue
                        stage = env.current_stage(agent)
                        if stage is None:
                            continue
                        target = (stage + 1) % STAGE_COUNT
                        if SKIP in env.legal_actions(agent):
                            demand = max(vector[index] for index in
                                         probe_indices(len(vector), target, turn_features))
                            skip_demand_values.append(demand)
                            bucket = 0 if demand <= 0.0 else 1
                            if chosen == SKIP:
                                skip_by_demand[bucket] += 1
                        indices = probe_indices(len(vector), target, turn_features)
                        for value, counter in ((0.0, "zero"), (2.0, "high")):
                            probe = list(vector)
                            for index in indices:
                                probe[index] = value
                            if pick(probe, mask) != chosen:
                                probe_changed += 1
                                if counter == "zero":
                                    probe_changed_zero += 1
                                else:
                                    probe_changed_high += 1
                    observations, _, done, _ = env.step(actions_now)
            env.close()
        per_profile[profile] = {"decisions": total, "actions": dict(counts)}

    measured = max(1, len(skip_demand_values))
    return {
        "checkpoint": recorded_path(checkpoint),
        "settings": {
            "skip_stages": settings.skip_stages,
            "turn_features": settings.turn_features,
            "team_weight": settings.team_weight,
            "observation_size": state["observation_size"],
            "action_size": state["action_size"],
        },
        "profiles": profiles,
        "seeds": seeds,
        "decisions": decisions,
        "action_counts": {ACTION_NAMES[index]: actions.get(index, 0)
                          for index in range(state["action_size"])},
        "action_share": {ACTION_NAMES[index]: actions.get(index, 0) / max(1, decisions)
                         for index in range(state["action_size"])},
        "skip_decisions_by_demand": {
            "no_left_turn_waiting": skip_by_demand[0],
            "left_turn_waiting": skip_by_demand[1],
        },
        "decisions_with_a_skippable_stage": measured,
        "counterfactual": {
            "changed_any": probe_changed / max(1, decisions),
            "changed_to_zero": probe_changed_zero / max(1, decisions),
            "changed_to_high": probe_changed_high / max(1, decisions),
        },
        "per_profile": per_profile,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/ppo-skip.pt")
    parser.add_argument("--profiles", default="moderate,heavy,asymmetric")
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    result = measure(ROOT / args.checkpoint, args.profiles.split(","),
                     [int(value) for value in args.seeds.split(",")])
    text = json.dumps(result, indent=1)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    print(f"{result['checkpoint']}: {result['decisions']} decisions on "
          f"{', '.join(result['profiles'])}")
    for name, count in result["action_counts"].items():
        print(f"  {name:<32} {count:5d}  ({100 * result['action_share'][name]:5.1f}%)")
    if result["settings"]["skip_stages"]:
        print(f"  skips with no left-turn vehicle waiting: {result['skip_decisions_by_demand']['no_left_turn_waiting']}")
        print(f"  skips with a left-turn vehicle waiting:  {result['skip_decisions_by_demand']['left_turn_waiting']}")
    print(f"  counterfactual on the next stage's demand changes the action in "
          f"{100 * result['counterfactual']['changed_any']:.1f}% of decisions "
          f"(to zero {100 * result['counterfactual']['changed_to_zero']:.1f}%, "
          f"to high {100 * result['counterfactual']['changed_to_high']:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
