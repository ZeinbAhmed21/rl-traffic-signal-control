#!/usr/bin/env python3
"""Compare controllers on the coupled network, and record whether the agents differ.

Same controllers and the same measurements as the symmetric study, so the two studies
compare like for like. One extra measurement: how often the four junctions were serving
different stages at the same decision instant, which is what "the agents behave
differently" means in operational terms.

The same measure is meaningful on the symmetric grid too, which is why --network and
--profile are options: the study in docs/coupled-network.md runs the six coupled
controllers here, and the divergence check for DQN on the loose grid runs the same code
with --network grid2x2 --profile moderate.

    python scripts/evaluate_coupled.py --seeds 1,2,3 --out runs/coupled.json
    python scripts/evaluate_coupled.py --network grid2x2 --profile moderate \
        --controllers fixed,min-cycle,pressure,ppo,dqn --seeds 1,2,3,4,5 \
        --out runs/divergence-symmetric.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rltsc.config import EnvConfig  # noqa: E402
from rltsc.controllers import (  # noqa: E402
    FixedTimeController,
    MinimumCycleController,
    QueuePressureController,
)
from rltsc.env import TrafficSignalEnv  # noqa: E402
from rltsc.metrics import summarise  # noqa: E402
from rltsc.policy import PerJunctionController, PpoController  # noqa: E402

PROFILE = "coupled"
NETWORK = "grid2x2-short"
SPILLBACK = (0.0, 0.5, 1.0, 2.0)
SHARED = ROOT / "checkpoints" / "ppo-coupled.pt"
LOOSE = ROOT / "checkpoints" / "ppo-moderate.pt"
DQN = ROOT / "checkpoints" / "dqn-moderate.pt"
PER_AGENT = {agent: ROOT / "checkpoints" / f"ppo-coupled-{agent}.pt"
             for agent in ("J00", "J01", "J10", "J11")}


def build(name: str):
    if name == "fixed":
        return FixedTimeController()
    if name == "fixed-short":
        return FixedTimeController(green_time=12.0)
    if name == "min-cycle":
        return MinimumCycleController()
    if name == "pressure":
        return QueuePressureController(margin=1.0)
    if name == "ppo-shared":
        return PpoController(SHARED)
    if name == "ppo-per-junction":
        return PerJunctionController(PER_AGENT)
    if name == "ppo":
        return PpoController(LOOSE)
    if name == "dqn":
        from rltsc.dqn import DqnController

        return DqnController(DQN)
    raise ValueError(name)


def run(name: str, controller, seed: int, duration: float, burn_in: float,
        network: str = NETWORK, profile: str = PROFILE) -> dict:
    overrides = dict(
        profile=profile, network=network, duration=duration, burn_in=burn_in,
        decision_interval=5.0,
    )
    if network == NETWORK:
        overrides["spillback"] = SPILLBACK
    config = EnvConfig().with_overrides(**overrides)
    with TrafficSignalEnv(config, workdir=ROOT / "runs") as env:
        observations, info = env.reset(seed=seed, profile=profile)
        info["controller"] = name
        differing, instants = 0, 0
        switches = {agent: 0 for agent in env.agents}
        done = False
        while not done:
            actions = controller.act(observations, env)
            observations, _, done, _ = env.step(actions)
            if env.time >= burn_in:
                instants += 1
                stages = {env.current_stage(agent) for agent in env.agents}
                if len(stages) > 1:
                    differing += 1
                for agent, action in actions.items():
                    switches[agent] += int(action == 1)
        samples = list(env.queue_samples)
    result = summarise(info, samples, info["statistics"]).as_dict()
    result.update({
        "controller": name,
        "differing_share": differing / max(1, instants),
        "switches": switches,
        "instants": instants,
    })
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controllers", default="fixed,fixed-short,min-cycle,pressure,ppo-shared,ppo-per-junction")
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--duration", type=float, default=900.0)
    parser.add_argument("--burn-in", type=float, default=300.0)
    parser.add_argument("--network", default=NETWORK)
    parser.add_argument("--profile", default=PROFILE)
    parser.add_argument("--out", default="runs/coupled.json")
    args = parser.parse_args(argv)

    names = [name.strip() for name in args.controllers.split(",") if name.strip()]
    seeds = [int(value) for value in args.seeds.split(",")]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for name in names:
        controller = build(name)
        for seed in seeds:
            result = run(name, controller, seed, args.duration, args.burn_in,
                         network=args.network, profile=args.profile)
            results.append(result)
            print(f"{name:<18} seed {seed}  wait {result['mean_waiting_time']:6.2f} s/veh  "
                  f"queue {result['mean_queue_length']:5.2f}  "
                  f"differing {result['differing_share'] * 100:5.1f}%  "
                  f"switches {sum(result['switches'].values())}")
    out.write_text(json.dumps(results, indent=1))

    print()
    print(f"{'controller':<18} {'wait s/veh':>12} {'queue':>7} {'differing':>10}")
    for name in names:
        rows = [row for row in results if row["controller"] == name]
        wait = [row["mean_waiting_time"] for row in rows]
        queue = [row["mean_queue_length"] for row in rows]
        share = [row["differing_share"] for row in rows]
        print(f"{name:<18} {statistics.mean(wait):12.2f} {statistics.mean(queue):7.2f} "
              f"{statistics.mean(share) * 100:9.1f}%")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
