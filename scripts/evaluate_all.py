#!/usr/bin/env python3
"""Run every controller on every demand profile for a list of seeds.

Results are appended to the output file after each episode, so a long sweep can be
stopped and resumed without losing what already finished.

    python scripts/evaluate_all.py --seeds 1,2,3,4,5 --out runs/multiseed.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rltsc.config import EnvConfig  # noqa: E402
from rltsc.controllers import FixedTimeController  # noqa: E402
from rltsc.env import TrafficSignalEnv  # noqa: E402
from rltsc.metrics import summarise  # noqa: E402

CHECKPOINTS = {
    "ppo": ROOT / "checkpoints" / "ppo-moderate.pt",
    "dqn": ROOT / "checkpoints" / "dqn-moderate.pt",
    "ppo-ablation": ROOT / "checkpoints" / "ppo-no-neighbours.pt",
    "ppo-varying": ROOT / "checkpoints" / "ppo-varying.pt",
}
# the ablation policy was trained with the neighbouring-queue entries zeroed, so it
# has to be evaluated the same way
NEIGHBOURS = {"ppo-ablation": False}
PRESSURE_MARGIN = 1.0


def build(controller: str):
    if controller == "fixed":
        return FixedTimeController()
    if controller == "min-cycle":
        from rltsc.controllers import MinimumCycleController

        return MinimumCycleController()
    if controller == "pressure":
        from rltsc.controllers import QueuePressureController

        return QueuePressureController(margin=PRESSURE_MARGIN)
    if controller in ("ppo", "ppo-ablation", "ppo-varying"):
        from rltsc.policy import PpoController

        return PpoController(CHECKPOINTS[controller])
    if controller == "dqn":
        from rltsc.dqn import DqnController

        return DqnController(CHECKPOINTS["dqn"])
    raise ValueError(controller)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the controllers over seeds and profiles.")
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--profiles", default="low,moderate,heavy,asymmetric")
    parser.add_argument("--controllers", default="fixed,ppo,dqn")
    parser.add_argument("--out", default="runs/multiseed.json")
    parser.add_argument("--fresh", action="store_true", help="replace previous results instead of resuming")
    parser.add_argument("--min-green", type=float, default=EnvConfig.min_green)
    parser.add_argument("--switch-cost", type=float, default=EnvConfig.switch_cost)
    parser.add_argument("--pressure-margin", type=float, default=1.0,
                        help="queue margin for the pressure controller")
    return_code = 0
    global PRESSURE_MARGIN
    args = parser.parse_args(argv)
    PRESSURE_MARGIN = args.pressure_margin

    seeds = [int(value) for value in args.seeds.split(",")]
    profiles = args.profiles.split(",")
    controllers = args.controllers.split(",")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out.read_text()) if out.exists() and not args.fresh else []
    controller_labels = {"fixed": FixedTimeController.name}

    base_config = EnvConfig().with_overrides(min_green=args.min_green, switch_cost=args.switch_cost)
    with TrafficSignalEnv(base_config, workdir=Path("runs")) as env:
        for seed in seeds:
            for profile in profiles:
                for name in controllers:
                    label = controller_labels.get(name, name)
                    if any(r["seed"] == seed and r["profile"] == profile and r["controller"] == label
                           for r in results):
                        continue
                    controller = build(name)
                    env.config = base_config.with_overrides(neighbour_features=NEIGHBOURS.get(name, True))
                    observations, info = env.reset(seed=seed, profile=profile)
                    done = False
                    while not done:
                        observations, _, done, _ = env.step(controller.act(observations, env))
                    env.close()
                    info["controller"] = label
                    result = summarise(info, env.queue_samples).as_dict()
                    results.append(result)
                    out.write_text(json.dumps(results, indent=1))
                    print(f"seed {seed:2d}  {profile:<11} {controller.name:<11} "
                          f"wait {result['mean_waiting_time']:6.2f}  queue {result['mean_queue_length']:5.2f}  "
                          f"throughput {result['throughput']:7.1f}  travel {result['mean_travel_time']:6.1f}", flush=True)
    print(f"{len(results)} episodes recorded in {out}")
    return return_code


if __name__ == "__main__":
    sys.exit(main())
