"""Run one episode and print its measurements.

    python -m rltsc.run --controller fixed --profile moderate --seed 42
    python -m rltsc.run --controller fixed --profiles low,moderate,heavy,asymmetric --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import PROFILES, EnvConfig, total_rate
from .controllers import make_controller
from .env import TrafficSignalEnv
from .metrics import HEADER, format_row, summarise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run a traffic signal control episode and report metrics.")
    parser.add_argument("--controller", default="fixed", help="fixed (baseline), random, or ppo")
    parser.add_argument("--checkpoint", default=None, help="policy checkpoint for --controller ppo")
    parser.add_argument("--profile", default="moderate", help=f"one of {sorted(PROFILES)}")
    parser.add_argument("--profiles", default=None, help="comma separated list of profiles to run in turn")
    parser.add_argument("--seed", type=int, default=42, help="seed for demand and for SUMO")
    parser.add_argument("--duration", type=float, default=EnvConfig.duration, help="episode length in seconds")
    parser.add_argument("--burn-in", type=float, default=EnvConfig.burn_in, help="seconds ignored before measuring")
    parser.add_argument("--decision-interval", type=float, default=EnvConfig.decision_interval,
                        help="seconds between control decisions")
    parser.add_argument("--min-green", type=float, default=EnvConfig.min_green)
    parser.add_argument("--max-green", type=float, default=EnvConfig.max_green)
    parser.add_argument("--switch-cost", type=float, default=EnvConfig.switch_cost,
                        help="reward cost charged for switching stage")
    parser.add_argument("--workdir", default=None, help="where routes, trip records and configs are written")
    parser.add_argument("--no-neighbours", action="store_true",
                        help="coordination ablation: zero the neighbouring-queue observations")
    parser.add_argument("--skip-stages", action="store_true",
                        help="offer the third action: skip the next green stage")
    parser.add_argument("--turn-features", action="store_true",
                        help="add the four left-turn queues to the observation")
    parser.add_argument("--team-weight", type=float, default=EnvConfig.team_weight,
                        help="share of the network's mean reward in every junction's reward")
    parser.add_argument("--gui", action="store_true", help="open sumo-gui instead of running headless")
    parser.add_argument("--json", action="store_true", help="print the results as JSON")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    profiles = [p.strip() for p in args.profiles.split(",")] if args.profiles else [args.profile]
    for profile in profiles:
        if profile not in PROFILES:
            print(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}", file=sys.stderr)
            return 2

    config = EnvConfig().with_overrides(
        duration=args.duration,
        burn_in=args.burn_in,
        decision_interval=args.decision_interval,
        min_green=args.min_green,
        max_green=args.max_green,
        gui=args.gui,
        neighbour_features=not args.no_neighbours,
        switch_cost=args.switch_cost,
        skip_stages=args.skip_stages,
        turn_features=args.turn_features,
        team_weight=args.team_weight,
    )
    if args.controller == "dqn":
        from .dqn import DqnController

        if not args.checkpoint:
            print("--controller dqn needs --checkpoint", file=sys.stderr)
            return 2
        controller = DqnController(args.checkpoint)
    elif args.controller == "ppo":
        from .policy import PpoController

        if not args.checkpoint:
            print("--controller ppo needs --checkpoint", file=sys.stderr)
            return 2
        controller = PpoController(args.checkpoint)
    else:
        controller = make_controller(args.controller, seed=args.seed)
    workdir = Path(args.workdir) if args.workdir else Path.cwd() / "runs"

    results = []
    with TrafficSignalEnv(config, workdir=workdir) as env:
        print(f"controller: {controller.describe()}   seed: {args.seed}")
        print(f"episode: {config.duration:g} s simulated, measured from {config.burn_in:g} s, "
              f"decision every {config.decision_interval:g} s, min green {config.min_green:g} s")
        for profile in profiles:
            observations, info = env.reset(seed=args.seed, profile=profile)
            print(f"\n{profile}: {total_rate(profile):g} veh/h offered, "
                  f"{info['demand']['vehicles']} vehicles in the route file")
            done = False
            while not done:
                actions = controller.act(observations, env)
                observations, rewards, done, step_info = env.step(actions)
            env.close()  # SUMO writes the trip records when it shuts down
            info["controller"] = controller.name
            result = summarise(info, env.queue_samples)
            results.append(result)
            print(format_row(result))

    if results:
        print()
        print(HEADER)
        for result in results:
            print(format_row(result))
    if args.json:
        print(json.dumps([result.as_dict() for result in results], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
