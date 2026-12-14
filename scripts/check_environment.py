#!/usr/bin/env python3
"""Checks that the environment, the signal programs and the demand generator behave.

    python scripts/check_environment.py

Each check prints one line. The script exits non-zero if any check fails, so it
can be run before a long experiment.
"""

from __future__ import annotations

import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rltsc.config import NETWORK_FILE, PROGRAM_FILE, PROFILES, EnvConfig, total_rate  # noqa: E402
from rltsc.controllers import FixedTimeController, RandomController  # noqa: E402
from rltsc.demand import build_demand  # noqa: E402
from rltsc.env import TrafficSignalEnv  # noqa: E402
from rltsc.metrics import summarise  # noqa: E402
from rltsc.network import Network  # noqa: E402
from rltsc.signals import (  # noqa: E402
    GREEN_PHASE_INDEX,
    KEEP,
    PROGRAM_PHASE_COUNT,
    SKIP,
    STAGE_COUNT,
    SWITCH,
    SafetyLimits,
    next_stage,
    skip_target,
    stage_of_phase,
)

failures = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"{'ok  ' if condition else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not condition:
        failures.append(name)


def check_programs(network: Network) -> None:
    root = ET.parse(PROGRAM_FILE).getroot()
    logics = {logic.get("id"): logic for logic in root.findall("tlLogic")}
    check("one signal program per junction", set(logics) == set(network.signal_ids),
          f"{len(logics)} programs for {len(network.signal_ids)} junctions")
    for junction, logic in logics.items():
        phases = logic.findall("phase")
        check(f"{junction} has {PROGRAM_PHASE_COUNT} phases", len(phases) == PROGRAM_PHASE_COUNT)
        greens = [phases[index].get("state") for index in GREEN_PHASE_INDEX]
        served_once = all(
            sum(1 for state in greens if state[position] == "G") == 1
            for position in range(len(greens[0]))
        )
        check(f"{junction} serves every movement in exactly one green stage", served_once)
        yellows = [phases[index] for index in range(PROGRAM_PHASE_COUNT) if index not in GREEN_PHASE_INDEX]
        check(f"{junction} clears with a fixed 3 s yellow",
              all(phase.get("duration") == "3" and phase.get("maxDur") == "3" for phase in yellows))


def check_demand(network: Network, workdir: Path) -> None:
    first = build_demand(network, "moderate", 7, 300.0, workdir / "a.rou.xml")
    second = build_demand(network, "moderate", 7, 300.0, workdir / "b.rou.xml")
    third = build_demand(network, "moderate", 8, 300.0, workdir / "c.rou.xml")
    check("same profile and seed give the same vehicles",
          (workdir / "a.rou.xml").read_bytes() == (workdir / "b.rou.xml").read_bytes())
    check("a different seed gives different vehicles",
          (workdir / "a.rou.xml").read_bytes() != (workdir / "c.rou.xml").read_bytes())
    check("every profile produces vehicles",
          all(build_demand(network, profile, 1, 300.0, workdir / f"{profile}.rou.xml")["vehicles"] > 0
              for profile in PROFILES),
          ", ".join(f"{profile}: {total_rate(profile):g} veh/h" for profile in PROFILES))
    expected = total_rate("moderate") * 300.0 / 3600.0
    check("vehicle count follows the offered rate",
          abs(first["vehicles"] - expected) <= 3.0 * expected ** 0.5,
          f"{first['vehicles']} vehicles for {total_rate('moderate'):g} veh/h over 300 s, "
          f"{expected:.0f} expected")


def check_limits() -> None:
    limits = SafetyLimits(min_green=10.0, max_green=60.0, yellow_time=3.0)
    check("only keep is legal during the minimum green", limits.legal_actions(5.0) == (KEEP,))
    check("switching becomes legal after the minimum green", limits.legal_actions(12.0) == (KEEP, SWITCH))
    check("a switch request inside the minimum green is clamped",
          limits.apply(SWITCH, 3.0) == KEEP)
    check("a keep request past the maximum green is clamped",
          limits.apply(KEEP, 75.0) == SWITCH)
    check("the four stages cycle", all(next_stage(stage) == (stage + 1) % STAGE_COUNT for stage in range(STAGE_COUNT)))
    check("stage of phase is defined only for green phases",
          [stage_of_phase(index) for index in range(PROGRAM_PHASE_COUNT)] == [0, None, 1, None, 2, None, 3, None])
    check("skipping is not offered unless the environment enables it",
          SKIP not in limits.legal_actions(12.0))
    check("skipping is legal exactly when switching is",
          limits.legal_actions(5.0, skip_available=True) == (KEEP,)
          and limits.legal_actions(12.0, skip_available=True) == (KEEP, SWITCH, SKIP))
    check("a skip request inside the minimum green is clamped",
          limits.apply(SKIP, 3.0, skip_available=True) == KEEP)
    check("a skip request past the maximum green becomes a plain switch",
          limits.apply(SKIP, 75.0, skip_available=True) == SWITCH)
    check("a skip request without skipping enabled becomes a plain switch",
          limits.apply(SKIP, 20.0) == SWITCH)
    check("a skip lands two stages on",
          all(skip_target(stage) == (stage + 2) % STAGE_COUNT for stage in range(STAGE_COUNT)))


def check_episode(workdir: Path) -> None:
    config = EnvConfig().with_overrides(duration=120.0, burn_in=30.0, profile="moderate", seed=3)
    env = TrafficSignalEnv(config, workdir=workdir)
    observations, info = env.reset()
    check("four agents, one per junction", env.agents == ["J00", "J01", "J10", "J11"])
    check("observation length matches the layout",
          all(len(vector) == env.observation_size == len(env.observation_layout()) for vector in observations.values()),
          f"{env.observation_size} values per agent")
    check("action set is keep or switch", env.action_size == 2)

    controller = FixedTimeController(green_time=25.0)
    timeline = {agent: [] for agent in env.agents}
    while env.time < config.duration:
        actions = controller.act(observations, env)
        for agent in env.agents:
            env._apply_action(agent, actions[agent])
        for _ in range(int(config.decision_interval)):
            env._advance(1.0)  # one second at a time so the signal states can be watched
            for agent in env.agents:
                timeline[agent].append(env._phase[agent])
        stats = env._lane_stats()
        observations = env._observations(stats)
        rewards = {agent: env._reward(agent, stats) for agent in env.agents}
        env.queue_samples.append((env.time, sum(stats[lane][0] for lane in env._signal_lanes) / len(env._signal_lanes)))
    env.close()

    check("rewards are finite and never positive", all(-5.0 <= value <= 0.0 for value in rewards.values()),
          f"last rewards {', '.join(f'{agent} {value:.2f}' for agent, value in rewards.items())}")

    for agent, phases in timeline.items():
        runs = []
        for phase in phases:
            if runs and runs[-1][0] == phase:
                runs[-1][1] += 1
            else:
                runs.append([phase, 1])
        runs = runs[:-1]  # the last run is cut short by the end of the episode
        greens = [run for run in runs if stage_of_phase(run[0]) is not None]
        yellows = [run for run in runs if stage_of_phase(run[0]) is None]
        check(f"{agent} only ever shows a legal phase", all(phase in range(PROGRAM_PHASE_COUNT) for phase in phases))
        check(f"{agent} every green lasts at least the minimum green",
              all(length >= config.min_green for _, length in greens),
              f"shortest green {min(length for _, length in greens)} s")
        check(f"{agent} every switch passes through a 3 s yellow",
              all(length == 3 for _, length in yellows),
              f"{len(yellows)} clearances")
        order = [stage_of_phase(phase) for phase, _ in greens]
        check(f"{agent} green stages follow the cycle",
              all(next_stage(order[index]) == order[index + 1] for index in range(len(order) - 1)),
              f"stages visited {order}")


def check_skip_episode(workdir: Path) -> None:
    """The three-action environment: a skipped stage is passed over, never served."""
    config = EnvConfig().with_overrides(duration=120.0, burn_in=0.0, profile="moderate", seed=3,
                                        skip_stages=True, turn_features=True)
    env = TrafficSignalEnv(config, workdir=workdir)
    observations, _ = env.reset()
    check("the skipping environment offers three actions", env.action_size == 3)
    check("the observation carries the left-turn queues",
          len(observations["J00"]) == env.observation_size == len(env.observation_layout())
          and env.observation_layout()[-4:] == [f"left_queue_{direction}" for direction in
                                               ("north", "east", "south", "west")],
          f"{env.observation_size} values per agent")
    check("left-turn queues are finite and non-negative",
          all(0.0 <= value <= 3.0 for agent in env.agents for value in observations[agent][-4:]))

    timeline = {agent: [] for agent in env.agents}
    while env.time < config.duration:
        for agent in env.agents:
            env._apply_action(agent, SKIP)
        for _ in range(int(config.decision_interval)):
            env._advance(1.0)
            for agent in env.agents:
                timeline[agent].append(env._phase[agent])
        observations = env._observations(env._lane_stats())
    env.close()

    for agent, phases in timeline.items():
        runs = []
        for phase in phases:
            if runs and runs[-1][0] == phase:
                runs[-1][1] += 1
            else:
                runs.append([phase, 1])
        runs = runs[:-1]
        greens = [run for run in runs if stage_of_phase(run[0]) is not None]
        yellows = [run for run in runs if stage_of_phase(run[0]) is None]
        served = [stage_of_phase(phase) for phase, _ in greens]
        check(f"{agent} only ever serves the stages a skip lands on", set(served) <= {0, 2},
              f"stages visited {sorted(set(served))}")
        check(f"{agent} still clears through a 3 s yellow between stages",
              all(length == 3 for _, length in yellows), f"{len(yellows)} clearances")
        check(f"{agent} still holds every green for the minimum green",
              all(length >= config.min_green for _, length in greens),
              f"shortest green {min(length for _, length in greens)} s")


def check_team_reward(workdir: Path) -> None:
    """A team weight of one makes every junction's reward the network's own average."""
    config = EnvConfig().with_overrides(duration=60.0, burn_in=0.0, profile="moderate", seed=4,
                                        team_weight=1.0)
    with TrafficSignalEnv(config, workdir=workdir) as env:
        observations, _ = env.reset()
        _, rewards, _, _ = env.step({agent: KEEP for agent in env.agents})
    spread = max(rewards.values()) - min(rewards.values())
    check("a team weight of one gives all four junctions the same reward", spread < 1e-9,
          f"spread {spread:.2e}, reward {next(iter(rewards.values())):.4f}")


def check_metrics(workdir: Path) -> None:
    config = EnvConfig().with_overrides(duration=300.0, burn_in=60.0, profile="low", seed=5)
    with TrafficSignalEnv(config, workdir=workdir) as env:
        observations, info = env.reset()
        controller = RandomController(seed=1)
        done = False
        while not done:
            observations, rewards, done, _ = env.step(controller.act(observations, env))
        env.close()
        info["controller"] = controller.name
        result = summarise(info, env.queue_samples)
    check("a random policy can drive the environment", result.vehicles_arrived > 0,
          f"{result.vehicles_arrived} trips finished")
    check("metrics are finite",
          all(value == value and abs(value) < 1e6 for value in
              (result.mean_waiting_time, result.mean_queue_length, result.throughput, result.mean_travel_time)),
          f"wait {result.mean_waiting_time:.1f} s, queue {result.mean_queue_length:.2f} veh/lane, "
          f"throughput {result.throughput:.0f} veh/h, travel time {result.mean_travel_time:.1f} s")


def main() -> int:
    network = Network(NETWORK_FILE)
    check("network has four signalised junctions", len(network.signal_ids) == 4, ", ".join(network.signal_ids))
    check("every junction has four approaches",
          all(len(junction.incoming) == 4 for junction in network.junctions.values()))
    check("every junction has two neighbours",
          all(len(junction.neighbours) == 2 for junction in network.junctions.values()))
    check("eight entries and eight exits",
          len(network.entry_edges()) == 8 and len(network.exit_edges()) == 8)
    with tempfile.TemporaryDirectory() as temporary:
        workdir = Path(temporary)
        check_programs(network)
        check_demand(network, workdir)
        check_limits()
        check_episode(workdir)
        check_skip_episode(workdir)
        check_team_reward(workdir)
        check_metrics(workdir)
    print()
    if failures:
        print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
