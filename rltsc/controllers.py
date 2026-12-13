"""Policies that can drive the environment.

Both implement the same one method interface as a learned policy will:

    act(observations, env) -> {junction_id: action}

The fixed-time plan is the baseline every learned controller is measured against.
"""

from __future__ import annotations

import random

from .signals import KEEP, SWITCH


class FixedTimeController:
    """A repeating plan: the same green time for every stage, then a clearance.

    With the default 25 s green and 3 s yellow the cycle is 112 s, which is a
    typical four-stage plan for a junction of this size.
    """

    name = "fixed-time"

    def __init__(self, green_time: float = 25.0):
        self.green_time = green_time

    def act(self, observations, env) -> dict[str, int]:
        actions = {}
        for agent in env.agents:
            elapsed = env.green_elapsed(agent)
            actions[agent] = SWITCH if elapsed >= self.green_time else KEEP
        return actions

    def describe(self) -> str:
        return f"fixed-time plan, {self.green_time:g} s green per stage"


class MinimumCycleController:
    """Switch at the earliest legal moment, every time.

    This is the shortest cycle the safety rules allow: the minimum green, then the
    clearance, then the next stage. It exists as a reference, because a policy that
    always asks to switch behaves exactly like this, and the comparison has to be able
    to say so.
    """

    name = "min-cycle"

    def act(self, observations, env) -> dict[str, int]:
        return {agent: SWITCH for agent in env.agents}

    def describe(self) -> str:
        return "shortest legal cycle: switch as soon as the minimum green allows"


class RandomController:
    """Uniform random switching inside the legal action set.

    It exists to prove the environment can be driven by something that looks at
    no observation at all, and to give the baseline a second reference point.
    """

    name = "random"

    def __init__(self, seed: int = 0, switch_probability: float = 0.2):
        self.rng = random.Random(seed)
        self.switch_probability = switch_probability

    def act(self, observations, env) -> dict[str, int]:
        actions = {}
        for agent in env.agents:
            legal = env.legal_actions(agent)
            if SWITCH in legal and self.rng.random() < self.switch_probability:
                actions[agent] = SWITCH
            else:
                actions[agent] = KEEP
        return actions

    def describe(self) -> str:
        return f"random switching with probability {self.switch_probability:g}"


def make_controller(name: str, seed: int = 0):
    if name in ("fixed", "fixed-time", "baseline"):
        return FixedTimeController()
    if name in ("min-cycle", "mincycle"):
        return MinimumCycleController()
    if name == "random":
        return RandomController(seed=seed)
    raise ValueError(f"unknown controller {name!r}, choose from fixed or random")
