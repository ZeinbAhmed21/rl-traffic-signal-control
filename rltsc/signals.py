"""Green stages and the safety rules that bound them.

Every junction in the network runs the same eight-state program, written by
net/build_network.py:

    phase 0  stage 0 green   north-south through and right
    phase 1  stage 0 yellow
    phase 2  stage 1 green   north-south left
    phase 3  stage 1 yellow
    phase 4  stage 2 green   east-west through and right
    phase 5  stage 2 yellow
    phase 6  stage 3 green   east-west left
    phase 7  stage 3 yellow

The learned or fixed-time controller only ever chooses between the four green
stages. The yellow stages belong to the program, so a switch can never skip
clearance, and the rules below bound how early and how late a switch may happen.
"""

from __future__ import annotations

from dataclasses import dataclass

STAGE_COUNT = 4
STAGE_NAMES = (
    "north-south through and right",
    "north-south left",
    "east-west through and right",
    "east-west left",
)
# position of each green stage inside the eight-state program
GREEN_PHASE_INDEX = (0, 2, 4, 6)
YELLOW_PHASE_INDEX = (1, 3, 5, 7)
PROGRAM_PHASE_COUNT = 8
PROGRAM_ID = "adaptive"

KEEP = 0
SWITCH = 1
SKIP = 2
ACTION_NAMES = (
    "keep current green",
    "switch to the next green stage",
    "skip the next green stage",
)
# A skip passes over the next stage entirely: the junction still runs a yellow
# clearance, then opens the stage after the one it would have served. On this
# program that is what lets a controller leave an empty protected movement
# unserved instead of giving it the minimum green.


def skip_target(stage: int) -> int:
    """The stage a skip from `stage` opens."""
    return (stage + 2) % STAGE_COUNT


def stage_of_phase(phase_index: int) -> int | None:
    """Green stage served by a program phase, or None during a yellow clearance."""
    if phase_index in GREEN_PHASE_INDEX:
        return GREEN_PHASE_INDEX.index(phase_index)
    return None


def phase_of_stage(stage: int) -> int:
    return GREEN_PHASE_INDEX[stage % STAGE_COUNT]


def next_stage(stage: int) -> int:
    return (stage + 1) % STAGE_COUNT


@dataclass(frozen=True)
class SafetyLimits:
    """Rules enforced by the controller layer, never by the policy."""

    min_green: float = 10.0
    max_green: float = 60.0
    yellow_time: float = 3.0

    def legal_actions(self, green_elapsed: float, skip_available: bool = False) -> tuple[int, ...]:
        """Keep is always legal; switching only once the minimum green has passed.

        Skipping is legal exactly when switching is: it is a switch with a different
        target stage, and it passes through the same yellow clearance.
        """
        if green_elapsed >= self.min_green:
            return (KEEP, SWITCH, SKIP) if skip_available else (KEEP, SWITCH)
        return (KEEP,)

    def apply(self, action: int, green_elapsed: float, skip_available: bool = False) -> int:
        """Clamp a requested action to the safety rules."""
        if action not in (KEEP, SWITCH, SKIP):
            raise ValueError(f"unknown action {action!r}")
        if action != KEEP and not skip_available:
            # a policy trained with skipping driving an environment without it: fall
            # back to the advance it would have made, rather than an illegal request
            action = SWITCH
        if action != KEEP and green_elapsed < self.min_green:
            return KEEP
        if green_elapsed >= self.max_green:
            # the maximum green forces a switch; a skip would be legal too, but the
            # stage that is over-running is the one being left, so advance
            return SWITCH
        return action
