"""Episode settings and demand profiles."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
NETWORK_FILE = PACKAGE_ROOT / "net" / "grid2x2.net.xml"
PROGRAM_FILE = PACKAGE_ROOT / "net" / "grid2x2.tll.xml"

# The symmetric grid, and the coupled variant whose junctions are 150 m apart so a
# queue at one junction reaches the one behind it. Both are built by
# net/build_network.py and carry the same four-stage signal program.
NETWORKS = {
    "grid2x2": (NETWORK_FILE, PROGRAM_FILE),
    "grid2x2-short": (
        PACKAGE_ROOT / "net" / "grid2x2-short.net.xml",
        PACKAGE_ROOT / "net" / "grid2x2-short.tll.xml",
    ),
}


def network_files(name: str) -> tuple[Path, Path]:
    """Network and program file for a named layout."""
    if name not in NETWORKS:
        raise ValueError(f"unknown network {name!r}, choose from {sorted(NETWORKS)}")
    return NETWORKS[name]


@dataclass(frozen=True)
class EnvConfig:
    """Everything that has to be identical between two controllers being compared.

    Defaults describe one 15 minute episode measured over its last 10 minutes.
    """

    # episode
    duration: float = 900.0
    burn_in: float = 300.0

    # control
    decision_interval: float = 5.0
    min_green: float = 10.0
    max_green: float = 60.0
    yellow_time: float = 3.0

    # reward, R = -(alpha * waiting term + beta * queue term)
    alpha: float = 1.0
    beta: float = 1.0
    wait_norm: float = 60.0     # seconds of accumulated waiting per vehicle
    queue_norm: float = 10.0    # halting vehicles per approach lane
    # Cost charged to a junction for switching stage in this interval. Zero in the
    # first experiments, where the policy learned to switch at every legal moment; a
    # positive value prices the lost time of a clearance and pushes the policy back
    # towards decisions that depend on the traffic.
    switch_cost: float = 0.0

    # Stage skipping. When on, the action set gains a third choice: pass over the next
    # green stage instead of serving it. With the four-stage program that is what lets a
    # controller leave an empty protected left turn unserved, which is a decision that
    # has to depend on the state. Off by default, so every earlier result keeps its
    # two-action environment.
    skip_stages: bool = False

    # Left-turn queues per approach, four extra observation entries. Without them the
    # observation cannot say whether the protected movement of the next stage has
    # anyone waiting, so a skip could not be a judgement. Only read when skip_stages is
    # on, and off by default for the same reason as above.
    turn_features: bool = False

    # Team reward. Each junction is paid (1 - team_weight) * its own reward plus
    # team_weight * the mean reward of all four. Zero is the independent baseline every
    # earlier result was trained and measured under.
    team_weight: float = 0.0

    # The coupled network gives each junction a reward that also prices the queue it
    # pushes onto its own outgoing links. One weight per junction, in the order of
    # Network.signal_ids; zero everywhere reproduces the symmetric study exactly.
    network: str = "grid2x2"
    spillback: tuple[float, ...] = ()

    # observation
    # The coordination ablation switches the neighbouring-queue entries off, so the
    # policy sees only its own junction. The vector keeps its length, those entries
    # are simply zero.
    neighbour_features: bool = True

    # measurement
    metric_interval: float = 5.0

    # recording
    gui_settings: str | None = None
    # TraCI port; None lets the environment pick one per episode, which avoids clashing
    # with a simulation that is still shutting down
    port: int | None = None

    # run
    profile: str = "moderate"
    seed: int = 42
    gui: bool = False

    def with_overrides(self, **changes) -> "EnvConfig":
        return replace(self, **{k: v for k, v in changes.items() if v is not None})


# Demand profiles: entry rate in vehicles per hour for every external entry leg.
# Each junction has two entry legs, so a uniform rate r gives 8 * r vehicles per hour.
# The asymmetric profile loads the east-west corridor and keeps the north-south
# corridor light, which is the case a fixed-time plan handles worst.
PROFILES = {
    "low": {
        "description": "light traffic, 480 veh/h in total",
        "east_west_rate": 60.0,
        "north_south_rate": 60.0,
    },
    "moderate": {
        "description": "busy but free flowing, 1200 veh/h in total",
        "east_west_rate": 150.0,
        "north_south_rate": 150.0,
    },
    "heavy": {
        "description": "near saturation, 2400 veh/h in total",
        "east_west_rate": 300.0,
        "north_south_rate": 300.0,
    },
    "asymmetric": {
        "description": "2000 veh/h, 1600 of it on the east-west corridor",
        "east_west_rate": 400.0,
        "north_south_rate": 100.0,
    },
    # The two profiles below change within the episode, which is what gives a policy
    # something to respond to. Each schedule entry is (start, end, east_west_rate,
    # north_south_rate) in vehicles per hour; the last entry runs to the end.
    "surge": {
        "description": "a rush-hour surge on the east-west corridor in the middle of the episode",
        "schedule": [
            (0.0, 300.0, 100.0, 100.0),
            (300.0, 620.0, 500.0, 100.0),
            (620.0, 1e9, 100.0, 100.0),
        ],
    },
    # The coupled profile is not described by one rate per axis: each external entry
    # carries its own rate, and vehicles are biased towards continuing straight
    # through the grid instead of turning out at the first exit. That makes the load
    # on each junction different, which is what the four agents need in order to
    # behave differently from one another.
    "coupled": {
        "description": "1900 veh/h, uneven per entry, with most traffic continuing straight",
        "entries": {
            "W0_J00": 400.0, "S0_J00": 100.0,
            "E1_J10": 100.0, "S1_J10": 400.0,
            "W2_J01": 200.0, "N2_J01": 200.0,
            "E3_J11": 400.0, "N3_J11": 100.0,
        },
        "straight_bias": 0.75,
    },
    "flip": {
        "description": "the heavy direction flips from east-west to north-south halfway through",
        "schedule": [
            (0.0, 450.0, 450.0, 80.0),
            (450.0, 1e9, 80.0, 450.0),
        ],
    },
}


def rate_at(profile: str, axis: str, when: float) -> float:
    """Entry rate in veh/h for one axis of one profile at a moment in the episode."""
    spec = PROFILES[profile]
    if "entries" in spec:
        return sum(spec["entries"].values())
    if "schedule" in spec:
        for start, end, east_west, north_south in spec["schedule"]:
            if start <= when < end:
                return east_west if axis == "east_west" else north_south
        return 0.0
    return spec["east_west_rate"] if axis == "east_west" else spec["north_south_rate"]


def total_rate(profile: str, when: float | None = None) -> float:
    """Vehicles per hour offered across all eight entries, at a moment or as a peak."""
    spec = PROFILES[profile]
    if "entries" in spec:
        return sum(spec["entries"].values())
    if "schedule" in spec:
        if when is None:
            return max(4.0 * east_west + 4.0 * north_south
                       for _, _, east_west, north_south in spec["schedule"])
        return 4.0 * rate_at(profile, "east_west", when) + 4.0 * rate_at(profile, "north_south", when)
    return 4.0 * spec["east_west_rate"] + 4.0 * spec["north_south_rate"]
