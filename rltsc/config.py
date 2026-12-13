"""Episode settings and demand profiles."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
NETWORK_FILE = PACKAGE_ROOT / "net" / "grid2x2.net.xml"
PROGRAM_FILE = PACKAGE_ROOT / "net" / "grid2x2.tll.xml"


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

    # observation
    # The coordination ablation switches the neighbouring-queue entries off, so the
    # policy sees only its own junction. The vector keeps its length, those entries
    # are simply zero.
    neighbour_features: bool = True

    # measurement
    metric_interval: float = 5.0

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
}


def total_rate(profile: str) -> float:
    """Vehicles per hour offered by one profile across all eight entries."""
    spec = PROFILES[profile]
    return 4.0 * spec["east_west_rate"] + 4.0 * spec["north_south_rate"]
