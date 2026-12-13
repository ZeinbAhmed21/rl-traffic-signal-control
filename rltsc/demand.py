"""Seeded vehicle demand for one episode.

Demand is written to a route file before the simulation starts, so the same
profile and seed give byte-identical traffic to every controller. Vehicles are
never inserted by the controller loop, which keeps the comparison between two
controllers honest.
"""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from pathlib import Path

from .config import PROFILES, rate_at
from .network import Network

VEHICLE_TYPE = {
    "id": "passenger",
    "vClass": "passenger",
    "accel": "2.6",
    "decel": "4.5",
    "sigma": "0.5",
    "length": "5.0",
    "minGap": "2.5",
    "maxSpeed": "13.89",
    "speedFactor": "1.0",
    "carFollowModel": "Krauss",
}


def arrival_times(rate_per_hour: float, duration: float, rng: random.Random) -> list[float]:
    """Poisson arrivals: exponential headways until the episode ends."""
    if rate_per_hour <= 0:
        return []
    times = []
    now = 0.0
    mean_headway = 3600.0 / rate_per_hour
    while True:
        now += rng.expovariate(1.0 / mean_headway)
        if now > duration:
            return times
        times.append(round(now, 2))


def segment_edges(profile: str, duration: float) -> list[tuple[float, float]]:
    """Time boundaries at which a profile's offered rate changes."""
    spec = PROFILES[profile]
    if "schedule" not in spec:
        return [(0.0, duration)]
    edges = []
    for start, end, _, _ in spec["schedule"]:
        start = max(0.0, start)
        end = min(duration, end)
        if start < end:
            edges.append((start, end))
    return edges


def arrival_times_scheduled(profile: str, axis: str, duration: float, rng: random.Random) -> list[float]:
    """Poisson arrivals whose rate changes at the profile's segment boundaries."""
    times = []
    for start, end in segment_edges(profile, duration):
        rate = rate_at(profile, axis, start + 1e-6)
        if rate <= 0:
            continue
        local = arrival_times(rate, end - start, rng)
        times.extend(round(start + value, 2) for value in local)
    return sorted(times)


def exit_weights(network: Network, entry: str, options: list[str], bias: float) -> list[float]:
    """Prefer the exits that continue the entry's direction of travel."""
    edge = network.edges[entry]
    ax, ay = network.coordinates[edge.from_node]
    bx, by = network.coordinates[edge.to_node]
    heading = (bx - ax, by - ay)
    straight, turning = [], []
    for option in options:
        start = network.edges[option].from_node
        tx, ty = network.coordinates[start]
        direction = (tx - bx, ty - by)
        dot = heading[0] * direction[0] + heading[1] * direction[1]
        (straight if dot > 0 else turning).append(option)
    weights = [0.0] * len(options)
    for option in straight:
        weights[options.index(option)] = bias / max(1, len(straight))
    for option in turning:
        weights[options.index(option)] = (1.0 - bias) / max(1, len(turning))
    return weights


def build_demand(
    network: Network,
    profile: str,
    seed: int,
    duration: float,
    path: Path,
) -> dict:
    """Write a route file for one profile and seed; return a small summary."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}, choose from {sorted(PROFILES)}")
    spec = PROFILES[profile]
    rng = random.Random(seed)
    entries = network.entry_edges()
    exits = network.exit_edges()

    root = ET.Element("routes")
    root.append(ET.Comment(f" profile={profile} seed={seed} duration={duration:g}s "))
    ET.SubElement(root, "vType", VEHICLE_TYPE)

    vehicles = []
    if "entries" in spec:
        # one rate per external entry, and a bias towards leaving the grid by the exit
        # that continues the direction the vehicle entered on
        bias = float(spec.get("straight_bias", 0.0))
        for entry, rate in spec["entries"].items():
            departures = arrival_times(float(rate), duration, rng)
            home = network.edges[entry].to_node
            options = [exit_edge for exit_edge in exits if network.edges[exit_edge].from_node != home]
            weights = exit_weights(network, entry, options, bias)
            for depart in departures:
                destination = rng.choices(options, weights=weights, k=1)[0]
                vehicles.append((depart, entry, destination))
        entries = []

    for entry in entries:
        axis = network.entry_axis(entry)
        if "schedule" in spec:
            departures = arrival_times_scheduled(profile, axis, duration, rng)
        else:
            rate = spec["east_west_rate"] if axis == "east_west" else spec["north_south_rate"]
            departures = arrival_times(rate, duration, rng)
        # vehicles leaving the grid must use an exit other than the one they
        # entered next to, otherwise they would have to turn around
        home = network.edges[entry].to_node
        options = [exit_edge for exit_edge in exits if network.edges[exit_edge].from_node != home]
        for depart in departures:
            destination = rng.choice(options)
            vehicles.append((depart, entry, destination))

    vehicles.sort(key=lambda item: (item[0], item[1], item[2]))
    counts = {}
    for index, (depart, entry, destination) in enumerate(vehicles):
        route = network.route(entry, destination)
        ET.SubElement(
            root,
            "vehicle",
            {
                "id": f"{profile}_{index:05d}",
                "type": VEHICLE_TYPE["id"],
                "depart": f"{depart:.2f}",
                "departLane": "best",
                "departSpeed": "max",
            },
        ).append(ET.Element("route", {"edges": " ".join(route)}))
        counts[entry] = counts.get(entry, 0) + 1

    ET.indent(root, space="    ")
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)

    return {
        "profile": profile,
        "seed": seed,
        "vehicles": len(vehicles),
        "per_entry": dict(sorted(counts.items())),
        "path": str(path),
    }
