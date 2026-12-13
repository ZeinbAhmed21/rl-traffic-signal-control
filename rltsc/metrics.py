"""Episode measurements.

Waiting time and travel time come from SUMO's per-vehicle trip records, queue
length from sampling the approach lanes while the episode runs, and throughput
from the number of trips that finished inside the measured window.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class EpisodeResult:
    controller: str
    profile: str
    seed: int
    duration: float
    burn_in: float
    measured_seconds: float
    vehicles_loaded: int
    vehicles_arrived: int
    vehicles_unfinished: int
    mean_waiting_time: float
    mean_queue_length: float
    throughput: float
    mean_travel_time: float
    mean_time_loss: float
    teleports: int

    def as_dict(self) -> dict:
        return asdict(self)


def wait_for_output(path: Path, timeout: float = 30.0) -> None:
    """Wait until SUMO has finished writing a closing tag to an output file."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists():
            with path.open("rb") as handle:
                handle.seek(max(0, path.stat().st_size - 512))
                if b"</" in handle.read():
                    return
        time.sleep(0.1)
    raise TimeoutError(f"{path} was still being written after {timeout:g} s")


def read_tripinfo(path: Path | str, burn_in: float) -> dict:
    """Summarise the trips that finished after the warm-up period."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no trip records at {path}")
    wait_for_output(path)
    root = ET.parse(path).getroot()
    trips = list(root.findall("tripinfo"))
    measured = [trip for trip in trips if float(trip.get("arrival")) >= burn_in]
    if not measured:
        raise RuntimeError("no trip finished inside the measured window")

    def mean(attribute: str) -> float:
        return sum(float(trip.get(attribute, 0.0)) for trip in measured) / len(measured)

    return {
        "vehicles_loaded": len(trips),
        "vehicles_arrived": len(measured),
        "vehicles_unfinished": len(trips) - len(measured),
        "mean_waiting_time": mean("waitingTime"),
        "mean_travel_time": mean("duration"),
        "mean_time_loss": mean("timeLoss"),
    }


def read_teleports(path: Path | str) -> int:
    path = Path(path)
    if not path.exists():
        return 0
    root = ET.parse(path).getroot()
    teleports = root.find(".//teleports")
    return int(teleports.get("total", 0)) if teleports is not None else 0


def summarise(episode_info: dict, queue_samples, statistics_path: Path | str | None = None) -> EpisodeResult:
    trips = read_tripinfo(episode_info["tripinfo"], episode_info["burn_in"])
    measured_seconds = episode_info["duration"] - episode_info["burn_in"]
    queues = [value for when, value in queue_samples if when >= episode_info["burn_in"]]
    if not queues:
        raise RuntimeError("no queue samples inside the measured window")
    return EpisodeResult(
        controller=episode_info.get("controller", "unknown"),
        profile=episode_info["profile"],
        seed=episode_info["seed"],
        duration=episode_info["duration"],
        burn_in=episode_info["burn_in"],
        measured_seconds=measured_seconds,
        vehicles_loaded=trips["vehicles_loaded"],
        vehicles_arrived=trips["vehicles_arrived"],
        vehicles_unfinished=trips["vehicles_unfinished"],
        mean_waiting_time=trips["mean_waiting_time"],
        mean_queue_length=sum(queues) / len(queues),
        throughput=trips["vehicles_arrived"] / measured_seconds * 3600.0,
        mean_travel_time=trips["mean_travel_time"],
        mean_time_loss=trips["mean_time_loss"],
        teleports=read_teleports(statistics_path or episode_info.get("statistics", "")),
    )


HEADER = (
    f"{'profile':<11} {'seed':>5}  {'controller':<11} {'wait s/veh':>11}"
    f" {'queue veh/lane':>15} {'throughput veh/h':>17} {'travel time s':>14} {'arrived':>8}"
)


def format_row(result: EpisodeResult) -> str:
    return (
        f"{result.profile:<11} {result.seed:>5}  {result.controller:<11}"
        f" {result.mean_waiting_time:>11.2f} {result.mean_queue_length:>15.2f}"
        f" {result.throughput:>17.1f} {result.mean_travel_time:>14.2f}"
        f" {result.vehicles_arrived:>8}"
    )
