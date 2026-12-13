#!/usr/bin/env python3
"""Render frames of a run without the GUI, from the vehicle positions TraCI reports.

Each frame is drawn from the network geometry plus the lane and position of every
vehicle at that instant, so it shows the real simulation state. Used for the
demonstration recording, because it is fast and does not need a display.

    python scripts/render_run.py --controller dqn --checkpoint checkpoints/dqn-moderate.pt \
        --profile surge --seed 1 --frames 12 --from-time 300 --out /tmp/rec_dqn
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rltsc.config import NETWORK_FILE, EnvConfig  # noqa: E402
from rltsc.env import TrafficSignalEnv  # noqa: E402


def lane_geometry():
    """Lane id -> polyline, and lane id -> (length, direction) for placing vehicles."""
    root = ET.parse(NETWORK_FILE).getroot()
    shapes = {}
    for edge in root.findall("edge"):
        if edge.get("function") == "internal":
            continue
        for lane in edge.findall("lane"):
            points = [tuple(float(value) for value in pair.split(",")) for pair in lane.get("shape").split()]
            shapes[lane.get("id")] = points
    return shapes


def build_controller(args):
    if args.controller == "ppo":
        from rltsc.policy import PpoController

        return PpoController(args.checkpoint or ROOT / "checkpoints" / "ppo-moderate.pt")
    if args.controller == "dqn":
        from rltsc.dqn import DqnController

        return DqnController(args.checkpoint or ROOT / "checkpoints" / "dqn-moderate.pt")
    from rltsc.controllers import make_controller

    return make_controller(args.controller, seed=args.seed)


def vehicle_points(traci, shapes):
    """Position of every vehicle, interpolated along its lane's shape."""
    points = []
    for vehicle in traci.vehicle.getIDList():
        lane = traci.vehicle.getLaneID(vehicle)
        if lane not in shapes:
            continue
        position = traci.vehicle.getLanePosition(vehicle)
        polyline = np.array(shapes[lane])
        segment = np.diff(polyline, axis=0)
        lengths = np.linalg.norm(segment, axis=1)
        cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
        total = cumulative[-1]
        if total <= 0:
            continue
        target = min(max(position, 0.0), total)
        index = int(np.searchsorted(cumulative, target, side="right") - 1)
        index = min(index, len(segment) - 1)
        fraction = (target - cumulative[index]) / max(lengths[index], 1e-6)
        points.append(polyline[index] + fraction * segment[index])
    return points


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", default="fixed")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--profile", default="surge")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=620.0)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--from-time", type=float, default=300.0)
    parser.add_argument("--min-green", type=float, default=18.0)
    parser.add_argument("--boundary", default="-110,-110,110,110")
    parser.add_argument("--label", default=None)
    parser.add_argument("--prefix", default="frame")
    parser.add_argument("--out", default=str(ROOT / "runs" / "render"))
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob(f"{args.prefix}_*.png"):
        stale.unlink()
    shapes = lane_geometry()
    xmin, ymin, xmax, ymax = (float(value) for value in args.boundary.split(","))
    every = max(1.0, (args.seconds - args.from_time) / max(1, args.frames))

    config = EnvConfig().with_overrides(duration=args.seconds, burn_in=0.0, profile=args.profile,
                                        min_green=args.min_green)
    controller = build_controller(args)
    label = args.label or controller.describe()

    with TrafficSignalEnv(config, workdir=ROOT / "runs") as env:
        observations, _ = env.reset(seed=args.seed, profile=args.profile)
        import traci

        saved, next_capture = 0, args.from_time
        while env.time < args.seconds and saved < args.frames:
            observations, _, done, _ = env.step(controller.act(observations, env))
            if env.time < next_capture:
                if done:
                    break
                continue
            figure, axes = plt.subplots(figsize=(9, 9), dpi=100)
            figure.patch.set_facecolor("#12141a")
            axes.set_facecolor("#12141a")
            axes.add_collection(LineCollection([np.array(shape) for shape in shapes.values()],
                                               colors="#9aa3b2", linewidths=2.2, zorder=1))
            points = vehicle_points(traci, shapes)
            if points:
                array = np.array(points)
                axes.scatter(array[:, 0], array[:, 1], s=90, c="#ffc400", edgecolors="#7a5a00",
                             linewidths=0.5, zorder=3)
            axes.set_xlim(xmin, xmax)
            axes.set_ylim(ymin, ymax)
            axes.set_aspect("equal")
            axes.set_xticks([])
            axes.set_yticks([])
            for spine in axes.spines.values():
                spine.set_visible(False)
            axes.set_title(f"{label}\nt = {env.time:.0f} s   vehicles in the network: {traci.vehicle.getIDCount()}",
                           color="#e5e7eb", fontsize=13)
            figure.tight_layout()
            figure.savefig(out / f"{args.prefix}_{saved:04d}.png", facecolor=figure.get_facecolor())
            plt.close(figure)
            saved += 1
            next_capture += every
            if done:
                break
    print(f"wrote {saved} frames to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
