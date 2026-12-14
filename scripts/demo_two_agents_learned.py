#!/usr/bin/env python3
"""Two junctions, two agents, one learned policy, recorded from a real episode.

The earlier recording of two agents used the hand-written queue-pressure rule, because
the first PPO policy drove all four junctions in lockstep. With the skipping action space
a learned policy can leave an empty protected left turn unserved while its neighbour
serves one, so the two junctions can be seen deciding differently under the policy
itself. That is what this records.

Each frame is drawn from the running simulation: the two junctions on the map, the stage
each is serving, and the action each agent has just chosen, with the last few decisions
kept on screen. The recording is joined from the frames with ffmpeg.

    python scripts/demo_two_agents_learned.py --checkpoint checkpoints/dqn-skip.pt --frames 120 \
        --out docs/demo-two-agents-learned.mp4
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from render_run import lane_geometry, vehicle_points  # noqa: E402
from rltsc.config import EnvConfig  # noqa: E402
from rltsc.env import TrafficSignalEnv  # noqa: E402
from rltsc.network import Network  # noqa: E402
from rltsc.dqn import DqnController  # noqa: E402
from rltsc.policy import PpoController  # noqa: E402
from rltsc.signals import ACTION_NAMES, STAGE_NAMES  # noqa: E402

BACKGROUND = "#12141a"
STAGE_COLOURS = ("#4f9fe0", "#4fc48a", "#e0a94f", "#b07fd0")
ACTION_COLOURS = ("#9ca3af", "#f0b429", "#4fc48a")
AGENTS = ("J00", "J10")
PROFILE = "moderate"
SEED = 42
FROM_TIME = 300.0
TO_TIME = 900.0
FRAMES = 120   # one frame per 5 s decision over the 600 s window
HISTORY = 5


def draw_junction(axes, traci, agent, junction, action):
    phase = traci.trafficlight.getPhase(agent)
    stage = phase // 2 if phase % 2 == 0 else None
    colour = "#6b7280" if stage is None else STAGE_COLOURS[stage]
    label = "yellow clearance" if stage is None else f"stage {stage}: {STAGE_NAMES[stage]}"
    axes.scatter([junction.x], [junction.y], s=420, c=colour, alpha=0.35, edgecolors=colour, zorder=2)
    axes.text(junction.x, junction.y + 18, agent, color="#f3f4f6", fontsize=12, ha="center",
              weight="bold", zorder=5)
    axes.text(junction.x, junction.y - 28, label, color=colour, fontsize=8.5, ha="center", zorder=5)
    if action is not None:
        axes.text(junction.x, junction.y - 44, ACTION_NAMES[action], color=ACTION_COLOURS[action],
                  fontsize=8.5, ha="center", zorder=5)


def render(checkpoint: Path, out: Path, frames: int, from_time: float, to_time: float) -> dict:
    network = Network()
    shapes = lane_geometry()
    junctions = [network.junctions[agent] for agent in AGENTS]
    points = np.array([point for shape in shapes.values() for point in shape])
    xmin, ymin = points.min(axis=0)
    xmax, ymax = points.max(axis=0)
    margin = 60.0
    every = max(1.0, (to_time - from_time) / frames)

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    is_actor_critic = "policy_head.weight" in state["model"]
    controller = PpoController(checkpoint) if is_actor_critic else DqnController(checkpoint)
    observation_size = int(state.get("observation_size", 17))
    action_size = int(state.get("action_size", 2))
    settings = EnvConfig().with_overrides(
        skip_stages=bool(state.get("skip_stages", action_size >= 3)),
        turn_features=bool(state.get("turn_features", observation_size > 17)),
        team_weight=float(state.get("team_weight", 0.0)),
        duration=to_time,
        burn_in=0.0,
        profile=PROFILE,
    )
    history: dict[str, list[int]] = {agent: [] for agent in AGENTS}
    current: dict[str, int | None] = {agent: None for agent in AGENTS}
    differed = 0
    decisions = 0
    action_totals = {agent: [0, 0, 0] for agent in AGENTS}
    saved = 0

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        frame_dir = Path(temporary)
        with TrafficSignalEnv(settings, workdir=Path(tempfile.gettempdir()) / "rltsc-demo") as env:
            observations, _ = env.reset(seed=SEED, profile=PROFILE)
            import traci

            next_capture = from_time
            done = False
            while not done:
                actions = controller.act(observations, env)
                for agent in AGENTS:
                    current[agent] = actions[agent]
                    action_totals[agent][actions[agent]] += 1
                    history[agent].append(actions[agent])
                    history[agent] = history[agent][-HISTORY:]
                if len({actions[agent] for agent in AGENTS}) > 1:
                    differed += 1
                decisions += 1
                observations, _, done, _ = env.step(actions)

                if env.time < next_capture or saved >= frames:
                    continue
                figure, axes = plt.subplots(figsize=(12.8, 7.2), dpi=100)
                figure.patch.set_facecolor(BACKGROUND)
                axes.set_facecolor(BACKGROUND)
                axes.add_collection(LineCollection([np.array(shape) for shape in shapes.values()],
                                                   colors="#8b93a3", linewidths=1.8, zorder=1))
                vehicles = vehicle_points(traci, shapes)
                if vehicles:
                    array = np.array(vehicles)
                    axes.scatter(array[:, 0], array[:, 1], s=48, c="#ffc400", edgecolors="#7a5a00",
                                 linewidths=0.4, zorder=3)
                for agent, junction in zip(AGENTS, junctions):
                    draw_junction(axes, traci, agent, junction, current[agent])
                axes.set_xlim(xmin - margin, xmax + margin)
                axes.set_ylim(ymin - margin, ymax + margin)
                axes.set_aspect("equal")
                axes.set_xticks([])
                axes.set_yticks([])
                for spine in axes.spines.values():
                    spine.set_visible(False)
                axes.set_title(
                    "Two agents, two junctions, each deciding for itself\n"
                    f"{controller.describe()}   "
                    f"t = {env.time:.0f} s   vehicles in the network: {traci.vehicle.getIDCount()}",
                    color="#e5e7eb", fontsize=12, loc="left")
                for row, agent in enumerate(AGENTS):
                    recent = "   ".join(ACTION_NAMES[action].split()[0].upper()
                                        for action in history[agent])
                    axes.text(0.012, 0.11 - row * 0.055, f"{agent} last {len(history[agent])} decisions:  {recent}",
                              transform=axes.transAxes, color=ACTION_COLOURS[history[agent][-1]],
                              fontsize=10.5, family="monospace")
                figure.tight_layout()
                figure.savefig(frame_dir / f"frame_{saved:04d}.png", facecolor=figure.get_facecolor())
                plt.close(figure)
                saved += 1
                next_capture += every

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise SystemExit("ffmpeg is needed to join the frames into a recording")
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-framerate", "6",
             "-i", str(frame_dir / "frame_%04d.png"),
             "-vf", "format=yuv420p", "-c:v", "libx264", "-crf", "23", str(out)],
            check=True,
        )

    return {
        "checkpoint": str(checkpoint),
        "frames": saved,
        "decisions": decisions,
        "instants_with_different_actions": differed,
        "share_with_different_actions": differed / max(1, decisions),
        "actions": {agent: {"keep": totals[0], "switch": totals[1], "skip": totals[2]}
                    for agent, totals in action_totals.items()},
        "output": str(out),
        "bytes": out.stat().st_size if out.exists() else 0,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/dqn-skip.pt")
    parser.add_argument("--out", default="docs/demo-two-agents-learned.mp4")
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--from", dest="from_time", type=float, default=FROM_TIME)
    parser.add_argument("--to", dest="to_time", type=float, default=TO_TIME)
    args = parser.parse_args(argv)

    summary = render(ROOT / args.checkpoint, ROOT / args.out, args.frames, args.from_time, args.to_time)
    print(f"wrote {summary['output']} ({summary['bytes'] / 1024:.0f} kB, {summary['frames']} frames)")
    print(f"the two junctions took different actions in "
          f"{summary['instants_with_different_actions']} of {summary['decisions']} decisions "
          f"({100 * summary['share_with_different_actions']:.1f}%)")
    for agent, counts in summary["actions"].items():
        print(f"  {agent}: keep {counts['keep']}, switch {counts['switch']}, skip {counts['skip']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
