#!/usr/bin/env python3
"""A short recording of two agents controlling two junctions, plus an evaluation run.

The view is zoomed on two neighbouring junctions so both agents are on screen at once,
each with its own signal state drawn on its own junction. The run uses the queue-pressure
rule, the comparison rule from the report, because it makes the two agents visibly decide
differently; the PPO policy drives all four junctions in lockstep (the DQN policy does not),
which makes for a poor picture of two agents even though it is the finding.

The second half runs one short episode with the fixed-time plan, PPO and DQN and plots the
queue each one left behind, so the recording ends on a measured comparison rather than a
claim.

    python scripts/demo_two_agents.py --out /tmp/demo2
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rltsc.config import EnvConfig  # noqa: E402
from rltsc.controllers import QueuePressureController  # noqa: E402
from rltsc.env import TrafficSignalEnv  # noqa: E402
from rltsc.network import Network  # noqa: E402
from rltsc.signals import STAGE_NAMES  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from render_run import lane_geometry, vehicle_points  # noqa: E402

BACKGROUND = "#12141a"
STAGE_COLOURS = ("#4f9fe0", "#4fc48a", "#e0a94f", "#b07fd0")
AGENTS = ("J00", "J10")
PROFILE = "moderate"
SEED = 42
SECONDS = 620.0
FROM_TIME = 300.0
FRAMES = 40
EVAL_SECONDS = 420.0


def draw_agent(axes, traci, agent, junction):
    phase = traci.trafficlight.getPhase(agent)
    stage = phase // 2 if phase % 2 == 0 else None
    colour = "#6b7280" if stage is None else STAGE_COLOURS[stage]
    label = "yellow clearance" if stage is None else f"stage {stage}: {STAGE_NAMES[stage]}"
    axes.scatter([junction.x], [junction.y], s=340, c=colour, alpha=0.35, edgecolors=colour, zorder=2)
    axes.text(junction.x, junction.y + 16, agent, color="#f3f4f6", fontsize=11, ha="center",
              weight="bold", zorder=5)
    axes.text(junction.x, junction.y - 26, label, color=colour, fontsize=8.5, ha="center", zorder=5)


def render_two_agents(out: Path, boundary):
    shapes = lane_geometry()
    network = Network()
    junctions = [network.junctions[agent] for agent in AGENTS]
    xmin, ymin, xmax, ymax = boundary
    every = max(1.0, (SECONDS - FROM_TIME) / FRAMES)

    config = EnvConfig().with_overrides(duration=SECONDS, burn_in=0.0, profile=PROFILE)
    controller = QueuePressureController()
    saved = 0
    with TrafficSignalEnv(config, workdir=ROOT / "runs") as env:
        observations, _ = env.reset(seed=SEED, profile=PROFILE)
        import traci

        next_capture = FROM_TIME
        while env.time < SECONDS and saved < FRAMES:
            observations, _, done, _ = env.step(controller.act(observations, env))
            if env.time < next_capture:
                if done:
                    break
                continue
            figure, axes = plt.subplots(figsize=(10, 5.6), dpi=100)
            figure.patch.set_facecolor(BACKGROUND)
            axes.set_facecolor(BACKGROUND)
            axes.add_collection(LineCollection([np.array(shape) for shape in shapes.values()],
                                               colors="#8b93a3", linewidths=1.8, zorder=1))
            points = vehicle_points(traci, shapes)
            if points:
                array = np.array(points)
                axes.scatter(array[:, 0], array[:, 1], s=55, c="#ffc400", edgecolors="#7a5a00",
                             linewidths=0.4, zorder=3)
            for agent, junction in zip(AGENTS, junctions):
                draw_agent(axes, traci, agent, junction)
            axes.set_xlim(xmin, xmax)
            axes.set_ylim(ymin, ymax)
            axes.set_aspect("equal")
            axes.set_xticks([])
            axes.set_yticks([])
            for spine in axes.spines.values():
                spine.set_visible(False)
            axes.set_title(
                f"Two agents, two junctions, each deciding on its own  (queue-pressure rule)\n"
                f"t = {env.time:.0f} s   vehicles in the network: {traci.vehicle.getIDCount()}",
                color="#e5e7eb", fontsize=11.5, loc="left")
            figure.tight_layout()
            figure.savefig(out / f"run_{saved:04d}.png", facecolor=figure.get_facecolor())
            plt.close(figure)
            saved += 1
            next_capture += every
            if done:
                break
    return saved


def evaluation(out: Path):
    """One short episode per controller, same seed, plotting the queue each leaves behind."""
    from rltsc.dqn import DqnController
    from rltsc.policy import PpoController

    controllers = {
        "fixed-time plan": None,
        "PPO": PpoController(ROOT / "checkpoints" / "ppo-moderate.pt"),
        "DQN": DqnController(ROOT / "checkpoints" / "dqn-moderate.pt"),
    }
    from rltsc.controllers import make_controller

    controllers["fixed-time plan"] = make_controller("fixed", seed=SEED)

    series, means = {}, {}
    for name, controller in controllers.items():
        config = EnvConfig().with_overrides(duration=EVAL_SECONDS, burn_in=0.0, profile=PROFILE)
        with TrafficSignalEnv(config, workdir=ROOT / "runs") as env:
            observations, _ = env.reset(seed=SEED, profile=PROFILE)
            times, queues = [], []
            done = False
            while not done:
                observations, _, done, _ = env.step(controller.act(observations, env))
                if env.time >= 120:
                    times.append(env.time)
                    queues.append(sum(sum(observations[a][:4]) for a in env.agents) / len(env.agents))
        series[name] = (times, queues)
        means[name] = sum(queues) / len(queues)

    frames = []
    for step in range(18):
        figure, axes = plt.subplots(figsize=(9, 7), dpi=100)
        figure.patch.set_facecolor(BACKGROUND)
        axes.set_facecolor(BACKGROUND)
        colours = ("#9aa3b2", "#4fc48a", "#e0a94f")
        for index, (name, (times, queues)) in enumerate(series.items()):
            keep = max(1, int(len(times) * min(1.0, (step + 1) / 12)))
            axes.plot(times[:keep], queues[:keep], color=colours[index], linewidth=2.0, label=name)
        axes.set_xlim(120, EVAL_SECONDS)
        axes.set_ylim(0, max(max(q) for _, q in series.values()) * 1.15)
        axes.set_xlabel("simulation time (s)", color="#cbd5e1")
        axes.set_ylabel("mean queued vehicles per junction", color="#cbd5e1")
        axes.tick_params(colors="#94a3b8")
        axes.grid(alpha=0.15)
        axes.spines[["top", "right"]].set_visible(False)
        for spine in ("left", "bottom"):
            axes.spines[spine].set_color("#475569")
        axes.set_title("Evaluation run: one episode, seed 42, same demand for all three",
                       color="#e5e7eb", fontsize=11.5, loc="left")
        axes.legend(facecolor=BACKGROUND, edgecolor="#334155", labelcolor="#e5e7eb", fontsize=9)
        if step >= 12:
            text = "   ".join(f"{name}: {value:.2f}" for name, value in means.items())
            axes.text(0.5, -0.16, "mean over the run -  " + text, transform=axes.transAxes,
                      color="#cbd5e1", fontsize=9.5, ha="center")
        figure.tight_layout()
        path = out / f"eval_{step:04d}.png"
        figure.savefig(path, facecolor=figure.get_facecolor())
        plt.close(figure)
        frames.append(path)
    return means, frames


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "runs" / "demo2"))
    parser.add_argument("--boundary", default=None)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.png"):
        stale.unlink()

    if args.boundary:
        boundary = tuple(float(value) for value in args.boundary.split(","))
    else:
        network = Network()
        xs = [network.junctions[agent].x for agent in AGENTS]
        ys = [network.junctions[agent].y for agent in AGENTS]
        boundary = (min(xs) - 190, min(ys) - 170, max(xs) + 190, max(ys) + 170)
    saved = render_two_agents(out, boundary)
    means, _ = evaluation(out)
    print(f"rendered {saved} run frames; evaluation means {means}")

    movie = ROOT / "docs" / "demo-two-agents.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", "5", "-i", str(out / "run_%04d.png"),
        "-framerate", "2", "-i", str(out / "eval_%04d.png"),
        "-filter_complex",
        "[0:v]scale=1080:840:force_original_aspect_ratio=decrease,pad=1080:840:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p[a];"
        "[1:v]scale=1080:840:force_original_aspect_ratio=decrease,pad=1080:840:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p[b];"
        "[a][b]concat=n=2:v=1:a=0[out]",
        "-map", "[out]", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(movie),
    ], check=True)
    print(f"wrote {movie}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
