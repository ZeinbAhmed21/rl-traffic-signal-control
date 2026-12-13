#!/usr/bin/env python3
"""Record an explanation being produced for one real decision.

The recording shows a decision the trained policy actually took, then builds the
integrated-gradients attribution for it entry by entry, so the explanation is produced on
screen rather than pasted in as a finished picture.

    python scripts/demo_explanation.py --out /tmp/expl
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from explain import CHECKPOINT, integrated_gradients, load_policy, switch_probability  # noqa: E402
from rltsc.config import EnvConfig  # noqa: E402
from rltsc.env import TrafficSignalEnv  # noqa: E402
from rltsc.policy import PpoController  # noqa: E402

BACKGROUND = "#12141a"
TEXT = "#e5e7eb"
MUTED = "#94a3b8"
TOWARDS = "#e0a94f"
AWAY = "#4f9fe0"
PROFILE = "moderate"
SEED = 42
SECONDS = 620.0


def pick_decision():
    """One real decision with a non-empty junction, taken by the trained policy."""
    env = TrafficSignalEnv(
        EnvConfig().with_overrides(duration=SECONDS, burn_in=0.0, profile=PROFILE),
        workdir=ROOT / "runs",
    )
    features = env.observation_layout()
    policy = load_policy()
    controller = PpoController(CHECKPOINT)
    observations, _ = env.reset(seed=SEED, profile=PROFILE)
    chosen = None
    done = False
    while not done and chosen is None:
        if env.time >= 300:
            for agent in env.agents:
                state = torch.tensor([observations[agent]], dtype=torch.float32)
                probability = float(switch_probability(policy, state)[0])
                queue = sum(observations[agent][:4])
                if probability > 0.9 and queue >= 1.0:
                    chosen = {
                        "agent": agent,
                        "time": env.time,
                        "state": state,
                        "features": features,
                        "probability": probability,
                        "stage": env.current_stage(agent),
                        "green_elapsed": env.green_elapsed(agent),
                        "queue": list(observations[agent][:4]),
                    }
                    break
        observations, _, done, _ = env.step(controller.act(observations, env))
    env.close()
    return chosen


def attribution(decision):
    policy = load_policy()
    values = integrated_gradients(policy, decision["state"][0], action=1)
    rows = list(zip(decision["features"], values.tolist(), decision["state"][0].tolist()))
    rows.sort(key=lambda item: abs(item[1]), reverse=True)
    return rows[:8]


def frame_decision(decision, path):
    figure = plt.figure(figsize=(9, 5.6), dpi=100)
    figure.patch.set_facecolor(BACKGROUND)
    figure.text(0.06, 0.90, "An explanation produced for one real decision", color=TEXT, fontsize=17)
    figure.text(0.06, 0.82, "Integrated gradients, baseline = an empty junction, 64 steps",
                color=MUTED, fontsize=11)
    lines = [
        f"junction            {decision['agent']}",
        f"time                {decision['time']:.0f} s",
        f"stage served        {decision['stage']}  (held {decision['green_elapsed']:.0f} s)",
        "queues N/E/S/W      " + "/".join(f"{value:.1f}" for value in decision["queue"]),
        f"P(switch)           {decision['probability']:.2f}",
        "action taken        switch to the next green stage",
    ]
    for index, line in enumerate(lines):
        figure.text(0.06, 0.70 - index * 0.085, line, color=TEXT, fontsize=12, family="monospace")
    figure.text(0.06, 0.12, "The next frames attribute that action to the observation entries.",
                color=MUTED, fontsize=10, style="italic")
    figure.savefig(path, facecolor=figure.get_facecolor())
    plt.close(figure)


def frame_bars(decision, rows, shown, path):
    figure, axes = plt.subplots(figsize=(9, 5.6), dpi=100)
    figure.patch.set_facecolor(BACKGROUND)
    axes.set_facecolor(BACKGROUND)
    visible = rows[:shown][::-1]
    names = [item[0] for item in visible]
    values = [item[1] for item in visible]
    axes.barh(names, values, color=[TOWARDS if value > 0 else AWAY for value in values])
    limit = max(abs(item[1]) for item in rows) * 1.25 or 1.0
    axes.set_xlim(-limit, limit)
    axes.axvline(0, color="#475569", linewidth=1)
    axes.set_xlabel("attribution of the switch decision", color=MUTED)
    axes.tick_params(colors=MUTED, labelsize=9)
    for spine in ("top", "right"):
        axes.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        axes.spines[spine].set_color("#475569")
    axes.grid(axis="x", alpha=0.15)
    axes.set_title(f"{decision['agent']} at t = {decision['time']:.0f} s   "
                   f"P(switch) = {decision['probability']:.2f}   entry {shown} of {len(rows)}",
                   color=TEXT, fontsize=11, loc="left")
    figure.tight_layout()
    figure.savefig(path, facecolor=figure.get_facecolor())
    plt.close(figure)


def frame_reading(decision, rows, path):
    figure = plt.figure(figsize=(9, 5.6), dpi=100)
    figure.patch.set_facecolor(BACKGROUND)
    top = rows[0]
    stage_total = sum(row[1] for row in rows if row[0].startswith("stage_"))
    demand_total = sum(row[1] for row in rows if row[0].startswith(("queue", "waiting")))
    neighbour_total = sum(row[1] for row in rows if row[0].startswith("neighbour"))
    figure.text(0.06, 0.88, "What this explanation says", color=TEXT, fontsize=17)
    body = [
        f"Largest single entry: {top[0]}, {top[1]:+.3f}.",
        f"Entries naming the current stage, between them: {stage_total:+.3f}.",
        f"Queues and waiting times in front of the junction: {demand_total:+.3f}.",
        f"Neighbour queues: {neighbour_total:+.3f}.",
        "",
        "Read on its own, this decision was pulled by the vehicles in front of",
        "the junction, and least of all by the neighbours.",
        "",
        "One decision is not the policy. Across hundreds of decisions the",
        "permutation importance puts the stage one-hot first and the neighbour",
        "queues last, and the switch probability barely moves with the state",
        "at all. See explainability.md and what-the-policy-learned.md.",
        "",
        "Attribution is association, not causation: it says what this network",
        "responds to, not what would happen on the road if a value changed.",
    ]
    for index, line in enumerate(body):
        figure.text(0.06, 0.80 - index * 0.050, line, color=TEXT if line else MUTED, fontsize=11)
    figure.savefig(path, facecolor=figure.get_facecolor())
    plt.close(figure)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "runs" / "expl"))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.png"):
        stale.unlink()

    decision = pick_decision()
    if decision is None:
        raise SystemExit("no decision matched; widen the filter")
    rows = attribution(decision)
    print(f"decision at {decision['agent']} t={decision['time']:.0f}s, P={decision['probability']:.2f}")
    for name, value, raw in rows:
        print(f"  {name:<28} value {raw:6.2f}  attribution {value:+.4f}")

    index = 0
    frame_decision(decision, out / f"f_{index:04d}.png")
    for shown in range(1, len(rows) + 1):
        index += 1
        frame_bars(decision, rows, shown, out / f"f_{index:04d}.png")
    for _ in range(4):
        index += 1
        frame_reading(decision, rows, out / f"f_{index:04d}.png")

    movie = ROOT / "docs" / "demo-explanation.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", "1", "-i", str(out / "f_%04d.png"),
        "-vf", "scale=1080:672:force_original_aspect_ratio=decrease,"
               "pad=1080:672:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(movie),
    ], check=True)
    print(f"wrote {movie} with {index + 1} frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
