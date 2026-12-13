#!/usr/bin/env python3
"""Render frames of one episode in sumo-gui, for the README and for the demo.

    python scripts/capture_run.py --profile moderate --seed 42 --seconds 600 --frames 60 --out docs/frames

Needs a display; on a headless machine run it under xvfb-run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rltsc.config import EnvConfig  # noqa: E402
from rltsc.controllers import make_controller  # noqa: E402
from rltsc.env import TrafficSignalEnv  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Capture sumo-gui frames of one episode.")
    parser.add_argument("--controller", default="fixed", help="fixed, min-cycle, pressure or ppo")
    parser.add_argument("--checkpoint", default=None, help="checkpoint for --controller ppo")
    parser.add_argument("--min-green", type=float, default=None)
    parser.add_argument("--profile", default="moderate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seconds", type=float, default=600.0)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--out", default=str(ROOT / "docs" / "frames"))
    parser.add_argument("--window", type=int, default=900)
    parser.add_argument("--boundary", default="-360,-360,760,760",
                        help="view boundary as xmin,ymin,xmax,ymax in metres")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("frame_*.png"):
        stale.unlink()

    config = EnvConfig().with_overrides(
        duration=args.seconds, burn_in=0.0, profile=args.profile, seed=args.seed, gui=True,
        min_green=args.min_green if args.min_green is not None else EnvConfig.min_green,
    )
    if args.controller == "ppo":
        from rltsc.policy import PpoController

        controller = PpoController(args.checkpoint or ROOT / "checkpoints" / "ppo-varying.pt")
    else:
        controller = make_controller(args.controller, seed=args.seed)
    every = max(1.0, args.seconds / args.frames)
    saved = 0

    with TrafficSignalEnv(config, workdir=ROOT / "runs") as env:
        observations, _ = env.reset()
        import traci

        view = traci.gui.getIDList()[0]
        traci.gui.setSchema(view, "standard")
        xmin, ymin, xmax, ymax = (float(value) for value in args.boundary.split(","))
        traci.gui.setBoundary(view, xmin, ymin, xmax, ymax)
        next_capture = every
        while env.time < args.seconds:
            observations, _, done, _ = env.step(controller.act(observations, env))
            if env.time >= next_capture:
                path = out / f"frame_{saved:04d}.png"
                traci.gui.screenshot(view, str(path), args.window, args.window)
                saved += 1
                next_capture += every
            if done:
                break
    print(f"wrote {saved} frames to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
