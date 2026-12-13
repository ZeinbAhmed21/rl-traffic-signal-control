#!/usr/bin/env python3
"""Record one episode for three controllers and write the data behind the replay page.

Everything on the page comes from a real run: the network geometry is read from the SUMO
network file, vehicle positions and signal states are recorded from the simulation every
10 s, and the explanations are integrated-gradients attributions computed on decisions the
PPO policy actually took.

    python gui/record_episode.py
    python gui/build_page.py

The first writes gui/data.json, the second turns it into the self-contained gui/index.html.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from render_run import lane_geometry, vehicle_points  # noqa: E402

from rltsc.config import EnvConfig, NETWORK_FILE  # noqa: E402
from rltsc.controllers import FixedTimeController  # noqa: E402
from rltsc.dqn import DqnController  # noqa: E402
from rltsc.env import TrafficSignalEnv  # noqa: E402
from rltsc.policy import PpoController, SharedPolicy, legal_mask  # noqa: E402

PROFILE = "moderate"
SEED = 42
DURATION = 900.0
EVERY = 10.0
CONTROLLERS = {
    "fixed-time": ("Fixed-time plan", lambda: FixedTimeController()),
    "PPO": ("PPO", lambda: PpoController(ROOT / "checkpoints" / "ppo-moderate.pt")),
    "DQN": ("DQN", lambda: DqnController(ROOT / "checkpoints" / "dqn-moderate.pt")),
}


def network_geometry():
    root = ET.parse(NETWORK_FILE).getroot()
    nodes = {}
    for junction in root.findall("junction"):
        identifier = junction.get("id")
        if identifier.startswith(":"):
            continue
        nodes[identifier] = (float(junction.get("x")), float(junction.get("y")))
    edges = []
    for edge in root.findall("edge"):
        if edge.get("function") == "internal":
            continue
        for lane in edge.findall("lane"):
            points = [tuple(float(v) for v in pair.split(",")) for pair in lane.get("shape").split()]
            edges.append(points)
    junctions = sorted(
        identifier for identifier, junction in (
            (j.get("id"), j) for j in root.findall("junction") if not j.get("id").startswith(":")
        ) if junction.get("type") == "traffic_light"
    )
    return nodes, edges, junctions


def record(name: str, factory):
    shapes = lane_geometry()
    config = EnvConfig().with_overrides(profile=PROFILE, duration=DURATION, burn_in=0.0)
    controller = factory()
    frames = []
    with TrafficSignalEnv(config, workdir=ROOT / "runs") as env:
        observations, _ = env.reset(seed=SEED, profile=PROFILE)
        import traci

        next_capture = 0.0
        done = False
        while not done:
            if env.time >= next_capture - 1e-9:
                vehicles = [[round(x, 1), round(y, 1)] for x, y in vehicle_points(traci, shapes)]
                junctions = {}
                for agent in env.agents:
                    stage = env.current_stage(agent)
                    queue = sum(observations[agent][:4])
                    junctions[agent] = {"stage": -1 if stage is None else stage, "queue": round(queue, 2)}
                waiting = traci.lane.getWaitingTime
                total_wait = sum(waiting(lane) for lane in env._signal_lanes)
                vehicles_now = sum(traci.lane.getLastStepVehicleNumber(lane) for lane in env._signal_lanes)
                frames.append({
                    "t": int(env.time),
                    "vehicles": vehicles,
                    "junctions": junctions,
                    "wait": round(total_wait / max(1, vehicles_now), 1),
                    "queue": round(sum(j["queue"] for j in junctions.values()) / len(junctions), 2),
                })
                next_capture += EVERY
            observations, _, done, _ = env.step(controller.act(observations, env))
    print(f"{name}: {len(frames)} frames, waiting {frames[-1]['wait']} s/veh at the end")
    return frames


def decisions():
    """Integrated gradients on four decisions the PPO policy actually took."""
    from explain import integrated_gradients, load_policy, switch_probability

    policy = load_policy()
    features = None
    config = EnvConfig().with_overrides(profile=PROFILE, duration=620.0, burn_in=0.0)
    controller = PpoController(ROOT / "checkpoints" / "ppo-moderate.pt")
    rows = []
    with TrafficSignalEnv(config, workdir=ROOT / "runs") as env:
        features = env.observation_layout()
        observations, _ = env.reset(seed=SEED, profile=PROFILE)
        wanted = [110.0, 230.0, 350.0, 470.0]
        done = False
        while not done and wanted:
            if env.time >= wanted[0]:
                agent = env.agents[0]
                state = torch.tensor([observations[agent]], dtype=torch.float32)
                # the probability that matches the action is the one under the same legal mask
                mask = legal_mask(env, [agent])
                with torch.no_grad():
                    logits, _ = policy(state)
                    masked = SharedPolicy.masked_logits(logits, mask)
                    probability = float(torch.softmax(masked, dim=1)[0, 1])
                action = controller.act(observations, env)[agent]
                if action != 1:
                    observations, _, done, _ = env.step(controller.act(observations, env))
                    continue
                values = integrated_gradients(policy, state[0], action=1)
                ranked = sorted(
                    zip(features, values.tolist(), state[0].tolist()),
                    key=lambda item: abs(item[1]), reverse=True,
                )[:8]
                rows.append({
                    "label": f"{agent} at t = {env.time:.0f} s",
                    "agent": agent,
                    "time": int(env.time),
                    "stage": env.current_stage(agent),
                    "green": round(env.green_elapsed(agent), 0),
                    "probability": round(probability, 2),
                    "action": "switch" if action == 1 else "keep",
                    "queues": [round(v, 1) for v in observations[agent][:4]],
                    "rows": [[name, round(value, 4)] for name, value, _ in ranked],
                })
                wanted.pop(0)
            observations, _, done, _ = env.step(controller.act(observations, env))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    nodes, edges, junctions = network_geometry()
    data = {
        "meta": {
            "profile": PROFILE,
            "seed": SEED,
            "duration": int(DURATION),
            "every": int(EVERY),
            "junctions": junctions,
        },
        "network": {
            "nodes": {key: list(value) for key, value in nodes.items()},
            "edges": [[[round(x, 1), round(y, 1)] for x, y in polyline] for polyline in edges],
        },
        "controllers": {},
        "decisions": decisions(),
    }
    for name, (label, factory) in CONTROLLERS.items():
        data["controllers"][name] = {"label": label, "frames": record(name, factory)}

    (out / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    size = (out / "data.json").stat().st_size
    print(f"wrote {out / 'data.json'} ({size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
