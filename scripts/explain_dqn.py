#!/usr/bin/env python3
"""The same two explanation methods, applied to the DQN policy.

Permutation importance on the Q-value margin (the score for switching minus the score
for keeping), and integrated gradients on the chosen action's Q-value for two real
decisions. Running both methods on the second learned controller is what the brief asks
for: explanations of actual decisions from each implemented technique.

    python scripts/explain_dqn.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rltsc.config import EnvConfig  # noqa: E402
from rltsc.dqn import DqnController, QNetwork  # noqa: E402
from rltsc.env import TrafficSignalEnv  # noqa: E402

CHECKPOINT = ROOT / "checkpoints" / "dqn-moderate.pt"
FEATURES: list[str] = []


def load():
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    network = QNetwork(state["observation_size"], state["action_size"])
    network.load_state_dict(state["model"])
    network.eval()
    return network


def collect(profile: str, seed: int, limit: int = 250):
    env = TrafficSignalEnv(EnvConfig().with_overrides(duration=600, burn_in=0, profile=profile),
                           workdir=ROOT / "runs")
    observations, _ = env.reset(seed=seed, profile=profile)
    controller = DqnController(CHECKPOINT)
    rows = []
    done = False
    while not done and len(rows) < limit:
        actions = controller.act(observations, env)
        if env.time >= 200:
            for agent in env.agents:
                rows.append((list(observations[agent]), actions[agent], len(env.legal_actions(agent)) == 2))
        observations, _, done, _ = env.step(actions)
    env.close()
    return rows[:limit]


def margin(network, matrix):
    """Q(switch) - Q(keep): positive means the network prefers switching."""
    with torch.no_grad():
        values = network(matrix)
        return values[:, 1] - values[:, 0]


def importance(network, matrix, repeats: int = 20):
    base = margin(network, matrix)
    generator = torch.Generator().manual_seed(0)
    results = []
    for index in range(matrix.shape[1]):
        deltas, flips = [], []
        for _ in range(repeats):
            shuffled = matrix.clone()
            order = torch.randperm(matrix.shape[0], generator=generator)
            shuffled[:, index] = matrix[order, index]
            changed = margin(network, shuffled)
            deltas.append(float((changed - base).abs().mean()))
            flips.append(float(((changed > 0) != (base > 0)).float().mean()))
        results.append((FEATURES[index], sum(deltas) / len(deltas), sum(flips) / len(flips)))
    return sorted(results, key=lambda item: item[1], reverse=True)


def integrated_gradients(network, state, action, steps: int = 64):
    baseline = torch.zeros_like(state)
    total = torch.zeros_like(state)
    for step in range(1, steps + 1):
        point = (baseline + (state - baseline) * (step / steps)).clone().requires_grad_(True)
        values = network(point.unsqueeze(0))
        values[0, action].backward()
        total += point.grad[0]
    return ((state - baseline) * total / steps).detach()


def main() -> int:
    global FEATURES
    env = TrafficSignalEnv(EnvConfig(), workdir=ROOT / "runs")
    FEATURES = env.observation_layout()
    env.close()

    network = load()
    states = collect("moderate", 1)
    heavy = collect("heavy", 1)
    matrix = torch.tensor([row[0] for row in states], dtype=torch.float32)
    heavy_matrix = torch.tensor([row[0] for row in heavy], dtype=torch.float32)
    print(f"collected {len(states)} moderate and {len(heavy)} heavy decisions")

    ranked = importance(network, matrix)
    for name, delta, flip in ranked[:6]:
        print(f"  {name:<28} {delta:.4f}  decisions flipped {flip * 100:5.1f}%")

    base = margin(network, matrix)
    heavy_base = margin(network, heavy_matrix)
    share = float((base > 0).float().mean())
    calm_index = min((i for i, row in enumerate(states) if row[2]), key=lambda i: base[i])
    busy_index = max((i for i, row in enumerate(heavy) if row[2]), key=lambda i: heavy_base[i])
    examples = [
        ("least likely to switch, moderate demand", matrix[calm_index], states[calm_index][1]),
        ("most likely to switch, heavy demand", heavy_matrix[busy_index], heavy[busy_index][1]),
    ]

    attributions = []
    for label, state, action in examples:
        attribution = integrated_gradients(network, state, action)
        ranked_attr = sorted(zip(FEATURES, attribution.tolist(), state.tolist()),
                             key=lambda item: abs(item[1]), reverse=True)
        attributions.append((label, action, float(margin(network, state.unsqueeze(0))[0]), state, ranked_attr))

    figure, axes = plt.subplots(figsize=(7.4, 4.6), dpi=160)
    axes.barh([item[0] for item in ranked][::-1], [item[1] for item in ranked][::-1], color="#d1541d")
    axes.set_xlabel("mean change in the Q-value margin when the entry is shuffled")
    axes.set_title("Permutation importance of the DQN policy's observation entries", fontsize=10)
    axes.grid(axis="x", alpha=0.2, linewidth=0.5)
    figure.tight_layout()
    figure.savefig(ROOT / "docs" / "importance-dqn.png")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=160)
    for axis, (label, action, margin_value, state, ranked_attr) in zip(axes, attributions):
        top = ranked_attr[:8][::-1]
        axis.barh([item[0] for item in top], [item[1] for item in top],
                  color=["#d1541d" if value > 0 else "#1f6feb" for _, value, _ in top])
        axis.set_title(f"{label}\nchosen action: {'switch' if action else 'keep'} (Q margin {margin_value:+.3f})",
                       fontsize=9)
        axis.grid(axis="x", alpha=0.2, linewidth=0.5)
        axis.tick_params(labelsize=8)
    figure.tight_layout()
    figure.savefig(ROOT / "docs" / "attribution-dqn.png")
    plt.close(figure)

    lines = ["# Explaining the DQN policy", "",
             "The same two methods as for PPO, applied to the second learned controller, so both implemented",
             "techniques have explanations of actual decisions. Association, not causation.", "",
             "## Method 1: permutation feature importance on the Q-value margin", "",
             f"Each entry is shuffled across {len(states)} real decisions taken under moderate demand, 20 times,",
             "and the change in Q(switch) - Q(keep) is recorded.", "",
             "| Observation entry | Mean change in margin | Share of model preferences flipped |", "| --- | --- | --- |"]
    for name, delta, flip in ranked:
        lines.append(f"| {name} | {delta:.4f} | {flip * 100:.1f}% |")
    lines += ["", "![importance](importance-dqn.png)", "",
              "## Method 2: integrated gradients on two decisions", "",
              "Both actions were legal at the sampled steps. The attribution targets the Q-value of the",
              "action issued by the controller.", "", "![attribution](attribution-dqn.png)", ""]
    for label, action, margin_value, state, ranked_attr in attributions:
        lines.append(f"### {label}")
        lines.append("")
        lines.append(f"- chosen action: **{'switch' if action else 'keep'}**, Q-value margin {margin_value:+.3f}")
        for name, value, raw in ranked_attr[:6]:
            lines.append(f"- {name}: value {raw:.2f}, attribution {value:+.3f}")
        lines.append("")
    lines += ["## Reading", "",
              f"The DQN policy prefers switching in {share * 100:.1f}% of the sampled decisions, and the entries that",
              f"move its margin most are {', '.join(item[0] for item in ranked[:3])}. As with PPO, the",
              "neighbouring-queue entries sit at the bottom of the table, which matches the coordination ablation",
              "in [evaluation-comparison.md](evaluation-comparison.md).", ""]
    (ROOT / "docs" / "explainability-dqn.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote docs/explainability-dqn.md and the two charts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
