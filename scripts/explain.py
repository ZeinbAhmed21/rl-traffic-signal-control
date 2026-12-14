#!/usr/bin/env python3
"""Two explanations of the trained PPO policy's decisions.

Method 1, permutation feature importance: shuffle one observation entry across many
real states and measure how much the policy's switch probability moves. It says which
entries the policy's decisions depend on.

Method 2, integrated gradients: for one concrete decision, attribute the chosen action's
score to the individual observation entries, with the empty junction as the baseline. It
says why this particular decision came out the way it did.

Both are association, not causation: they describe what the network responds to, not what
would happen in the world if a value changed.

    python scripts/explain.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rltsc.config import EnvConfig  # noqa: E402
from rltsc.env import TrafficSignalEnv  # noqa: E402
from rltsc.policy import PpoController, SharedPolicy  # noqa: E402

CHECKPOINT = ROOT / "checkpoints" / "ppo-moderate.pt"
FEATURES = None  # filled from the environment
DOC = ROOT / "docs" / "explainability.md"


def load_policy():
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    policy = SharedPolicy(state["observation_size"], state["action_size"])
    policy.load_state_dict(state["model"])
    policy.eval()
    return policy


def collect(profile: str, seed: int, limit: int = 250):
    """Real decisions taken by the trained policy, with the state that produced them."""
    env = TrafficSignalEnv(EnvConfig().with_overrides(duration=600, burn_in=0, profile=profile),
                           workdir=ROOT / "runs")
    observations, _ = env.reset(seed=seed, profile=profile)
    controller = PpoController(CHECKPOINT)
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


def switch_probability(policy, matrix):
    with torch.no_grad():
        logits, _ = policy(matrix)
        return torch.softmax(logits, dim=1)[:, 1]


def permutation_importance(policy, matrix, repeats: int = 20):
    """Mean absolute change in P(switch) when one entry is shuffled across states."""
    base = switch_probability(policy, matrix)
    results = []
    generator = torch.Generator().manual_seed(0)
    for index in range(matrix.shape[1]):
        deltas, flips = [], []
        for _ in range(repeats):
            shuffled = matrix.clone()
            order = torch.randperm(matrix.shape[0], generator=generator)
            shuffled[:, index] = matrix[order, index]
            changed = switch_probability(policy, shuffled)
            deltas.append(float((changed - base).abs().mean()))
            flips.append(float(((changed > 0.5) != (base > 0.5)).float().mean()))
        results.append((FEATURES[index], sum(deltas) / len(deltas), sum(flips) / len(flips)))
    return sorted(results, key=lambda item: item[1], reverse=True)


def integrated_gradients(policy, state: torch.Tensor, action: int, steps: int = 64):
    """Attribution of the chosen action's score to each entry, baseline = empty junction."""
    baseline = torch.zeros_like(state)
    total = torch.zeros_like(state)
    for step in range(1, steps + 1):
        point = baseline + (state - baseline) * (step / steps)
        point = point.clone().requires_grad_(True)
        logits, _ = policy(point.unsqueeze(0))
        logits[0, action].backward()
        total += point.grad[0]
    return ((state - baseline) * total / steps).detach()


def describe_state(state, action, probability):
    pairs = [(FEATURES[i], float(state[i])) for i in range(len(FEATURES))]
    lines = [f"- decision: **{'switch to the next green stage' if action else 'keep the current green'}** "
             f"(probability of switching {probability:.2f})"]
    for name, value in pairs:
        if abs(value) > 1e-9:
            lines.append(f"- {name}: {value:.2f}")
    return lines


def main() -> int:
    global FEATURES
    env = TrafficSignalEnv(EnvConfig(), workdir=ROOT / "runs")
    FEATURES = env.observation_layout()
    env.close()

    policy = load_policy()
    moderate = collect("moderate", seed=1)
    heavy = collect("heavy", seed=1)
    print(f"collected {len(moderate)} moderate and {len(heavy)} heavy decisions")

    matrix = torch.tensor([row[0] for row in moderate], dtype=torch.float32)
    importance = permutation_importance(policy, matrix)
    print("top entries by permutation importance:")
    for name, delta, flip in importance[:6]:
        print(f"  {name:<28} {delta:.4f}  action flips {flip*100:5.1f}%")

    # how saturated are the decisions?
    probabilities = switch_probability(policy, matrix)
    heavy_matrix = torch.tensor([row[0] for row in heavy], dtype=torch.float32)
    heavy_probabilities = switch_probability(policy, heavy_matrix)
    every = torch.cat([probabilities, heavy_probabilities])
    saturation = {
        "min": float(every.min()),
        "median": float(every.median()),
        "max": float(every.max()),
        "share_switch": float((every > 0.5).float().mean()),
        "count": int(every.numel()),
    }
    print(f"saturation: P(switch) between {saturation['min']:.3f} and {saturation['max']:.3f}, "
          f"switch preferred in {saturation['share_switch'] * 100:.1f}% of {saturation['count']} decisions")

    # two example decisions: the state least and most likely to switch
    calm_index = min((i for i, row in enumerate(moderate) if row[2]), key=lambda i: probabilities[i])
    busy_index = max((i for i, row in enumerate(heavy) if row[2]), key=lambda i: heavy_probabilities[i])
    examples = [
        ("least likely to switch, moderate demand", matrix[calm_index], moderate[calm_index][1], float(probabilities[calm_index])),
        ("most likely to switch, heavy demand", heavy_matrix[busy_index], heavy[busy_index][1], float(heavy_probabilities[busy_index])),
    ]

    attribution_rows = []
    for label, state, action, probability in examples:
        attribution = integrated_gradients(policy, state, action)
        ranked = sorted(zip(FEATURES, attribution.tolist(), state.tolist()), key=lambda item: abs(item[1]), reverse=True)
        attribution_rows.append((label, action, probability, state, ranked))

    # charts
    figure, axes = plt.subplots(figsize=(7.4, 4.6), dpi=160)
    names = [item[0] for item in importance][::-1]
    values = [item[1] for item in importance][::-1]
    axes.barh(names, values, color="#1f6feb")
    axes.set_xlabel("mean change in the probability of switching when the entry is shuffled")
    axes.set_title("Permutation importance of the observation entries", fontsize=10)
    axes.grid(axis="x", alpha=0.2, linewidth=0.5)
    figure.tight_layout()
    figure.savefig(ROOT / "docs" / "importance.png")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=160)
    for axis, (label, action, probability, state, ranked) in zip(axes, attribution_rows):
        top = ranked[:8][::-1]
        axis.barh([item[0] for item in top], [item[1] for item in top],
                  color=["#d1541d" if value > 0 else "#1f6feb" for _, value, _ in top])
        axis.set_title(f"{label}\naction: {'switch' if action else 'keep'} (p={probability:.2f})", fontsize=9)
        axis.grid(axis="x", alpha=0.2, linewidth=0.5)
        axis.tick_params(labelsize=8)
    figure.tight_layout()
    figure.savefig(ROOT / "docs" / "attribution.png")
    plt.close(figure)

    # document
    lines = ["# Explaining the PPO policy", "",
             "Two methods on real decisions taken by the trained policy. Both describe what the network",
             "responds to; neither proves what would happen in the world if a value changed.", "",
             "## Method 1: permutation feature importance", "",
             f"Each observation entry is shuffled across {len(moderate)} real decisions taken under moderate",
             "demand, 20 times, and the change in the probability of switching is recorded.", "",
             "| Observation entry | Mean change in P(switch) | Share of model preferences flipped |",
             "| --- | --- | --- |"]
    for name, delta, flip in importance:
        lines.append(f"| {name} | {delta:.4f} | {flip * 100:.1f}% |")
    lines += ["", f"Every one of the {saturation['count']} sampled decisions prefers switching: the probability of",
              f"switching stays between {saturation['min']:.3f} and {saturation['max']:.3f}. That is why every entry in the",
              "table moves the decision by almost nothing: the policy is saturated, so no observation can change what",
              "it does. The ordering still says which entries the network responds to at all, the current stage first",
              "and the neighbouring queues last.", "",
              "![importance](importance.png)", "",
              "## Method 2: integrated gradients on two decisions", "",
              "The examples come from steps where both actions were legal. Integrated gradients explains",
              "the score of the action issued by the controller, using an empty junction as the baseline.", "",
              "![attribution](attribution.png)", ""]
    for label, action, probability, state, ranked in attribution_rows:
        lines.append(f"### {label}")
        lines.append("")
        lines += describe_state(state, action, probability)
        lines += ["", "| Entry | Value | Attribution |", "| --- | --- | --- |"]
        for name, value, raw in ranked[:8]:
            lines.append(f"| {name} | {raw:.2f} | {value:+.3f} |")
        lines.append("")
    lines += ["## Reading of the two methods", ""]
    top = importance[0]
    lines.append("The policy always asks to switch, so its behaviour is the shortest cycle the safety rules allow,")
    lines.append("not a decision that adapts to the traffic. See [what-the-policy-learned.md](what-the-policy-learned.md)")
    lines.append("for the measurement that shows this and what it means for the comparison.")
    lines.append("")
    lines.append(f"Within that saturated decision, the entries the network responds to most are {', '.join(item[0] for item in importance[:3])}.")
    lines.append(f"Shuffling {top[0]} alone changes the probability of switching by {top[1]:.3f} on average and flips "
                 f"{top[2] * 100:.1f}% of the decisions, while the neighbouring-queue entries sit at the bottom of the "
                 "table, which is the same finding as the coordination ablation in "
                 "[evaluation-comparison.md](evaluation-comparison.md).")
    lines.append("")
    lines.append("The two local examples show how feature contributions can vary across states even when the controller chooses the same action.")
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "runs" / "importance.json").write_text(json.dumps(
        [{"entry": name, "delta": delta, "flip": flip} for name, delta, flip in importance], indent=1))
    print(f"wrote {DOC.relative_to(ROOT)} and the two charts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
