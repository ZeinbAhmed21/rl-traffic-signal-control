#!/usr/bin/env python3
"""A per-agent trace of what each junction's agent saw and decided, second by second.

Every junction is a separate agent with its own observation and its own action, and each
agent decides on its own every decision interval. This script runs one episode with the
trained PPO policy and one with the queue-pressure rule, records each agent's observation,
its probability of switching (where there is one) and the action it took, and writes
figures plus a table so a reader can follow four decision-makers through the same run.

    python scripts/decision_trace.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rltsc.config import EnvConfig  # noqa: E402
from rltsc.controllers import QueuePressureController  # noqa: E402
from rltsc.env import TrafficSignalEnv  # noqa: E402
from rltsc.policy import PpoController, SharedPolicy, legal_mask  # noqa: E402

CHECKPOINT = ROOT / "checkpoints" / "ppo-moderate.pt"
DOC = ROOT / "docs" / "decision-trace.md"
FIGURES = {
    "ppo": ROOT / "docs" / "decision-trace.png",
    "pressure": ROOT / "docs" / "decision-trace-pressure.png",
}

PROFILE = "moderate"
SEED = 42
DURATION = 900.0
WARM_UP = 300.0          # plotted window starts here, the same window the report measures
APPROACHES = ("north", "east", "south", "west")
STAGE_COLOURS = ("#2f6f9f", "#3f9e6a", "#b4762c", "#8a5fa8")


def run(kind: str):
    env = TrafficSignalEnv(
        EnvConfig().with_overrides(duration=DURATION, burn_in=0.0, profile=PROFILE),
        workdir=ROOT / "runs",
    )
    controller = PpoController(CHECKPOINT) if kind == "ppo" else QueuePressureController()
    observations, _ = env.reset(seed=SEED, profile=PROFILE)
    steps = []
    done = False
    while not done:
        agents = env.agents
        probabilities = {}
        if kind == "ppo":
            matrix = torch.tensor([observations[a] for a in agents], dtype=torch.float32)
            mask = legal_mask(env, agents)
            with torch.no_grad():
                logits, _ = controller.policy(matrix)
                probs = torch.softmax(SharedPolicy.masked_logits(logits, mask), dim=1)[:, 1]
            probabilities = {agent: float(probs[i]) for i, agent in enumerate(agents)}
        actions = controller.act(observations, env)
        steps.append({
            "time": env.time,
            "agents": {
                agent: {
                    "stage": env.current_stage(agent),
                    "green_elapsed": env.green_elapsed(agent),
                    "queue": {name: observations[agent][i] for i, name in enumerate(APPROACHES)},
                    "neighbour_queue": observations[agent][13],
                    "switch_probability": probabilities.get(agent),
                    "action": actions[agent],
                }
                for agent in agents
            },
        })
        observations, _, done, _ = env.step(actions)
    env.close()
    return steps


def plot(steps, agents, kind: str):
    times = [step["time"] for step in steps]
    has_probability = kind == "ppo"
    heights = [1.5, 1.15, 1.15] if has_probability else [1.5, 1.15]
    figure, axes = plt.subplots(
        len(heights), 1, figsize=(11.0, 8.6 if has_probability else 7.2), sharex=True,
        gridspec_kw={"height_ratios": heights},
    )
    stage_axis, queue_axis = axes[0], axes[-1]

    for row, agent in enumerate(agents):
        start, stage = None, None
        for index, step in enumerate(steps):
            current = step["agents"][agent]["stage"]
            if current != stage:
                if stage is not None:
                    stage_axis.barh(row, times[index] - start, left=start, height=0.56,
                                    color=STAGE_COLOURS[stage], edgecolor="none")
                start, stage = times[index], current
        stage_axis.barh(row, times[-1] - start, left=start, height=0.56,
                        color=STAGE_COLOURS[stage], edgecolor="none")
        switches = [step["time"] for step in steps if step["agents"][agent]["action"] == 1]
        stage_axis.plot(switches, [row] * len(switches), "|", color="#111111",
                        markersize=9, markeredgewidth=1.1)
    stage_axis.set_yticks(range(len(agents)))
    stage_axis.set_yticklabels(agents)
    stage_axis.set_ylim(-0.7, len(agents) - 0.3)
    stage_axis.invert_yaxis()
    label = "the trained PPO policy" if has_probability else "the queue-pressure rule"
    stage_axis.set_title(f"Which green stage each agent served under {label} (ticks: the agent chose to switch)",
                         loc="left", fontsize=10)
    stage_axis.legend(
        handles=[Patch(color=STAGE_COLOURS[i], label=f"stage {i}") for i in range(4)]
        + [Patch(color="#cccccc", label="yellow clearance")],
        ncol=5, loc="lower right", fontsize=8, frameon=False,
    )

    if has_probability:
        prob_axis = axes[1]
        for index, agent in enumerate(agents):
            prob_axis.plot(times, [step["agents"][agent]["switch_probability"] for step in steps],
                           color=STAGE_COLOURS[index], linewidth=1.2, label=agent)
        prob_axis.set_ylabel("P(switch)")
        prob_axis.set_ylim(-0.03, 1.03)
        prob_axis.set_title("The same policy asked four questions at once, one per junction",
                            loc="left", fontsize=10)
        prob_axis.legend(ncol=4, fontsize=8, frameon=False, loc="upper right")

    for index, agent in enumerate(agents):
        queue_axis.plot(times, [sum(step["agents"][agent]["queue"].values()) for step in steps],
                        color=STAGE_COLOURS[index], linewidth=1.1, label=agent)
    queue_axis.set_ylabel("queued vehicles")
    queue_axis.set_xlabel("simulation time (s)")
    queue_axis.set_title("Vehicles waiting at each junction's four approaches", loc="left", fontsize=10)
    queue_axis.legend(ncol=4, fontsize=8, frameon=False, loc="upper right")

    for axis in axes:
        axis.set_xlim(WARM_UP, times[-1])
        axis.grid(alpha=0.18, linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(FIGURES[kind], dpi=150)
    plt.close(figure)


def summary(steps, agents):
    window = [step for step in steps if step["time"] >= WARM_UP]
    switches = {agent: sum(1 for step in window if step["agents"][agent]["action"] == 1) for agent in agents}
    divergent = sum(1 for step in window if len({step["agents"][a]["stage"] for a in agents}) > 1)
    queues = {
        agent: [sum(step["agents"][agent]["queue"].values()) for step in window] for agent in agents
    }
    mean_queue = {agent: sum(values) / len(values) for agent, values in queues.items()}
    return window, switches, divergent, mean_queue


def switch_table(steps, agents, limit=12):
    rows = []
    for step in steps:
        for agent in agents:
            entry = step["agents"][agent]
            if entry["action"] == 1:
                rows.append((step["time"], agent, entry))
    header = ("t (s)", "agent", "stage", "green held (s)", "queue N/E/S/W", "neighbour queue")
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for time, agent, entry in rows[:limit]:
        queues = "/".join(f"{entry['queue'][name]:.0f}" for name in APPROACHES)
        lines.append(f"| {time:.0f} | {agent} | {entry['stage']} | {entry['green_elapsed']:.0f} | "
                     f"{queues} | {entry['neighbour_queue']:.0f} |")
    return rows, "\n".join(lines)


def instant_table(steps, agents, at=400.0):
    step = min(steps, key=lambda item: abs(item["time"] - at))
    lines = ["| agent | stage | green held (s) | queue N/E/S/W | neighbour queue | action |",
             "|---|---|---|---|---|---|"]
    for agent in agents:
        entry = step["agents"][agent]
        queues = "/".join(f"{entry['queue'][name]:.0f}" for name in APPROACHES)
        action = "switch" if entry["action"] == 1 else "keep"
        lines.append(f"| {agent} | {entry['stage']} | {entry['green_elapsed']:.0f} | {queues} | "
                     f"{entry['neighbour_queue']:.0f} | {action} |")
    return step["time"], "\n".join(lines)


def main():
    ppo_steps = run("ppo")
    agents = list(ppo_steps[0]["agents"])
    pressure_steps = run("pressure")
    for kind, steps in (("ppo", ppo_steps), ("pressure", pressure_steps)):
        plot(steps, agents, kind)

    ppo_window, ppo_switches, ppo_divergent, ppo_queue = summary(ppo_steps, agents)
    pr_window, pr_switches, pr_divergent, pr_queue = summary(pressure_steps, agents)
    switches, switch_table_text = switch_table(ppo_window, agents)
    at, instant_text = instant_table(ppo_window, agents)

    DOC.write_text(
        f"""# The four agents, decision by decision

Each junction is its own agent. Every 5 simulated seconds each of the four agents reads its
own observation vector, asks the same shared policy a question, and acts on its own answer.
Nothing in the loop forces them to agree: an agent can switch while its neighbour keeps
serving the same green, and the pressure rule below does exactly that.

Both traces come from the same episode settings as the report: `{PROFILE}` demand, seed
{SEED}, {DURATION:.0f} s, plotted from {WARM_UP:.0f} s so the demand is warm. Each run
records {len(ppo_window) * len(agents)} individual decisions in the plotted window.

## The trained policy

![decision trace](decision-trace.png)

Top panel: the green stage each agent served, with a short grey gap for every yellow
clearance, and a black tick wherever that agent chose to switch rather than keep. Middle
panel: the policy's own probability of switching, asked separately for each junction at
each decision. The four probability curves sit exactly on top of each other, which is why
one colour is visible: at every decision instant the four agents held the same stage for the
same length of time and read the same queues, so the policy answered identically four times.
Bottom panel: vehicles queued at that junction's four approaches.

## The queue-pressure rule, same episode, same seed

![decision trace under the pressure rule](decision-trace-pressure.png)

This is the rule from `evaluation-comparison.md`: switch when the approaches that are
currently red are busier than the ones being served. It reads the same observation vector
and decides per junction with no shared policy.

## One decision instant, all four agents

At t = {at:.0f} s under the trained policy, each agent was asked at the same moment and
answered for itself:

{instant_text}

## Every switch the trained policy made

First {len(switches[:12])} of {len(switches)} switch decisions in the plotted window:

{switch_table_text}

## What the traces actually show

Two things, and the second one is the uncomfortable one.

**The architecture is four independent decision-makers.** Each junction has its own
observation, its own legal actions, and its own action every 5 s. The pressure rule shows
what independent decisions look like when the state drives them: the four junctions
diverged in {pr_divergent} of {len(pr_window)} decision instants, switching {", ".join(f"{a} {c}" for a, c in pr_switches.items())} times
in the window.

**The learned policy collapses them into lockstep.** Under PPO the four agents were in
different stages in {ppo_divergent} of {len(ppo_window)} decision instants, and each of the four
switched {ppo_switches['J00']} times at the same instants. The cause is visible in the
table above: the queue on the served approaches is at or near zero when the switch happens,
so the decision does not depend on the traffic at all. Each agent simply holds its green
for the minimum and then switches, and because the grid is symmetric and the policy is
shared, all four do it together. Mean queue per junction over the window: {", ".join(f"{a} {v:.1f}" for a, v in ppo_queue.items())} vehicles,
against {", ".join(f"{a} {v:.1f}" for a, v in pr_queue.items())} under the pressure rule.

This is the same finding as `what-the-policy-learned.md` and `explainability.md`, reached
from the other end: a three-line minimum-cycle controller reproduces the learned policy
exactly, and the trace shows why. The neighbour queues are in the observation and the
attribution puts almost no weight on them, so the information needed for coordination is
available and unused.

For the project this means the agents demonstrably interact with the environment and decide
independently in code, but the behaviour they learned is not coordination. The pressure rule
is the comparison that shows what a state-driven, non-identical set of decisions looks like
in the same grid.
""",
        encoding="utf-8",
    )
    print(f"ppo: {len(ppo_window)} steps, divergent {ppo_divergent}, switches {ppo_switches}")
    print(f"pressure: {len(pr_window)} steps, divergent {pr_divergent}, switches {pr_switches}")


if __name__ == "__main__":
    main()
