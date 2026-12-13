# The four agents, decision by decision

Each junction is its own agent. Every 5 simulated seconds each of the four agents reads its
own observation vector, asks the same shared policy a question, and acts on its own answer.
Nothing in the loop forces them to agree: an agent can switch while its neighbour keeps
serving the same green, and the pressure rule below does exactly that.

Both traces come from the same episode settings as the report: `moderate` demand, seed
42, 900 s, plotted from 300 s so the demand is warm. Each run
records 480 individual decisions in the plotted window.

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

At t = 400 s under the trained policy, each agent was asked at the same moment and
answered for itself:

| agent | stage | green held (s) | queue N/E/S/W | neighbour queue | action |
|---|---|---|---|---|---|
| J00 | 2 | 12 | 0/0/0/0 | 0 | switch |
| J01 | 2 | 12 | 0/0/0/0 | 0 | switch |
| J10 | 2 | 12 | 0/0/0/0 | 0 | switch |
| J11 | 2 | 12 | 0/0/0/0 | 0 | switch |

## Every switch the trained policy made

First 12 of 160 switch decisions in the plotted window:

| t (s) | agent | stage | green held (s) | queue N/E/S/W | neighbour queue |
|---|---|---|---|---|---|
| 310 | J00 | 0 | 12 | 0/0/0/1 | 0 |
| 310 | J01 | 0 | 12 | 0/0/0/0 | 0 |
| 310 | J10 | 0 | 12 | 0/0/0/0 | 0 |
| 310 | J11 | 0 | 12 | 0/0/0/0 | 0 |
| 325 | J00 | 1 | 12 | 0/0/0/1 | 0 |
| 325 | J01 | 1 | 12 | 0/0/0/0 | 0 |
| 325 | J10 | 1 | 12 | 0/0/0/0 | 0 |
| 325 | J11 | 1 | 12 | 0/0/0/0 | 0 |
| 340 | J00 | 2 | 12 | 0/0/0/0 | 0 |
| 340 | J01 | 2 | 12 | 0/0/0/0 | 0 |
| 340 | J10 | 2 | 12 | 0/0/0/0 | 0 |
| 340 | J11 | 2 | 12 | 0/0/0/0 | 0 |

## What the traces actually show

Two things, and the second one is the uncomfortable one.

**The architecture is four independent decision-makers.** Each junction has its own
observation, its own legal actions, and its own action every 5 s. The pressure rule shows
what independent decisions look like when the state drives them: the four junctions
diverged in 75 of 120 decision instants, switching J00 2, J01 2, J10 3, J11 1 times
in the window.

**The learned policy collapses them into lockstep.** Under PPO the four agents were in
different stages in 0 of 120 decision instants, and each of the four
switched 40 times at the same instants. The cause is visible in the
table above: the queue on the served approaches is at or near zero when the switch happens,
so the decision does not depend on the traffic at all. Each agent simply holds its green
for the minimum and then switches, and because the grid is symmetric and the policy is
shared, all four do it together. Mean queue per junction over the window: J00 0.5, J01 0.4, J10 0.3, J11 0.2 vehicles,
against J00 1.0, J01 1.3, J10 0.7, J11 1.1 under the pressure rule.

This is the same finding as `what-the-policy-learned.md` and `explainability.md`, reached
from the other end: a three-line minimum-cycle controller reproduces the learned policy
exactly, and the trace shows why. The neighbour queues are in the observation and the
attribution puts almost no weight on them, so the information needed for coordination is
available and unused.

For the project this means the agents demonstrably interact with the environment and decide
independently in code, but the behaviour they learned is not coordination. The pressure rule
is the comparison that shows what a state-driven, non-identical set of decisions looks like
in the same grid.
