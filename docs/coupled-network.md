# The coupled network: what changes when a queue reaches the next junction

The main study runs on a 2 x 2 grid whose junctions are 400 m apart. At the demand levels used
there, a queue never reaches the junction behind it, so no agent can hurt another one and there is
nothing for coordination to fix. This study builds the same grid with the junctions 150 m apart,
gives each junction a different load, and charges each junction for the queue it pushes onto its own
outgoing links. Everything else is the same: four agents, the same four-stage signal program, the
same safety rules, PPO as the learning method, waiting time as the measurement.

![coupled comparison](coupled-comparison.png)

## What was built

| Piece | Change from the main study |
| --- | --- |
| Network | `net/build_network.py --spacing 150` writes `grid2x2-short.net.xml` and its signal programs: same topology, junctions 150 m apart, external legs 112.5 m |
| Demand | new profile `coupled`: 1900 veh/h spread unevenly across the eight entries (400, 400, 400, 200, 200, 100, 100, 100), with 75% of vehicles biased towards continuing straight instead of turning out at the first exit |
| Reward | an optional spillback term, one weight per junction, charging the queued vehicles on the links leaving that junction |
| Policies | the shared policy, and one policy per junction trained with different spillback weights (0, 0.5, 1, 2) |
| Measurement | waiting time per vehicle, mean queue, and the share of decision instants in which the four junctions were serving different stages |

The four per-junction checkpoints are genuinely different networks: the largest weight difference
between any two of them is 0.56 to 0.59, and each was trained for 110 episodes.

## Results

Three seeds, 900 s episodes, measured over the last 600 s. Source: `docs/results-data/coupled.json`
(18 episodes: 6 controllers x 3 seeds, with the per-instant divergence share for each).

| Controller | Waiting time (s/veh) | Per seed | Mean queue | Instants where the four junctions differed |
| --- | --- | --- | --- | --- |
| fixed-time plan, 112 s cycle | 85.86 | 74.48 / 88.44 / 94.67 | 1.31 | 0.0% |
| fixed, 12 s green | 57.13 | 50.27 / 55.52 / 65.59 | 0.85 | 0.0% |
| minimum cycle | 55.47 | 51.45 / 51.55 / 63.41 | 0.82 | 0.0% |
| queue-pressure rule | 144.46 | 138.89 / 134.49 / 159.99 | 2.32 | 87.9% |
| PPO, one shared policy | 55.47 | 51.45 / 51.55 / 63.41 | 0.82 | 0.0% |
| PPO, one policy per junction | 55.47 | 51.45 / 51.55 / 63.41 | 0.82 | 0.0% |

## Finding 1: a controller that ignores what it pushes downstream actively hurts here

The queue-pressure rule switches a junction to whichever of its approaches is busier. On the loose
grid it was already the weakest of the hand-written rules, 40 to 72 s per vehicle worse than the
short fixed plan on the two varying-demand profiles. On the coupled network it is catastrophic:
144.46 s per vehicle against 55.47 for the minimum cycle, 2.6 times worse, and its mean queue is
nearly three times as long.

The mechanism is visible in the number, not inferred: at 150 m a queue that a junction does not
clear reaches the junction behind it, and a rule that only looks at its own approaches has no way to
know it is blocking the neighbour. Every switch it makes to serve its own busier approach pushes the
problem upstream. This is the argument for coordination in one measurement, and it is the reason the
coupled network was worth building: on the loose grid the same rule was merely mediocre, and the
question of whether interaction matters could not be answered.

## Finding 2: the four agents agree under every controller compared here

Under the six controllers in the table above, on this network, in every seed, the four junctions
served different stages in **0.0%** of decision instants. Not a small number: zero, for the fixed
plans, the minimum cycle, the shared policy, and the four per-junction policies with different
reward weights.

That is not a bug in the environment or in the measurement. The four junctions run the same program,
the demand is heavy enough that every approach always has vehicles waiting, and the shortest legal
cycle serves every approach at the same rate everywhere. When the correct action is "switch as soon
as the minimum green allows" at all four junctions, four independent agents will take that action at
the same instants, whether they share one network or have four different ones. The per-junction
policies differ in their weights and agree in what they do.

Read together with the main study, the two results are one conclusion rather than two coincidences.
On the loose grid the PPO policy sat on the minimum cycle and the trace showed 0 of 120 decision
instants with differing stages; here the same agreement appears under six controllers and survives
giving each junction its own policy and its own reward. Symmetry in the program, not a defect in the
learning, is what produces identical behaviour.

**How far that reaches, measured.** Agreement is what these controllers do on this program; it is not
what four independent agents have to do. The same measure on the loose grid, with the same code and
the same 121 decision instants per episode, gives 0.0% for the fixed plan, the minimum cycle and the
shared PPO policy, and **100%** for the DQN policy in all five seeds (`docs/results-data/divergence-symmetric.json`,
written by `python scripts/evaluate_coupled.py --network grid2x2 --profile moderate --controllers
fixed,min-cycle,pressure,ppo,dqn --seeds 1,2,3,4,5`):
four junctions serving four different stages at every instant of every episode. That policy is also
the best controller on that grid at moderate demand, 41.47 ± 2.54 s per vehicle against PPO's 46.54 ±
1.72, so its independence costs nothing there. DQN has no checkpoint on this network, which is why it
is not in the table above; the divergence comparison is on the loose grid.

**Divergence is independence, not quality.** The pressure rule diverges in 62.5% of instants on the
loose grid and 87.9% here, and it is the worst controller on both. DQN diverges in 100% on the loose
grid and is the best there. What separates them is not how often the agents disagree but whether the
disagreement does anything: the pressure rule's switches push a queue into the junction behind it,
DQN's serve the approach that is actually loaded. The lockstep result is real, and it is a property
of this program and of these policies rather than a general law about multi-agent control.

## What this means for the multi-agent requirement

The brief asks for a demonstration of how the agents interact, cooperate, compete or make
independent decisions. What this study establishes, with numbers:

- the agents **can** interact: on a network where a queue reaches the next junction, one junction's
  decisions change another's state, and a rule that ignores this loses 89 s per vehicle;
- the agents **do** decide independently: four separate observations, four separate actions, and a
  controller (pressure) in which they demonstrably take different actions 88% of the time;
- the learned agents **converge**: given this program and this demand, independent decision-making
  and one shared policy produce the same behaviour, and neither beats a three-line minimum cycle.

That is a negative result about learning, and it is documented as one rather than dressed up. It is
also a positive result about the environment: the coupling experiment shows the condition under
which coordination would start to matter, and it is not the condition the main study runs in.

## Limits

- Three seeds here against five in the main study; the spread is large (the fixed plan ranges over
  20 s per vehicle across seeds), so the ranking of the three near-identical controllers is not
  settled and is not claimed.
- One coupling strength: 150 m. A shorter spacing, or higher demand, would make blocking more
  frequent and could change the picture.
- The spillback weights were tried as 0, 0.5, 1 and 2 per junction. That is one family of settings,
  not a search.
- The pressure rule was not retuned for the coupled network; it is the same rule as in the main
  study, which is the point of the comparison, but a rule designed with downstream queues in view
  would do better.

## Reproduce

```bash
python net/build_network.py --spacing 150 --suffix=-short
python -m rltsc.train --profile coupled --network grid2x2-short --spillback 0,0.5,1,2 \
    --episodes 110 --checkpoint checkpoints/ppo-coupled.pt
python -m rltsc.train --profile coupled --network grid2x2-short --spillback 0,0.5,1,2 --per-agent \
    --episodes 110 --checkpoint checkpoints/ppo-coupled.pt
python scripts/evaluate_coupled.py --seeds 1,2,3 --out docs/results-data/coupled.json
python scripts/plot_coupled.py
```
