# What the learned policy actually does

This page exists because a measurement changed the interpretation of the comparison, and the
numbers in [results-ppo.md](results-ppo.md) and [results-dqn.md](results-dqn.md) have to be read
together with it. The measurements themselves are correct. What they mean is not what they first
appeared to mean.

## The measurement

The trained PPO policy asks to switch in **every** decision sampled: across 500 real decisions taken
under moderate and heavy demand, the probability of switching stayed between 0.954 and 0.975, and the
preferred action was switch in 100% of them. The environment masks that request during the minimum
green and during a clearance, so the effective behaviour is: switch at the earliest legal moment,
every time.

That is the shortest cycle the safety rules allow: a 10 s minimum green, a 3 s clearance, so 13 s per
stage and a 52 s cycle.

## The test

If that reading is right, a hand-written controller with no learning at all, which simply asks to
switch every time, must reproduce the learned policy exactly. `MinimumCycleController` in
`rltsc/controllers.py` is three lines. Waiting time in seconds per vehicle (rows: `docs/results-data/seed42-44.json`,
which also holds seed 44, where the two are identical as well):

| Seed | Profile | PPO policy | Hand-written minimum cycle | |
| --- | --- | --- | --- | --- |
| 42 | low | 44.49 | 44.49 | identical |
| 42 | moderate | 47.95 | 47.95 | identical |
| 42 | heavy | 57.02 | 57.02 | identical |
| 42 | asymmetric | 53.95 | 53.95 | identical |
| 43 | low | 41.53 | 41.53 | identical |
| 43 | moderate | 47.35 | 47.35 | identical |
| 43 | heavy | 56.62 | 56.62 | identical |
| 43 | asymmetric | 68.63 | 68.63 | identical |

8 of 8 episodes are identical to the last decimal. The learned policy and the
three-line controller are the same controller.

## What it means

The gain the learned controllers show over the fixed-time plan, 29 to 37 seconds per vehicle on the
five-seed means, comes
from the **cycle length**, not from adapting to traffic. The fixed plan uses a 112 s cycle, which is
far too long for this demand; the learned policy uses the shortest cycle the rules permit, which is
close to what a traffic engineer would pick for light demand. That is a real improvement in the
measurements and a real finding, but it is not evidence that the policy has learned to respond to
traffic, and the report must not claim that it has.

It also explains the other results:

- the coordination ablation changed nothing, because a controller that ignores its observations has
  nothing to coordinate;
- the permutation importance of every observation entry is close to zero, because the decision is
  saturated and no input can move it;
- DQN landed in the same place from a different algorithm, which is what happens when the best
  available strategy is a corner of the action space rather than a subtle policy.

## Why it happened

The reward has no cost for switching, and the minimum green is 10 s, so a shorter cycle always
reduces waiting time in this setting. The agent found that corner of the action space and stayed
there. Nothing in the environment pushed it back towards a policy that looks at the queues.

## What to change before the report claims adaptation

1. Add a switching cost to the reward, or charge for lost time at every clearance, so a short cycle
   is no longer free.
2. Raise the minimum green to a realistic 15 to 20 s, which removes the degenerate corner entirely.
3. Compare against a short fixed cycle as well as the 112 s plan, so the comparison isolates
   adaptation from cycle length.

Until one of those is done, the honest statement about the learned controllers is: they match the
shortest legal cycle and beat a badly tuned fixed plan, and their behaviour is not state-dependent.

## Reproduce

```bash
python scripts/explain.py
python -m rltsc.run --controller min-cycle --profiles low,moderate,heavy,asymmetric --seed 42
```
