# Second attempt: a realistic minimum green and a switching cost

The first learned policies turned out to be the shortest legal cycle, not adaptive controllers
([what-the-policy-learned.md](what-the-policy-learned.md)). This is the attempt to make the policy
state dependent, and its result.

## What changed

- minimum green raised from 10 s to 18 s, a realistic value for a junction of this size;
- a switching cost added to the reward, so a switch has to earn itself: 0.3 in one run and 1.5 in
  another, against a waiting term that typically sits between 0.1 and 0.3;
- two fixed baselines under the same rules: the old 25 s green plan (112 s cycle) and the shortest
  legal cycle (18 s green, 84 s cycle), which is what a degenerate policy would do.

PPO was retrained from scratch for 110 episodes on the moderate profile for each switch cost.

## Waiting time, s per vehicle, seed 42

These four columns are single-seed output of `python -m rltsc.run` (see Reproduce) and of the saturation
check. They are not committed as rows in `docs/results-data/`: `evaluate_all.py` has no entry for the two
second-attempt checkpoints, so this table has no data file behind it.

| Profile | fixed-long | fixed-short | PPO cost 0.3 | PPO cost 1.5 |
| --- | --- | --- | --- | --- |
| low | 82.49 | 67.53 | 67.53 | 67.53 |
| moderate | 76.34 | 62.34 | 62.34 | 62.34 |
| heavy | 95.51 | 83.82 | 83.82 | 83.82 |
| asymmetric | 81.51 | 69.29 | 69.29 | 69.29 |

## Result

Both retrained policies are the minimum-cycle controller again. Their numbers equal the fixed-short
column to the last decimal on every profile, and the saturation check shows why:

| Policy | P(switch) across 640 decisions | switch preferred |
| --- | --- | --- |
| PPO, switch cost 0.3 | min 0.879, median 0.985, max 0.986 | 100% |
| PPO, switch cost 1.5 | 0.892 to 0.893 | 100% |

At the higher cost the network's output is not merely saturated, it is constant: the same switch
probability in every state, which means it stopped reading the observations at all.

## What this says

Raising the minimum green and pricing the switch did not produce judgement, and the honest reading is
the one the evidence supports: **in this environment the shortest legal cycle is close to the best
available policy, so there is very little state-dependent advantage to find.** Two signals support
that rather than contradicting it:

- the fixed-short plan alone recovers most of the gap to the learned controllers (76.34 to 62.34 s at
  moderate demand), so most of the original gain was cycle length;
- three different learning runs, with three different reward settings, all arrived at the same corner
  of the action space instead of at a subtle policy.

The report should therefore not claim adaptive control on this grid. What it can claim, and defend:
the learned controllers match the best fixed plan for this demand, the comparison isolates why, and
the environment as configured rewards short cycles more than it rewards judgement.

## What would actually test adaptation

The environment has to contain something to adapt to. Any of these would do it, none is done here:

- demand that changes over time within an episode, so the right cycle length is not constant;
- a strongly asymmetric layout where one approach saturates while another is empty;
- shorter links, so queues spill back across junctions and coordination starts to matter;
- a reward that charges for lost time at every clearance explicitly, rather than through a constant
  per-switch cost.

## Reproduce

```bash
python -m rltsc.train --profile moderate --episodes 110 --min-green 18 --switch-cost 0.3 --checkpoint checkpoints/ppo-v2.pt
python -m rltsc.train --profile moderate --episodes 110 --min-green 18 --switch-cost 1.5 --checkpoint checkpoints/ppo-v2-cost1p5.pt
python scripts/saturation_check.py --checkpoint checkpoints/ppo-v2.pt --min-green 18
python -m rltsc.run --controller min-cycle --min-green 18 --profiles low,moderate,heavy,asymmetric --seed 42
```
