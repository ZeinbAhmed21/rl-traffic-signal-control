# Evaluation method 1: paired multi-seed comparison

5 seeds per profile (1, 2, 3, 4, 5), four demand profiles, three
controllers. Every controller gets the same vehicles for a given seed, so the seeds are paired.
900 s simulated, measured over the last 600 s. Values are mean and standard deviation over the
5 seeds.

Source: `docs/results-data/multiseed.json` (60 episodes: 3 controllers x 4 profiles x 5 seeds, written by
`python scripts/evaluate_all.py --seeds 1,2,3,4,5 --controllers fixed,ppo,dqn --out docs/results-data/multiseed.json`).
Every table in method 1, including the paired differences below, is computed from those rows.

## Mean waiting time [s per vehicle]

| Profile | fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 75.7 ± 3.2 | 45.6 ± 3.9 | 38.7 ± 2.6 |
| moderate | 78.5 ± 3.6 | 46.5 ± 1.7 | 41.5 ± 2.5 |
| heavy | 91.9 ± 3.7 | 62.9 ± 6.0 | 58.5 ± 3.9 |
| asymmetric | 86.7 ± 2.1 | 57.0 ± 1.4 | 50.1 ± 1.0 |

## All four measurements

| Profile | Controller | Queue [veh/lane] | Throughput [veh/h] | Travel time [s] |
| --- | --- | --- | --- | --- |
| low | fixed-time | 0.29 ± 0.02 | 452 ± 23 | 176.1 ± 3.6 |
| low | PPO | 0.17 ± 0.02 | 468 ± 26 | 145.6 ± 6.0 |
| low | DQN | 0.15 ± 0.01 | 464 ± 15 | 138.8 ± 4.4 |
| moderate | fixed-time | 0.76 ± 0.06 | 1122 ± 93 | 181.7 ± 4.0 |
| moderate | PPO | 0.44 ± 0.04 | 1120 ± 45 | 149.2 ± 2.0 |
| moderate | DQN | 0.39 ± 0.02 | 1138 ± 81 | 144.5 ± 2.7 |
| heavy | fixed-time | 1.90 ± 0.09 | 2239 ± 125 | 200.0 ± 4.5 |
| heavy | PPO | 1.29 ± 0.10 | 2239 ± 95 | 170.2 ± 7.2 |
| heavy | DQN | 1.20 ± 0.08 | 2262 ± 114 | 165.6 ± 4.9 |
| asymmetric | fixed-time | 1.43 ± 0.11 | 1960 ± 76 | 193.7 ± 3.1 |
| asymmetric | PPO | 0.93 ± 0.07 | 1936 ± 93 | 162.8 ± 1.8 |
| asymmetric | DQN | 0.81 ± 0.07 | 1946 ± 73 | 155.9 ± 2.0 |

## Is PPO better than DQN, or are they level?

Both were trained for 110 episodes. The first version of this page compared a 100-episode DQN
against a 110-episode PPO and found them level; with the budgets matched, the comparison changes.

Paired difference in waiting time, PPO minus DQN, one pair per seed, with the paired t statistic
(5 pairs, |t| below 2.776 means the difference is not distinguishable from seed noise):

| Profile | mean difference [s] | sd | t | reading |
| --- | --- | --- | --- | --- |
| low | +6.9 | 2.3 | +6.71 | DQN better |
| moderate | +5.1 | 3.6 | +3.16 | DQN better |
| heavy | +4.4 | 4.8 | +2.07 | level within seed noise |
| asymmetric | +6.9 | 1.4 | +11.00 | DQN better |

## What this says

Every learned controller beats the fixed-time plan on every profile, and the gap is far larger than the
seed spread: the learned controllers sit 29 to 37 seconds per vehicle below the fixed plan on these
means, while their own standard deviation over five seeds is a few seconds.

At a matched budget DQN waits less than PPO on all four profiles, and the difference is larger than
the seed noise on three of them: 6.9 s per vehicle on low, 5.1 s on moderate, 6.9 s on asymmetric,
each with a paired t well above the 2.776 threshold. On heavy demand the difference is 4.4 s with
t = 2.07, which is inside the noise, so the honest reading is "DQN leads on three profiles and is
level on the fourth".

That is a change from the first version of this page, and the cause is the training budget, not the
evaluation: the earlier DQN had 100 episodes against PPO's 110, and on heavy demand it was also far
less stable across seeds (standard deviation 18.8 s, against 3.9 s at the matched budget). A tenth of
the budget was enough to make the two algorithms look equal.

![comparison](comparison.png)

---

# Evaluation method 2: coordination ablation

The same PPO algorithm and training recipe, but with the four neighbouring-queue entries of the
observation zeroed, so each junction sees only its own approaches. 95 training episodes against 110
for the full policy, evaluated on the same five seeds and the same demand as everything above. The 20 episodes are in
`docs/results-data/ablation.json`; its waiting times equal the PPO rows of `docs/results-data/multiseed.json` exactly.
The three checks in the table below are printed by `scripts/ablation_check.py`, which writes no data file.

## Result

The ablated policy reproduces the full policy's waiting time to the last decimal on all five seeds
and all four profiles. That looked like a wiring fault, so it was checked directly with
`scripts/ablation_check.py`:

| Check | Result |
| --- | --- |
| A. does the environment switch work? | neighbour entries non-zero in 80 of 81 sampled states when enabled, 0 of 81 when disabled |
| B. how much do those entries move the full policy's switch probability? | mean change 0.0004, largest 0.0030, decisions moved by more than 0.01: **0 of 240** |
| B. same for the ablated policy | mean change 0.0001, largest 0.0004, 0 of 240 |
| C. do the two independently trained policies agree? | **240 of 240 decisions identical** |

So it is not a wiring fault. The trained policy gives the neighbouring-queue entries essentially no
weight, and two independent training runs converge to the same purely local rule, which is why the
ablation changes nothing.

## What this says

On this grid, explicit coordination through neighbouring queues adds nothing measurable. Each junction
does as well by looking only at its own four approaches. That is a real result about this
environment, and the plausible reasons are worth stating: the four junctions are 400 m apart, so at
these demand levels queues rarely spill back across a junction; the junctions are identical and share
one policy, so the best local rule is the same everywhere; and the four stages already give each
approach a fair share of green, which leaves little for a neighbour's queue to improve.

The caveat to carry into the report: this shows coordination is not needed *here*, not that
coordination never helps. A grid with shorter links, heavier demand or asymmetric layouts could still
benefit, and that would need its own ablation.

Reproduce:

```bash
python -m rltsc.train --profile moderate --episodes 95 --no-neighbours --checkpoint checkpoints/ppo-no-neighbours.pt
python scripts/evaluate_all.py --seeds 1,2,3,4,5 --controllers ppo-ablation --out docs/results-data/ablation.json
python scripts/ablation_check.py
```
