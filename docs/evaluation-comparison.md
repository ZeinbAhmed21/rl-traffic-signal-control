# Evaluation method 1: paired multi-seed comparison

5 seeds per profile (1, 2, 3, 4, 5), four demand profiles, three
controllers. Every controller gets the same vehicles for a given seed, so the seeds are paired.
900 s simulated, measured over the last 600 s. Values are mean and standard deviation over the
5 seeds.

## Mean waiting time [s per vehicle]

| Profile | fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 75.7 ± 3.2 | 45.6 ± 3.9 | 43.6 ± 1.7 |
| moderate | 78.5 ± 3.6 | 46.5 ± 1.7 | 44.6 ± 2.4 |
| heavy | 91.9 ± 3.7 | 62.9 ± 6.0 | 66.9 ± 18.8 |
| asymmetric | 86.7 ± 2.1 | 57.0 ± 1.4 | 52.0 ± 2.9 |

## All four measurements

| Profile | Controller | Queue [veh/lane] | Throughput [veh/h] | Travel time [s] |
| --- | --- | --- | --- | --- |
| low | fixed-time | 0.29 ± 0.02 | 452 ± 23 | 176.1 ± 3.6 |
| low | PPO | 0.17 ± 0.02 | 468 ± 26 | 145.6 ± 6.0 |
| low | DQN | 0.17 ± 0.01 | 452 ± 20 | 143.5 ± 4.1 |
| moderate | fixed-time | 0.76 ± 0.06 | 1122 ± 93 | 181.7 ± 4.0 |
| moderate | PPO | 0.44 ± 0.04 | 1120 ± 45 | 149.2 ± 2.0 |
| moderate | DQN | 0.43 ± 0.03 | 1130 ± 66 | 147.3 ± 2.5 |
| heavy | fixed-time | 1.90 ± 0.09 | 2239 ± 125 | 200.0 ± 4.5 |
| heavy | PPO | 1.29 ± 0.10 | 2239 ± 95 | 170.2 ± 7.2 |
| heavy | DQN | 1.41 ± 0.41 | 2213 ± 53 | 174.7 ± 20.4 |
| asymmetric | fixed-time | 1.43 ± 0.11 | 1960 ± 76 | 193.7 ± 3.1 |
| asymmetric | PPO | 0.93 ± 0.07 | 1936 ± 93 | 162.8 ± 1.8 |
| asymmetric | DQN | 0.86 ± 0.11 | 1920 ± 67 | 157.4 ± 3.3 |

## Is PPO better than DQN, or are they level?

Paired difference in waiting time, PPO minus DQN, one pair per seed, with the paired t statistic
(5 pairs, |t| below 2.776 means the difference is not distinguishable from seed noise):

| Profile | mean difference [s] | sd | t | reading |
| --- | --- | --- | --- | --- |
| low | +2.0 | 3.2 | +1.42 | level within seed noise |
| moderate | +1.9 | 2.3 | +1.89 | level within seed noise |
| heavy | -4.0 | 13.8 | -0.64 | level within seed noise |
| asymmetric | +5.1 | 3.5 | +3.19 | DQN better |

## What this says

Every learned controller beats the fixed-time plan on every profile, and the gap is far larger than the
seed spread: the learned controllers sit 30 to 50 seconds per vehicle below the fixed plan, while their
own standard deviation over five seeds is a few seconds.

PPO and DQN are not distinguishable from each other on low, moderate or heavy demand at five seeds: the
paired difference is between one and five seconds per vehicle, with a standard deviation as large as
the difference itself. Only on asymmetric demand do they separate, and there DQN is better by 5.1 s
per vehicle (t = 3.19). So the finding is that the two algorithms are level on three of the four
profiles and DQN leads on the fourth, not that one dominates the other. The heavy profile is also
where DQN is least stable: its standard deviation over seeds is 18.8 s against 6.0 s for PPO.

![comparison](comparison.png)

---

# Evaluation method 2: coordination ablation

The same PPO algorithm and training recipe, but with the four neighbouring-queue entries of the
observation zeroed, so each junction sees only its own approaches. 95 training episodes against 110
for the full policy, evaluated on the same five seeds and the same demand as everything above.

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
python scripts/evaluate_all.py --seeds 1,2,3,4,5 --controllers ppo-ablation --out runs/ablation.json
python scripts/ablation_check.py
```
