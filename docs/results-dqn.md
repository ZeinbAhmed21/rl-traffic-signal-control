# DQN against the fixed-time baseline and PPO

The shared PPO policy reproduces the shortest legal cycle. DQN exhibits a different signal pattern
on the loose grid. See [the coupled-network analysis](coupled-network.md) for the measured divergence.

Same environment, same observation, same two actions, same demand seeds as the PPO comparison, so
the three controllers see identical traffic. Waiting time in seconds per vehicle, 900 s simulated
and measured over the last 600 s. Source for every seed below:
`docs/results-data/seed42-44.json`, the same file as the PPO page.

## Waiting time

### Seed 42

| Profile | Fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 82.5 | 44.5 | 38.4 |
| moderate | 76.3 | 47.9 | 43.8 |
| heavy | 95.5 | 57.0 | 78.6 |
| asymmetric | 81.5 | 53.9 | 43.5 |

### Seed 43

| Profile | Fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 75.2 | 41.5 | 45.1 |
| moderate | 75.9 | 47.4 | 40.9 |
| heavy | 84.8 | 56.6 | 47.6 |
| asymmetric | 105.5 | 68.6 | 58.9 |

### Seed 44

| Profile | Fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 70.9 | 45.4 | 39.6 |
| moderate | 78.3 | 52.3 | 46.2 |
| heavy | 92.0 | 69.4 | 66.0 |
| asymmetric | 88.5 | 53.1 | 49.9 |

## All four measurements, seed 42

| Profile | Controller | Queue [veh/lane] | Throughput [veh/h] | Travel time [s] |
| --- | --- | --- | --- | --- |
| low | fixed | 0.32 | 486 | 184.9 |
| low | PPO | 0.17 | 462 | 147.7 |
| low | DQN | 0.16 | 462 | 139.9 |
| moderate | fixed | 0.71 | 1176 | 181.1 |
| moderate | PPO | 0.47 | 1158 | 151.8 |
| moderate | DQN | 0.42 | 1134 | 147.9 |
| heavy | fixed | 1.98 | 2310 | 206.2 |
| heavy | PPO | 1.15 | 2352 | 164.1 |
| heavy | DQN | 1.68 | 2202 | 190.3 |
| asymmetric | fixed | 1.32 | 1860 | 188.2 |
| asymmetric | PPO | 0.89 | 1800 | 159.2 |
| asymmetric | DQN | 0.72 | 1824 | 147.2 |

## What the numbers say

Averaged over the three seeds:

| Profile | Fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 76.2 | 43.8 | 41.0 |
| moderate | 76.8 | 49.2 | 43.7 |
| heavy | 90.7 | 61.0 | 64.1 |
| asymmetric | 91.9 | 58.6 | 50.7 |

Both learned controllers beat the fixed-time plan in every profile and on all three seeds. DQN is
now trained for the same 110 episodes as PPO; the earlier version of this page reported a
100-episode DQN, which made the two algorithms look level when they were not.

Where the two learned controllers separate is profile-dependent, and the honest summary is narrower
than "DQN is better":

- **moderate and asymmetric:** DQN waits less than PPO on all three seeds, and in the five-seed
  paired comparison in [evaluation-comparison.md](evaluation-comparison.md) the difference is
  outside seed noise on both (5.1 and 6.9 s per vehicle).
- **low:** DQN wins two of the three seeds (38.4 against 44.5, 39.6 against 45.4) and loses one
  (45.1 against 41.5); the five-seed paired difference there is 6.9 s in DQN's favour with
  t = 6.71, so the average favours DQN while a single seed can go the other way.
- **heavy:** the two swap places depending on which seeds are used. On seeds 42, 43 and 44 PPO
  averages 61.0 s against DQN's 64.1 s; on seeds 1 to 5 the same two checkpoints give DQN 58.5 s
  against PPO's 62.9 s, and that paired difference is inside the noise (t = 2.07). Heavy demand is
  the one profile where this page does not claim a ranking.

What holds everywhere: every learned controller waits less than the fixed-time plan, by 26.7 s per
vehicle at the smallest gap (heavy, DQN 64.1 against 90.7), and DQN does it with a simpler algorithm
and a much smaller network.

![training curve](training-dqn.png)

The curve is the 50-episode DQN run, not the 110-episode run whose checkpoint is evaluated above:
mean reward per decision for each episode (grey) and its 10-episode mean (orange). The 110-episode
run's per-episode log is not committed, so the figure has not been replotted for it.

## Reproduce

```bash
python -m rltsc.dqn --profile moderate --episodes 110 --duration 500
python -m rltsc.run --controller dqn --checkpoint checkpoints/dqn-moderate.pt \
    --profiles low,moderate,heavy,asymmetric --seed 42
```
