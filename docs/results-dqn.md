> **Read [what-the-policy-learned.md](what-the-policy-learned.md) with this page.** The learned
> policies ask to switch at every decision, which makes them the shortest legal cycle; a
> hand-written controller reproduces their numbers exactly. The measurements here are correct,
> the interpretation is not complete without that page.

# DQN against the fixed-time baseline and PPO

Same environment, same observation, same two actions, same demand seeds as the PPO comparison, so
the three controllers see identical traffic. Waiting time in seconds per vehicle, 900 s simulated
and measured over the last 600 s.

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

Averaged over the two seeds:

| Profile | Fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 78.8 | 43.0 | 41.7 |
| moderate | 76.1 | 47.7 | 42.4 |
| heavy | 90.1 | 56.8 | 63.1 |
| asymmetric | 93.5 | 61.3 | 51.2 |

Both learned controllers beat the fixed-time plan in every profile and on both seeds. DQN is now
trained for the same 110 episodes as PPO; the earlier version of this page reported a 100-episode
DQN, which made the two algorithms look level when they were not. At this budget DQN waits less
than PPO in six of the eight profile-and-seed cells, and the one clear exception is heavy demand at
seed 42 (78.6 s against 57.0 s), which the five-seed paired comparison in
[evaluation-comparison.md](evaluation-comparison.md) shows to be seed variation rather than a
systematic weakness.

What holds across both seeds: every learned controller waits less than the fixed-time plan, and
DQN does it with a simpler algorithm and a much smaller network.

![training curve](training-dqn.png)

## Reproduce

```bash
python -m rltsc.dqn --profile moderate --episodes 100 --duration 500
python -m rltsc.run --controller dqn --checkpoint checkpoints/dqn-moderate.pt \
    --profiles low,moderate,heavy,asymmetric --seed 42
```
