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
| low | 82.5 | 44.5 | 43.3 |
| moderate | 76.3 | 47.9 | 45.5 |
| heavy | 95.5 | 57.0 | 73.9 |
| asymmetric | 81.5 | 53.9 | 47.1 |

### Seed 43

| Profile | Fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 75.2 | 41.5 | 44.9 |
| moderate | 75.9 | 47.4 | 44.6 |
| heavy | 84.8 | 56.6 | 55.2 |
| asymmetric | 105.5 | 68.6 | 62.3 |

## All four measurements, seed 42

| Profile | Controller | Queue [veh/lane] | Throughput [veh/h] | Travel time [s] |
| --- | --- | --- | --- | --- |
| low | fixed | 0.32 | 486 | 184.9 |
| low | PPO | 0.17 | 462 | 147.7 |
| low | DQN | 0.17 | 456 | 145.8 |
| moderate | fixed | 0.71 | 1176 | 181.1 |
| moderate | PPO | 0.47 | 1158 | 151.8 |
| moderate | DQN | 0.43 | 1128 | 149.3 |
| heavy | fixed | 1.98 | 2310 | 206.2 |
| heavy | PPO | 1.15 | 2352 | 164.1 |
| heavy | DQN | 1.59 | 2262 | 185.0 |
| asymmetric | fixed | 1.32 | 1860 | 188.2 |
| asymmetric | PPO | 0.89 | 1800 | 159.2 |
| asymmetric | DQN | 0.79 | 1806 | 151.7 |

## What the numbers say

Averaged over the two seeds:

| Profile | Fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 78.8 | 43.0 | 44.1 |
| moderate | 76.1 | 47.7 | 45.1 |
| heavy | 90.1 | 56.8 | 64.5 |
| asymmetric | 93.5 | 61.3 | 54.7 |

Both learned controllers beat the fixed-time plan in every profile and on both seeds. Which of the
two learned controllers is better is **not** settled by these runs: at seed 42 DQN is clearly worse
at heavy demand (73.9 s against 57.0 s), while at seed 43 it is slightly better there (55.2 s
against 56.6 s) and better at asymmetric demand. So the heavy-demand gap that looked like a real
weakness of DQN is inside the seed-to-seed variation, and two seeds are not enough to rank the two
algorithms. Ranking them properly needs several seeds per profile and a paired comparison; that is
the natural next measurement, not a claim to make now.

What does hold: every learned controller, on every profile, on both seeds, waits less than the
fixed-time plan, and DQN reaches a similar level as PPO with a simpler algorithm and a smaller
sample budget.

![training curve](training-dqn.png)

## Reproduce

```bash
python -m rltsc.dqn --profile moderate --episodes 100 --duration 500
python -m rltsc.run --controller dqn --checkpoint checkpoints/dqn-moderate.pt \
    --profiles low,moderate,heavy,asymmetric --seed 42
```
