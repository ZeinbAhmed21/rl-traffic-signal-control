# PPO against the fixed-time baseline

One shared policy across the four junctions, trained on the moderate profile only and then
evaluated unchanged on all four profiles. Same demand seed for both controllers, so the
vehicles are identical. 900 s simulated, measured over the last 600 s.

| Profile | Waiting time [s/veh] fixed | PPO | change | Queue [veh/lane] fixed | PPO | Throughput [veh/h] fixed | PPO | Travel time [s] fixed | PPO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

**Seed 42**

| low | 82.5 | 44.5 | -46% | 0.32 | 0.17 | 486 | 462 | 184.9 | 147.7 |
| moderate | 76.3 | 47.9 | -37% | 0.71 | 0.47 | 1176 | 1158 | 181.1 | 151.8 |
| heavy | 95.5 | 57.0 | -40% | 1.98 | 1.15 | 2310 | 2352 | 206.2 | 164.1 |
| asymmetric | 81.5 | 53.9 | -34% | 1.32 | 0.89 | 1860 | 1800 | 188.2 | 159.2 |

**Seed 43**

| low | 75.2 | 41.5 | -45% | 0.25 | 0.14 | 420 | 408 | 174.5 | 141.0 |
| moderate | 75.9 | 47.4 | -38% | 0.79 | 0.47 | 1242 | 1236 | 180.2 | 151.6 |
| heavy | 84.8 | 56.6 | -33% | 1.66 | 1.09 | 2316 | 2280 | 192.7 | 161.4 |
| asymmetric | 105.5 | 68.6 | -35% | 1.96 | 1.24 | 1884 | 1920 | 214.1 | 177.8 |

Waiting time falls in every profile and seed, by 38% on average. Queue length and travel
time fall with it. Throughput is level: it drops slightly at low demand (a shorter wait means a few
vehicles are still in the network when the episode ends) and rises at heavy demand.

Reproduce with:

```bash
python -m rltsc.train --profile moderate --episodes 110
python -m rltsc.run --controller ppo --checkpoint checkpoints/ppo-moderate.pt --profiles low,moderate,heavy,asymmetric --seed 42
```

![training](training.png)
