> **Read [what-the-policy-learned.md](what-the-policy-learned.md) with this page.** The learned
> policies ask to switch at every decision, which makes them the shortest legal cycle; a
> hand-written controller reproduces their numbers exactly. The measurements here are correct,
> the interpretation is not complete without that page.

# PPO against the fixed-time baseline

One shared policy across the four junctions, trained on the moderate profile only and then
evaluated unchanged on all four profiles. Both controllers get the same demand for a given
seed, so the vehicles are identical. 900 s simulated, measured over the last 600 s. Bold is PPO. Source for every seed below: `docs/results-data/seed42-44.json`
(`python scripts/evaluate_all.py --seeds 42,43,44 --controllers fixed,ppo,dqn,min-cycle --out docs/results-data/seed42-44.json`).

## Seed 42

| Profile | Waiting time [s/veh] |  | Queue [veh/lane] |  | Throughput [veh/h] |  | Travel time [s] |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| low | 82.5 | **44.5** (-46%) | 0.32 | **0.17** | 486 | **462** | 184.9 | **147.7** |
| moderate | 76.3 | **47.9** (-37%) | 0.71 | **0.47** | 1176 | **1158** | 181.1 | **151.8** |
| heavy | 95.5 | **57.0** (-40%) | 1.98 | **1.15** | 2310 | **2352** | 206.2 | **164.1** |
| asymmetric | 81.5 | **53.9** (-34%) | 1.32 | **0.89** | 1860 | **1800** | 188.2 | **159.2** |

## Seed 43

| Profile | Waiting time [s/veh] |  | Queue [veh/lane] |  | Throughput [veh/h] |  | Travel time [s] |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| low | 75.2 | **41.5** (-45%) | 0.25 | **0.14** | 420 | **408** | 174.5 | **141.0** |
| moderate | 75.9 | **47.4** (-38%) | 0.79 | **0.47** | 1242 | **1236** | 180.2 | **151.6** |
| heavy | 84.8 | **56.6** (-33%) | 1.66 | **1.09** | 2316 | **2280** | 192.7 | **161.4** |
| asymmetric | 105.5 | **68.6** (-35%) | 1.96 | **1.24** | 1884 | **1920** | 214.1 | **177.8** |

## Seed 44

| Profile | Waiting time [s/veh] |  | Queue [veh/lane] |  | Throughput [veh/h] |  | Travel time [s] |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| low | 70.9 | **45.4** (-36%) | 0.23 | **0.15** | 408 | **372** | 168.5 | **144.4** |
| moderate | 78.3 | **52.3** (-33%) | 0.92 | **0.59** | 1422 | **1428** | 184.2 | **157.3** |
| heavy | 92.0 | **69.4** (-25%) | 2.15 | **1.66** | 2286 | **2262** | 200.2 | **178.9** |
| asymmetric | 88.5 | **53.1** (-40%) | 1.53 | **0.93** | 2040 | **1998** | 195.0 | **157.2** |

Waiting time falls in every profile on all three seeds: 25% to 46% below the fixed plan across the
four profiles, averaging 37%. Queue length and travel time fall with it. Throughput stays close to
the fixed plan and can land slightly either side of it, because a shorter wait leaves a few more
vehicles still driving when the episode ends.

![training curve](training.png)

The training curve is the 10 episode rolling mean of the reward during training, on the moderate
profile with rotating demand seeds. It rises for about 40 episodes and then flattens.

## Reproduce

```bash
python -m rltsc.train --profile moderate --episodes 110
python -m rltsc.run --controller ppo --checkpoint checkpoints/ppo-moderate.pt \
    --profiles low,moderate,heavy,asymmetric --seed 42
python -m rltsc.run --controller fixed --profiles low,moderate,heavy,asymmetric --seed 42
```
