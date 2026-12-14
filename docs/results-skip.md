# Stage skipping: an action space where judgement is worth something

The learned policies in the main study ask to switch at every legal moment, which makes them
the shortest legal cycle ([what-the-policy-learned.md](what-the-policy-learned.md)). Raising
the minimum green and pricing the switch did not change that
([results-v2.md](results-v2.md)). This page is the attempt that gives a controller something to
decide, and its result.

## What changed

The four-stage program serves a protected left turn at each junction: stage 1 on the
north-south axis, stage 3 on the east-west axis. With the two-action environment a controller
had to serve every stage in order, so a left turn with nobody waiting still received the
minimum green and a clearance. Three additions to the environment, all off by default so every
earlier result keeps its environment:

- **a third action.** Skip the next green stage: the junction runs its 3 s yellow, then opens
  the stage after the one it passed over. The safety rules are unchanged, and a skipped stage
  is never green, not even for one second.
- **four more observation entries.** The vehicles waiting to turn left on each approach, read
  from the lane that serves that turn and counted by their routes. Without them the observation
  cannot say whether the next stage has anyone to serve, so a skip could not be a judgement.
- **a team-reward option.** Each junction's reward becomes `(1 - w) * its own + w * the mean of
  all four`. Zero is the independent baseline; 0.5 is the coordination variant on the next page.

The reference rule is `SkipWhenEmptyController` in `rltsc/controllers.py`: ask to switch, except
when the next stage is a protected left turn with no left-turning vehicle queued. It is the
hand-written version of the judgement, and the thing a learned policy has to be compared with.

## Waiting time, s per vehicle, five seeds, mean ± standard deviation

Source: `docs/results-data/skip-sweep.json` (140 episodes: 7 controllers x 4 profiles x 5
seeds, seeds 1-5, 900 s episodes measured over the last 600 s).

| Profile | fixed-time | minimum cycle | skip-empty rule | PPO skip | PPO skip, mixed training | PPO skip, team reward | DQN skip |
| --- | --- | --- | --- | --- | --- | --- | --- |
| low | 75.74 ± 3.18 | 45.57 ± 3.87 | **25.81 ± 1.75** | 45.57 ± 3.87 | 45.57 ± 3.87 | 45.57 ± 3.87 | 37.75 ± 2.91 |
| moderate | 78.53 ± 3.59 | 46.54 ± 1.72 | **32.03 ± 2.44** | 46.54 ± 1.72 | 46.54 ± 1.72 | 46.54 ± 1.72 | 35.15 ± 1.52 |
| heavy | 91.93 ± 3.74 | 62.95 ± 6.03 | **43.73 ± 2.13** | 62.95 ± 6.03 | 62.95 ± 6.03 | 62.95 ± 6.03 | 43.71 ± 2.73 |
| asymmetric | 86.71 ± 2.14 | 57.05 ± 1.37 | **39.63 ± 3.48** | 57.05 ± 1.37 | 57.05 ± 1.37 | 57.05 ± 1.37 | 43.35 ± 2.42 |

Mean queue length, vehicles per approach lane, from the same file:

| Profile | fixed-time | minimum cycle | skip-empty rule | PPO skip | DQN skip |
| --- | --- | --- | --- | --- | --- |
| low | 0.29 ± 0.02 | 0.17 ± 0.02 | **0.10 ± 0.01** | 0.17 ± 0.02 | 0.14 ± 0.02 |
| moderate | 0.76 ± 0.06 | 0.44 ± 0.04 | **0.30 ± 0.02** | 0.44 ± 0.04 | 0.33 ± 0.01 |
| heavy | 1.90 ± 0.09 | 1.29 ± 0.10 | **0.90 ± 0.04** | 1.29 ± 0.10 | 0.90 ± 0.10 |
| asymmetric | 1.43 ± 0.11 | 0.93 ± 0.07 | **0.64 ± 0.08** | 0.93 ± 0.07 | 0.69 ± 0.07 |

The two trained PPO policies with a mixed training distribution and the team reward are
identical to the `PPO skip` column on every seed, so they are not repeated.

## Finding 1: the environment is no longer degenerate

Skipping a protected left turn that nobody is waiting at is worth 14.5 to 19.8 seconds per vehicle
against the shortest legal cycle, on every profile, in every seed. That is a state-dependent
decision with a large payoff, which the main study did not contain: there, the shortest cycle
was the best available answer and no policy could gain by looking at the traffic.

## Finding 2: PPO still does not make it, by three routes

The policy trained on moderate demand only, the policy trained on a mix of low, moderate,
asymmetric and heavy demand, and the policy trained with the team reward all behave the same
way. On 6,480 decisions: four agents over 540 decision instants, on each of moderate, heavy and asymmetric demand, three seeds
(`docs/results-data/state-dependence-skip-mixed.json`):

| | PPO skip | DQN skip |
| --- | --- | --- |
| share of decisions that keep the green | 66.7% | 73.6% |
| share that advance to the next stage | 33.3% | 19.0% |
| share that skip the next stage | **0.0%** | **7.4%** |
| decisions changed by forcing the skipped movement's demand to zero | 0.0% | 8.0% |
| decisions changed by forcing that demand high | 0.0% | 21.5% |
| decisions changed by either probe | **0.0%** | **29.5%** |

The probe is in `scripts/state_dependence.py`: for every decision it replaces the observation
entries that describe the movement the next stage would serve, and asks the policy again. A
policy that never changes its answer is not reading those entries, whatever else it is doing.
PPO never changes its answer, on any decision, in any profile: it is the three-line
minimum-cycle controller again, and its numbers in the table above are identical to that
controller's to the last decimal.

Training on a mix where an empty left turn actually occurs was the obvious repair, and it did
not work. That is the interesting part: the failure is in the learner, not in the environment
or the observation, and it is now measured rather than argued.

## Finding 3: DQN does make it, and it pays

The same environment, the same observation, the same reward and the same 110 training episodes,
with a Q-network instead of an actor-critic: DQN skips 7.4% of its decisions, moves 29.5% of
them under the counterfactual probe, and beats the minimum cycle on all four profiles by 7.8 to
19.2 seconds per vehicle. On heavy demand it matches the hand-written rule (43.71 against
43.73), which is what a learned policy that has understood the decision should look like.

Why one method and not the other is a question for the discussion, and the evidence here
supports two readings rather than settling it: PPO's clipped policy gradient with a shared
policy over four near-identical junctions has a strong pull towards one action for all of them,
and its entropy bonus is small; DQN's per-action value estimates can separate "serve this stage"
from "skip it" without that pull. Neither reading is tested here.

## What this does not show

- One training seed per policy. The five evaluation seeds are paired and identical across
  controllers, but a policy trained once could have landed where it did by luck. Two PPO
  variants landing in the same place is evidence against luck for PPO, not for DQN.
- The hand-written rule is still the best controller on three of four profiles. The learned
  policy has not beaten the rule; it has joined it in using the decision at all.
- The team-reward variant is compared with the independent baseline over eight seeds in the
  coordination study; on the seeds measured so far the two policies produce identical waiting
  times, for the reason that neither of them acts on its neighbours, so a team reward has
  nothing to change.

## The recording

`docs/demo-two-agents-learned.mp4` is made by `scripts/demo_two_agents_learned.py` from one episode
under the DQN policy in this study, and it is the reason the recording is worth making: the two
junctions take different actions in 73 of 180 decisions (40.6%), and both skip (12 and 19 times).
Under the PPO policies the same recording shows two junctions taking identical decisions at every
instant, which is the finding rather than a demonstration.

## Reproduce

```bash
python -m rltsc.train --profile moderate --profiles low,moderate,asymmetric,heavy --episodes 110 \
    --skip-stages --turn-features --checkpoint checkpoints/ppo-skip-mixed.pt
python -m rltsc.dqn --profile moderate --episodes 110 --skip-stages --turn-features \
    --checkpoint checkpoints/dqn-skip.pt
python scripts/evaluate_all.py --seeds 1,2,3,4,5 --skip-stages --turn-features \
    --controllers fixed,min-cycle,skip-empty,ppo-skip,ppo-skip-mixed,ppo-skip-mixed-team,dqn-skip \
    --out docs/results-data/skip-sweep.json --fresh
python scripts/state_dependence.py --checkpoint checkpoints/ppo-skip-mixed.pt \
    --out docs/results-data/state-dependence-skip-mixed.json
```

The training curves behind the three checkpoints are in `docs/results-data/*-training.csv`.
