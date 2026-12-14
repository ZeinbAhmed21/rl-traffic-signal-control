# Coordination: a team reward against independent rewards

The multi-agent requirement asks how the agents interact, cooperate, compete or decide
independently. [The coupled-network study](coupled-network.md) answers the interaction part by
measurement: at 150 m spacing one junction's decisions change another's state, and a rule that
ignores this loses 89 seconds per vehicle. This page answers the cooperation part with the same
kind of measurement: a shared reward against independent rewards, on the environment where a
learned policy can actually take different decisions at different junctions.

## The mechanism

Three things make the four agents a cooperative system rather than four separate learners:

| Piece | What it does |
| --- | --- |
| Shared parameters | One policy reads each junction's own observation, so the four agents share what they learn (`rltsc/policy.py`) |
| Neighbour observations | Each agent's state includes the incoming and outgoing queues of its two neighbours, four of the 21 entries |
| Team reward | Each junction's reward is `(1 - w) * its own + w * the mean of all four`, with `w` = 0.5 here, so a decision that helps a neighbour is worth something to the junction that takes it |

The baseline is the same recipe with `w = 0`: identical environment, identical observation,
identical training distribution, identical seeds, independent rewards. That is the only
difference between the two columns below.

## Result: the team reward changes nothing, and the reason is visible

Waiting time in seconds per vehicle, mean ± standard deviation over eight seeds, paired by seed
(source: `docs/results-data/coordination-8seed.json`, 64 episodes; statistics in
`docs/results-data/coordination-stats.json`).

| Profile | Independent reward (w = 0) | Team reward (w = 0.5) | Paired difference | p |
| --- | --- | --- | --- | --- |
| low | 45.17 ± 3.76 | 45.17 ± 3.76 | +0.000 | 1.000 |
| moderate | 46.77 ± 2.18 | 46.77 ± 2.18 | +0.000 | 1.000 |
| heavy | 66.59 ± 7.51 | 66.59 ± 7.51 | +0.000 | 1.000 |
| asymmetric | 57.67 ± 4.33 | 57.67 ± 4.33 | +0.000 | 1.000 |

The two policies do not differ by a small amount; they are the same controller. The test is an
exact sign-flip permutation over the eight paired differences (`scripts/paired_stats.py`), and
with every difference exactly zero the p-value is 1.0 by construction. Mean queue length agrees
to the same precision (0.17, 0.44, 1.38 and 0.96 vehicles per approach lane on both sides).

The reason is on [the skipping page](results-skip.md): both policies are the three-line
minimum-cycle controller. Every decision is "switch as soon as the minimum green allows", at all
four junctions, in every state. A shared reward can only change behaviour by changing which
action is better in some state, and a policy that takes the same action in every state has no
state in which to change. The neighbour entries carry no weight either, which the main study
already measured by zeroing them: removing them moves no decision by more than 0.01
(`scripts/ablation_check.py`).

So this is a negative result, and it is a useful one: on this grid the cooperative mechanism is
in place and measurable, and it does nothing, because the reward surface gives the agents a
corner to sit in and they sit in it.

## What would make the comparison informative

- **A state-dependent policy.** DQN with the skipping action space is one: it skips 7.4% of its
  decisions and moves 29.5% of them under a counterfactual probe (`docs/results-skip.md`).
  Retraining it with the team reward is the obvious next experiment, and it is the one this
  result points at.
- **A network where one junction can hurt another.** The coupled 150 m network is where the
  pressure rule loses 89 s per vehicle, and where a team reward would have something to trade
  off. The team reward was not retrained on that network; that is a limitation of this page, not
  a result.

## What this does not show

- One training seed per policy here (the eight seeds are evaluation seeds, paired across the two
  policies), so the claim is that these two trained policies are identical, not that a team
  reward can never help.
- One weight, 0.5. A sweep of weights would be a different experiment.
- The comparison is on the loose grid. The coupled network is the setting where coordination is
  known to matter, and it is not covered here.

## Reproduce

```bash
python -m rltsc.train --profile moderate --profiles low,moderate,asymmetric,heavy --episodes 110 \
    --skip-stages --turn-features --team-weight 0.5 --checkpoint checkpoints/ppo-skip-mixed-team.pt
python scripts/evaluate_all.py --seeds 1,2,3,4,5,6,7,8 --skip-stages --turn-features \
    --controllers ppo-skip-mixed,ppo-skip-mixed-team \
    --out docs/results-data/coordination-8seed.json --fresh
python scripts/paired_stats.py --data docs/results-data/coordination-8seed.json \
    --baseline ppo-skip-mixed --compare ppo-skip-mixed-team \
    --out docs/results-data/coordination-stats.json
```

The training curves are in `docs/results-data/ppo-skip-mixed-training.csv` and
`docs/results-data/ppo-skip-mixed-team-training.csv`.
