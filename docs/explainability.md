# Explaining the PPO policy

Two methods on real decisions taken by the trained policy. Both describe what the network
responds to; neither proves what would happen in the world if a value changed.

## Method 1: permutation feature importance

Each observation entry is shuffled across 250 real decisions taken under moderate
demand, 20 times, and the change in the probability of switching is recorded.

| Observation entry | Mean change in P(switch) | Share of model preferences flipped |
| --- | --- | --- |
| stage_0 | 0.0067 | 0.0% |
| stage_1 | 0.0060 | 0.0% |
| stage_2 | 0.0050 | 0.0% |
| stage_3 | 0.0048 | 0.0% |
| waiting_south | 0.0013 | 0.0% |
| queue_west | 0.0011 | 0.0% |
| queue_south | 0.0009 | 0.0% |
| queue_east | 0.0009 | 0.0% |
| queue_north | 0.0005 | 0.0% |
| neighbour_1_outgoing_queue | 0.0004 | 0.0% |
| waiting_east | 0.0003 | 0.0% |
| neighbour_0_incoming_queue | 0.0001 | 0.0% |
| waiting_west | 0.0001 | 0.0% |
| waiting_north | 0.0001 | 0.0% |
| neighbour_1_incoming_queue | 0.0001 | 0.0% |
| green_elapsed | 0.0000 | 0.0% |
| neighbour_0_outgoing_queue | 0.0000 | 0.0% |

Every one of the 500 sampled decisions prefers switching: the probability of
switching stays between 0.954 and 0.975. That is why every entry in the
table moves the decision by almost nothing: the policy is saturated, so no observation can change what
it does. The ordering still says which entries the network responds to at all, the current stage first
and the neighbouring queues last.

![importance](importance.png)

## Method 2: integrated gradients on two decisions

The examples come from steps where both actions were legal. Integrated gradients explains
the score of the action issued by the controller, using an empty junction as the baseline.

![attribution](attribution.png)

### least likely to switch, moderate demand

- decision: **switch to the next green stage** (probability of switching 0.95)
- stage_2: 1.00
- green_elapsed: 0.20
- neighbour_0_outgoing_queue: 0.10

| Entry | Value | Attribution |
| --- | --- | --- |
| stage_2 | 1.00 | +0.126 |
| green_elapsed | 0.20 | +0.025 |
| neighbour_0_outgoing_queue | 0.10 | +0.013 |
| queue_north | 0.00 | +0.000 |
| queue_east | 0.00 | +0.000 |
| queue_south | 0.00 | +0.000 |
| queue_west | 0.00 | +0.000 |
| waiting_north | 0.00 | +0.000 |

### most likely to switch, heavy demand

- decision: **switch to the next green stage** (probability of switching 0.97)
- queue_north: 0.30
- queue_east: 0.50
- queue_south: 2.20
- queue_west: 0.20
- waiting_north: 0.47
- waiting_east: 1.43
- waiting_south: 3.00
- waiting_west: 0.20
- stage_2: 1.00
- green_elapsed: 0.20
- neighbour_0_incoming_queue: 1.10
- neighbour_0_outgoing_queue: 0.80
- neighbour_1_incoming_queue: 0.10

| Entry | Value | Attribution |
| --- | --- | --- |
| waiting_south | 3.00 | +0.163 |
| queue_south | 2.20 | +0.119 |
| waiting_east | 1.43 | +0.078 |
| neighbour_0_incoming_queue | 1.10 | +0.060 |
| stage_2 | 1.00 | +0.054 |
| neighbour_0_outgoing_queue | 0.80 | +0.043 |
| queue_east | 0.50 | +0.027 |
| waiting_north | 0.47 | +0.025 |

## Reading of the two methods

The policy always asks to switch, so its behaviour is the shortest cycle the safety rules allow,
not a decision that adapts to the traffic. See [what-the-policy-learned.md](what-the-policy-learned.md)
for the measurement that shows this and what it means for the comparison.

Within that saturated decision, the entries the network responds to most are stage_0, stage_1, stage_2.
Shuffling stage_0 alone changes the probability of switching by 0.007 on average and flips 0.0% of the decisions, while the neighbouring-queue entries sit at the bottom of the table, which is the same finding as the coordination ablation in [evaluation-comparison.md](evaluation-comparison.md).

The two local examples show how feature contributions can vary across states even when the controller chooses the same action.
