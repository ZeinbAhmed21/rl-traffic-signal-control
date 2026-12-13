# Explaining the PPO policy

Two methods on real decisions taken by the trained policy. Both describe what the network
responds to; neither proves what would happen in the world if a value changed.

## Method 1: permutation feature importance

Each observation entry is shuffled across 250 real decisions taken under moderate
demand, 20 times, and the change in the probability of switching is recorded.

| Observation entry | Mean change in P(switch) | Share of decisions whose action flipped |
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

The chosen action's score is attributed to the observation entries, with the empty junction as
the baseline. Positive contributions push towards the action that was taken, negative ones away

![attribution](attribution.png)

### least likely to switch, moderate demand

- decision: **switch to the next green stage** (probability of switching 0.95)
- stage_3: 1.00
- green_elapsed: 0.12
- neighbour_1_outgoing_queue: 0.10

| Entry | Value | Attribution |
| --- | --- | --- |
| stage_3 | 1.00 | +0.128 |
| green_elapsed | 0.12 | +0.015 |
| neighbour_1_outgoing_queue | 0.10 | +0.013 |
| queue_north | 0.00 | +0.000 |
| queue_east | 0.00 | +0.000 |
| queue_south | 0.00 | +0.000 |
| queue_west | 0.00 | +0.000 |
| waiting_north | 0.00 | +0.000 |

### most likely to switch, heavy demand

- decision: **switch to the next green stage** (probability of switching 0.97)
- queue_east: 0.10
- queue_south: 2.50
- queue_west: 0.30
- waiting_east: 0.03
- waiting_south: 3.00
- waiting_west: 0.27
- stage_0: 1.00
- green_elapsed: 0.03
- neighbour_0_incoming_queue: 1.25
- neighbour_0_outgoing_queue: 1.00
- neighbour_1_incoming_queue: 0.15
- neighbour_1_outgoing_queue: 0.05

| Entry | Value | Attribution |
| --- | --- | --- |
| waiting_south | 3.00 | +0.167 |
| queue_south | 2.50 | +0.139 |
| neighbour_0_incoming_queue | 1.25 | +0.070 |
| stage_0 | 1.00 | +0.056 |
| neighbour_0_outgoing_queue | 1.00 | +0.056 |
| queue_west | 0.30 | +0.017 |
| waiting_west | 0.27 | +0.015 |
| neighbour_1_incoming_queue | 0.15 | +0.008 |

## Reading of the two methods

The policy always asks to switch, so its behaviour is the shortest cycle the safety rules allow,
not a decision that adapts to the traffic. See [what-the-policy-learned.md](what-the-policy-learned.md)
for the measurement that shows this and what it means for the comparison.

Within that saturated decision, the entries the network responds to most are stage_0, stage_1, stage_2.
Shuffling stage_0 alone changes the probability of switching by 0.007 on average and flips 0.0% of the decisions, while the neighbouring-queue entries sit at the bottom of the table, which is the same finding as the coordination ablation in [evaluation-comparison.md](evaluation-comparison.md).

The attribution panels show the same story per decision: the calm state stays on keep because its
queues and waiting times are small, and the congested state switches because its queues and waiting
times are large, with the current stage and elapsed green time pushing the other way.
