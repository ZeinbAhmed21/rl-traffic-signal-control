# Explaining the DQN policy

The same two methods as for PPO, applied to the second learned controller, so both implemented
techniques have explanations of actual decisions. Association, not causation.

## Method 1: permutation feature importance on the Q-value margin

Each entry is shuffled across 250 real decisions taken under moderate demand, 20 times,
and the change in Q(switch) - Q(keep) is recorded.

| Observation entry | Mean change in margin | Share of model preferences flipped |
| --- | --- | --- |
| green_elapsed | 0.1465 | 8.0% |
| stage_1 | 0.1258 | 2.9% |
| stage_2 | 0.1024 | 9.5% |
| stage_0 | 0.0866 | 6.7% |
| stage_3 | 0.0752 | 3.2% |
| waiting_south | 0.0512 | 5.5% |
| waiting_north | 0.0458 | 2.6% |
| waiting_west | 0.0375 | 4.4% |
| waiting_east | 0.0359 | 4.1% |
| queue_north | 0.0350 | 4.8% |
| queue_east | 0.0315 | 4.2% |
| neighbour_1_incoming_queue | 0.0274 | 4.3% |
| queue_south | 0.0255 | 2.4% |
| queue_west | 0.0251 | 3.8% |
| neighbour_0_outgoing_queue | 0.0181 | 2.8% |
| neighbour_1_outgoing_queue | 0.0106 | 2.3% |
| neighbour_0_incoming_queue | 0.0086 | 0.9% |

![importance](importance-dqn.png)

## Method 2: integrated gradients on two decisions

Both actions were legal at the sampled steps. The attribution targets the Q-value of the
action issued by the controller.

![attribution](attribution-dqn.png)

### least likely to switch, moderate demand

- chosen action: **keep**, Q-value margin -0.144
- stage_2: value 1.00, attribution -3.850
- green_elapsed: value 0.20, attribution -0.770
- neighbour_1_outgoing_queue: value 0.10, attribution -0.385
- queue_north: value 0.00, attribution -0.000
- queue_east: value 0.00, attribution -0.000
- queue_south: value 0.00, attribution -0.000

### most likely to switch, heavy demand

- chosen action: **switch**, Q-value margin +0.768
- waiting_north: value 3.00, attribution -3.062
- queue_north: value 1.30, attribution -1.327
- neighbour_0_outgoing_queue: value 1.25, attribution -1.276
- stage_2: value 1.00, attribution -1.021
- waiting_west: value 0.93, attribution -0.953
- waiting_south: value 0.80, attribution -0.816

## Reading

The DQN policy prefers switching in 88.0% of the sampled decisions, and the entries that
move its margin most are green_elapsed, stage_1, stage_2. As with PPO, the
neighbouring-queue entries sit at the bottom of the table, which matches the coordination ablation
in [evaluation-comparison.md](evaluation-comparison.md).

