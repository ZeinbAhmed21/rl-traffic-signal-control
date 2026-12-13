# Explaining the DQN policy

The same two methods as for PPO, applied to the second learned controller, so both implemented
techniques have explanations of actual decisions. Association, not causation.

## Method 1: permutation feature importance on the Q-value margin

Each entry is shuffled across 250 real decisions taken under moderate demand, 20 times,
and the change in Q(switch) - Q(keep) is recorded.

| Observation entry | Mean change in margin | Share of decisions flipped |
| --- | --- | --- |
| green_elapsed | 0.1335 | 9.2% |
| waiting_west | 0.0636 | 6.2% |
| stage_1 | 0.0554 | 1.9% |
| stage_3 | 0.0398 | 4.6% |
| stage_0 | 0.0374 | 9.1% |
| waiting_east | 0.0368 | 4.3% |
| waiting_north | 0.0343 | 3.0% |
| queue_west | 0.0327 | 6.7% |
| waiting_south | 0.0309 | 3.1% |
| queue_east | 0.0292 | 4.7% |
| stage_2 | 0.0252 | 3.7% |
| queue_north | 0.0221 | 2.1% |
| queue_south | 0.0165 | 0.9% |
| neighbour_1_outgoing_queue | 0.0117 | 2.1% |
| neighbour_1_incoming_queue | 0.0114 | 1.7% |
| neighbour_0_outgoing_queue | 0.0111 | 1.6% |
| neighbour_0_incoming_queue | 0.0093 | 1.7% |

![importance](importance-dqn.png)

## Method 2: integrated gradients on two decisions

![attribution](attribution-dqn.png)

### least likely to switch, moderate demand

- chosen action: **keep**, Q-value margin -0.254
- stage_0: value 1.00, attribution -5.108
- green_elapsed: value 0.03, attribution -0.170
- queue_north: value 0.00, attribution -0.000
- queue_east: value 0.00, attribution -0.000
- queue_south: value 0.00, attribution -0.000
- queue_west: value 0.00, attribution -0.000

### most likely to switch, heavy demand

- chosen action: **switch**, Q-value margin +0.861
- waiting_west: value 1.97, attribution -7.658
- stage_1: value 1.00, attribution -3.894
- queue_west: value 0.50, attribution -1.947
- waiting_east: value 0.45, attribution -1.752
- neighbour_0_outgoing_queue: value 0.25, attribution -0.974
- queue_east: value 0.10, attribution -0.389

## Reading

The DQN policy prefers switching in 89.2% of the sampled decisions, and the entries that
move its margin most are green_elapsed, waiting_west, stage_1. As with PPO, the
neighbouring-queue entries sit at the bottom of the table, which matches the coordination ablation
in [evaluation-comparison.md](evaluation-comparison.md).

