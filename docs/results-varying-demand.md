# Time-varying demand: the test the proposal actually asked for

Every earlier experiment held demand constant within an episode, so the best available policy was a
fixed cycle and there was nothing for a policy to respond to. The Phase 1 objectives ask for control
that responds to low, medium, heavy and uneven demand, so two profiles now change inside the episode:

| Profile | What happens |
| --- | --- |
| surge | 100 veh/h per entry throughout, with the four east-west entries raised to 500 veh/h from 300 s to 620 s |
| flip | 450 veh/h on the east-west corridor and 80 on the north-south for the first 450 s, then the two swap |

Same grid, same agents, same rules, minimum green 18 s, switching cost 0.3. PPO was retrained from
scratch on these two profiles for 110 episodes, alternating between them.

## Waiting time, s per vehicle, mean ± standard deviation over five seeds

Sources, all in `docs/results-data/`: `varying.json` (fixed-long, fixed-short and PPO, 30 episodes),
`varying-pressure.json` (pressure margin 3, 10 episodes), `varying-pressure-margin1.json` and
`varying-pressure-margin6.json` (the other two margins, 10 episodes each). The pressure columns are the
five-seed mean; the spread was not printed here and is in the files.

| Profile | fixed-long | fixed-short | PPO (trained on varying) | pressure margin 1 | margin 3 | margin 6 |
| --- | --- | --- | --- | --- | --- | --- |
| surge | 88.6 ± 0.9 | 71.3 ± 1.4 | 71.3 ± 1.4 | 111.7 | 127.7 | 127.7 |
| flip | 91.1 ± 3.9 | 77.2 ± 5.6 | 77.2 ± 5.6 | 134.9 | 149.2 | 149.2 |

## What the measurements say

1. **The learned policy still does not adapt.** Its numbers equal the fixed-short plan to the last decimal on both scenarios, and the saturation check shows why: the switch probability is 0.976 in every one of 640 sampled decisions, a constant, so the network is not reading its observations at all.
2. **The shortest fixed cycle is still the best controller tested.** It beats the 112 s plan on both
   scenarios (71.3 against 88.6 s on surge, 77.2 against 91.1 s on flip), which is the
   cycle-length effect again.
3. **A hand-written queue-pressure rule does worse, not better.** Extending the green while its own
   approaches carry the larger queue, with margins of 1, 3 and 6 vehicles, costs 40 to 72 s per
   vehicle against the fixed short cycle. Adaptation here has to be very good to pay for the long
   greens it creates, and a simple rule is not.

So varying the demand did not reveal a state-dependent advantage either. The honest conclusion for
the report is the one the evidence keeps supporting: on this grid, at these demand levels and with
these four stages, a short fixed cycle is close to the best available control, and the learned
policies found that same corner of the action space from three different reward settings.

That does not make the exercise pointless: it shows the pipeline works, it measures where the gain
actually comes from, and it shows what would have to change for adaptation to pay. It also means the
report should present the learned controllers as matching the best fixed plan, not as adaptive
control.

## What would plausibly make adaptation pay

- shorter links, so a queue spills back across a junction and the neighbour's state changes the right
  decision;
- an approach that saturates while another is empty, with demand that shifts between them within the
  episode, which is a stronger version of `flip`;
- more than four stages, with protected movements whose green can be skipped when empty;
- a reward that charges for the lost time of each clearance explicitly, so extending a green is
  genuinely cheaper than switching.

## Reproduce

```bash
python -m rltsc.train --profiles surge,flip --episodes 110 --min-green 18 --switch-cost 0.3 --checkpoint checkpoints/ppo-varying.pt
python scripts/evaluate_all.py --seeds 1,2,3,4,5 --profiles surge,flip --controllers fixed,min-cycle,ppo-varying --min-green 18 --out docs/results-data/varying.json
python scripts/evaluate_all.py --seeds 1,2,3,4,5 --profiles surge,flip --controllers pressure --pressure-margin 3 --min-green 18 --out docs/results-data/varying-pressure.json
python scripts/evaluate_all.py --seeds 1,2,3,4,5 --profiles surge,flip --controllers pressure --pressure-margin 1 --min-green 18 --out docs/results-data/varying-pressure-margin1.json
python scripts/evaluate_all.py --seeds 1,2,3,4,5 --profiles surge,flip --controllers pressure --pressure-margin 6 --min-green 18 --out docs/results-data/varying-pressure-margin6.json
python scripts/saturation_check.py --checkpoint checkpoints/ppo-varying.pt --min-green 18 --profiles surge,flip
```
