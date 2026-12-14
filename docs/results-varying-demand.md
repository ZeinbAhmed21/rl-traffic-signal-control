# Time-varying demand: the test the proposal actually asked for

Every earlier experiment held demand constant within an episode, so the best available policy was a
fixed cycle and there was nothing for a policy to respond to. The Phase 1 objectives ask for control
that responds to low, medium, heavy and uneven demand, so two profiles now change inside the episode:

| Profile | What happens |
| --- | --- |
| surge | 100 veh/h per entry throughout, with the four east-west entries raised to 500 veh/h from 300 s to 620 s |
| flip | 450 veh/h on the east-west corridor and 80 on the north-south for the first 450 s, then the two swap |

Same grid, same agents, same rules, minimum green 18 s. The PPO run was trained with a switching cost
of 0.3, a reward term the hand-written rules never read, so their rows record 0. PPO was retrained
from scratch on these two profiles for 110 episodes, alternating between them.

## Waiting time, s per vehicle, mean ± standard deviation over five seeds

Sources, all in `docs/results-data/`: `varying.json` (fixed-long, fixed-short and PPO, 30 episodes) and
one file per pressure margin, 10 episodes each: `varying-pressure-margin0p5.json`,
`varying-pressure-margin1.json` and `varying-pressure-margin1p5.json`. The pressure columns are the
five-seed mean; the spread was not printed here and is in the files.

The margin is not in vehicles. The pressure rule compares the two largest queue entries of the
observation, and those entries are `min(queue / 10, 3.0)`: a margin of 1.0 is ten vehicles, and every
entry is clipped at 3.0, which is thirty vehicles. Two consequences follow. The margin is in units of
ten vehicles, so a margin of 0.5 is five vehicles and 1.5 is fifteen. And a margin of 3 or more can
never fire, because the gap it has to beat cannot exceed the 3.0 clip; at margin 3 and at margin 6 the
rule never switches and holds the first green stage for the whole episode.
`varying-pressure.json` (margin 3) and `varying-pressure-margin6.json` (margin 6) are byte-identical
for exactly that reason, and both are kept in the repository as the evidence. The table uses the three
margins that can fire.

| Profile | fixed-long | fixed-short | PPO (trained on varying) | pressure margin 0.5 | margin 1 | margin 1.5 |
| --- | --- | --- | --- | --- | --- | --- |
| surge | 88.6 ± 0.9 | 71.3 ± 1.4 | 71.3 ± 1.4 | 110.3 | 111.7 | 121.0 |
| flip | 91.1 ± 3.9 | 77.2 ± 5.6 | 77.2 ± 5.6 | 116.1 | 134.9 | 140.7 |

## What the measurements say

1. **The learned policy still does not adapt.** Its numbers equal the fixed-short plan to the last decimal on both scenarios, and the saturation check shows why: the switch probability is 0.976 in every one of 640 sampled decisions, a constant, so the network is not reading its observations at all.
2. **The shortest fixed cycle is still the best controller tested.** It beats the 112 s plan on both
   scenarios (71.3 against 88.6 s on surge, 77.2 against 91.1 s on flip), which is the
   cycle-length effect again.
3. **A hand-written queue-pressure rule does worse, not better.** Extending the green while its own
   approaches carry the larger queue, at margins of 0.5, 1 and 1.5 (5, 10 and 15 vehicles), costs 39
   to 64 s per vehicle against the fixed short cycle. Adaptation here has to be very good to pay for
   the long greens it creates, and a simple rule is not.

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
python scripts/evaluate_all.py --seeds 1,2,3,4,5 --profiles surge,flip --controllers pressure --pressure-margin 0.5 --min-green 18 --out docs/results-data/varying-pressure-margin0p5.json
python scripts/evaluate_all.py --seeds 1,2,3,4,5 --profiles surge,flip --controllers pressure --pressure-margin 1 --min-green 18 --out docs/results-data/varying-pressure-margin1.json
python scripts/evaluate_all.py --seeds 1,2,3,4,5 --profiles surge,flip --controllers pressure --pressure-margin 1.5 --min-green 18 --out docs/results-data/varying-pressure-margin1p5.json
python scripts/evaluate_all.py --seeds 1,2,3,4,5 --profiles surge,flip --controllers pressure --pressure-margin 3 --min-green 18 --out docs/results-data/varying-pressure.json   # never fires: the degenerate case the text describes
python scripts/evaluate_all.py --seeds 1,2,3,4,5 --profiles surge,flip --controllers pressure --pressure-margin 6 --min-green 18 --out docs/results-data/varying-pressure-margin6.json
python scripts/saturation_check.py --checkpoint checkpoints/ppo-varying.pt --min-green 18 --profiles surge,flip
```
