# Implementation report

Intelligent adaptive traffic signal control with multi-agent reinforcement learning, studied in
simulation. This report covers what was built, how it was evaluated, what the measurements show, and
what the limits are. Every number here comes from a run that is reproducible with the commands in the
last section.

## 1. What the project set out to do

Four signalised intersections in a 2 x 2 grid, one learning agent per junction, one shared policy,
with the agents observing their own approaches and selected neighbouring queues. The aim was to
compare a learned controller against a fixed-time plan on waiting time, queue length, throughput and
travel time, and to explain what the learned policy responds to.

## 2. System architecture and environment

SUMO simulates the vehicles and signal programs. At each decision interval, the TraCI environment
returns one observation and a legal-action set per junction. The selected controller proposes one
action per junction, the environment applies the signal timing rules and computes rewards, and the
evaluation scripts summarize SUMO trip records and sampled queues. The XAI scripts replay trained
policies and use the resulting decision observations as explanation inputs.

**Network.** Four four-way junctions 400 m apart, two lanes per direction at 50 km/h, eight external
entry and exit legs. The network and its signal programs are committed, so nothing has to be
regenerated to run the project. `net/build_network.py` regenerates both and checks every movement.

**Signal stages.** Each junction runs four green stages, each followed by a 3 s yellow clearance:

| Stage | Movements served |
| --- | --- |
| 0 | north-south through and right |
| 1 | north-south left |
| 2 | east-west through and right |
| 3 | east-west left |

Every turn movement is served in exactly one stage, and no stage mixes conflicting approaches; the
build script fails if either invariant breaks.

**Agents.** Four, one per junction, with their own observations and actions. One policy is shared
across all four, so the same parameters read each junction's observation and produce that junction's
action.

**Observation, 17 values per agent.** Queue length and accumulated waiting time on each of the four
approaches (8), the current green stage as a one-hot vector (4), elapsed green time (1), and the
queues on the two neighbouring links in and out of the junction (4).

**Action, 2 values.** Keep the current green stage, or request the next one. `legal_actions()` masks
the switch until the minimum green has elapsed.

**Safety, enforced independently of the policy.** A green lasts at least the minimum green; every
switch passes through the 3 s clearance; stages only run in cycle order; a green is forced to switch
at the maximum green, which is also the duration written into the program, so the simulator enforces
the ceiling even if a controller stops asking.

**Reward.**

    R_t = -(alpha * waiting + beta * queue + switch cost)

with the waiting term the mean accumulated waiting time per vehicle on the junction's approaches
divided by 60 s, the queue term the mean halting vehicles per approach lane divided by 10 vehicles,
and the switch cost a constant charged for switching stage in that interval (zero in the first
experiments, 0.3 and 1.5 in the second attempt).

**Demand.** Seven profiles are defined in `rltsc/config.py`; six run on this grid and `coupled`
belongs to the 150 m network of section 13. Demand is generated from the seed before the simulation
starts, so every controller sees identical traffic for a given seed:

| Profile | Offered flow |
| --- | --- |
| low | 480 veh/h |
| moderate | 1200 veh/h |
| heavy | 2400 veh/h |
| asymmetric | 2000 veh/h, 1600 of them on the east-west corridor |
| surge | 800 veh/h, 2400 for 320 s in the middle, then 800 |
| flip | 2120 veh/h, the heavy direction swapping at 450 s |
| coupled | 1900 veh/h, uneven per entry (150 m network) |

**Measurements.** Mean waiting time and mean travel time from the simulator's per-vehicle trip
records, mean queue length from sampling the signalised approach lanes every decision interval, and
throughput from the trips finished inside the measured window. A 900 s episode is measured over its
last 600 s, so the numbers describe steady traffic rather than an empty grid.

## 3. Controllers and learning algorithms

| Controller | Description |
| --- | --- |
| fixed-time | every stage gets the same green time (25 s), a 112 s cycle |
| fixed-short | a fixed plan with a shorter green than the 25 s plan: 18 s in the second attempt (84 s cycle, the shortest the 18 s minimum green allows) and 12 s in the coupled study (60 s cycle) |
| minimum-cycle | the same thing as a three-line reference controller, used to identify degenerate policies |
| PPO | one shared actor-critic network, clipped objective, generalised advantage estimation, masked actions |
| DQN | one shared Q-network, replay buffer, target network, epsilon-greedy, masked behaviour and targets |

PPO collects trajectories from all four junctions using a shared actor and critic. The critic
estimates returns, and the actor updates with the clipped probability-ratio objective using
generalized advantage estimates. DQN stores local junction transitions in replay memory and learns
action values against a periodically updated target network. Both policies choose actions for each
junction separately and apply the same legal-action rules.

## 4. Evaluation method 1: paired multi-seed comparison

Every controller on every profile over five seeds, paired by seed so the traffic is identical.
Waiting time in seconds per vehicle, mean and standard deviation:

| Profile | fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 75.7 ± 3.2 | 45.6 ± 3.9 | 38.7 ± 2.6 |
| moderate | 78.5 ± 3.6 | 46.5 ± 1.7 | 41.5 ± 2.5 |
| heavy | 91.9 ± 3.7 | 62.9 ± 6.0 | 58.5 ± 3.9 |
| asymmetric | 86.7 ± 2.1 | 57.0 ± 1.4 | 50.1 ± 1.0 |

Both learned controllers beat the fixed plan everywhere, by 29 to 37 s per vehicle on these means (22
to 45 s across the twenty individual seed runs), far more than the seed spread. At a matched training
budget (110 episodes each) DQN waits less than PPO on all four
profiles: 6.9 s per vehicle on low, 5.1 s on moderate and 6.9 s on asymmetric, each with a paired t
above the 5-pair critical value of 2.776, and 4.4 s on heavy demand where t = 2.07 keeps it inside the
noise. An earlier version of this table compared a 100-episode DQN with a 110-episode PPO and read
the two algorithms as level; the tenth of a budget was enough to hide the difference, and on heavy
demand it also made DQN look far less stable than it is (18.8 s standard deviation, against 3.9 s at
the matched budget).

## 5. Evaluation method 2: coordination ablation

The same PPO recipe trained with the four neighbouring-queue entries zeroed. It reproduces the full
policy to the last decimal on all five seeds and all four profiles, and the check rules out a wiring
fault:

| Check | Result |
| --- | --- |
| does the environment switch work? | neighbour entries non-zero in 80 of 81 sampled states when enabled, 0 of 81 when disabled |
| how much do those entries move the full policy's switch probability? | mean 0.0004, largest 0.0030, decisions moved by more than 0.01: 0 of 240 |
| do the two independently trained policies agree? | 240 of 240 decisions identical |

So explicit coordination through neighbouring queues adds nothing measurable on this grid. The
plausible reasons: 400 m links mean queues rarely spill back across a junction at these demand levels,
the junctions are identical and share one policy, and the four stages already give every approach a
fair share of green.

## 6. Explainability

**Permutation importance.** Each of the 17 observation entries is shuffled across 250 real decisions,
20 times, and the change in the probability of switching is recorded. The current stage one-hot
dominates (0.0067 for stage 0), the queue and waiting entries follow at 0.001 and below, and the
neighbouring-queue entries sit at the bottom, consistent with the ablation.

**Integrated gradients.** On a congested decision the switch is attributed mainly to `waiting_south`
and `queue_south`; on a calm decision the current stage one-hot dominates and the approach queues are
empty. Both describe association, not causation.

**The caveat that matters.** The permutation importances are all close to zero because the policy is
saturated: it asks to switch in 100% of sampled decisions. That finding is the next section.

**What the explanations changed in the project.** Before running them the working reading of the
results was the flattering one: PPO beat the fixed-time plan by 28 s per vehicle at moderate demand
(76.34 to 47.95), the reward curve was rising, and the policy was described as learning when to
switch. The explanations were run to show why it switched, and they showed the opposite. Permutation
importance put the neighbouring-queue entries at the bottom (0.0004 mean change in switch
probability, largest 0.0030), integrated gradients attributed the decisions to the current-stage
one-hot and the served approach, and the switch probability was flat at 0.954 to 0.975 across every
state. Nothing in the state was deciding anything.

That result sent the project back to the environment three times: a positive switching cost (0.3,
then 1.5), a longer minimum green (18 s), and finally demand that changes inside the episode. It also
produced the check that settles the question, a three-line minimum-cycle controller, which reproduces
the learned policy to the last decimal on all four profiles and both seeds. The gain over the
fixed-time plan is real and it belongs to the short cycle, not to the learning. Without the
explanations the report would have claimed adaptation that a timer provides just as well, and the
course would have had a correct-looking result with the wrong explanation attached.

## 7. What the learned policies actually do

The trained PPO policy asks to switch in every decision: across 500 real decisions the switch
probability stayed between 0.954 and 0.975. The environment masks that request during the minimum
green and the clearance, so the behaviour is the shortest legal cycle. A three-line hand-written
controller reproduces its numbers exactly on all four profiles and both seeds, eight episodes out of
eight identical to the last decimal.

That means the gain over the fixed-time plan is the **cycle length**, not adaptation to traffic: the
112 s plan is far too long for this demand, and the shortest legal cycle is close to what an engineer
would pick.

**Second attempt.** Minimum green raised to 18 s, switching cost 0.3 and then 1.5, PPO retrained from
scratch each time, with both fixed baselines re-run under the same rules:

| Profile | fixed-long | fixed-short | PPO cost 0.3 | PPO cost 1.5 |
| --- | --- | --- | --- | --- |
| low | 82.49 | 67.53 | 67.53 | 67.53 |
| moderate | 76.34 | 62.34 | 62.34 | 62.34 |
| heavy | 95.51 | 83.82 | 83.82 | 83.82 |
| asymmetric | 81.51 | 69.29 | 69.29 | 69.29 |

Both retrained policies equal the fixed-short column to the last decimal. At the higher cost the
network's output is constant in every state (0.892 to 0.893), so it stopped reading the observations
altogether.

**Third attempt: demand that changes within the episode.** Every experiment above held demand
constant, so there was nothing for a policy to respond to. Two profiles now change inside the
episode: `surge`, where the east-west entries carry 500 veh/h each against 100 on the north-south
entries from 300 s to 620 s, and `flip`, where the heavy direction swaps at 450 s. PPO retrained on
both, five seeds, same rules:

| Profile | fixed-long | fixed-short | PPO trained on varying demand | queue-pressure rule |
| --- | --- | --- | --- | --- |
| surge | 88.6 ± 0.9 | 71.3 ± 1.4 | 71.3 ± 1.4 | 110.3 to 121.0 |
| flip | 91.1 ± 3.9 | 77.2 ± 5.6 | 77.2 ± 5.6 | 116.1 to 140.7 |

The learned policy is the fixed-short plan again, to the last decimal, with a constant switch
probability of 0.976 in all 640 sampled decisions. A hand-written queue-pressure rule, tested at three
margins (5, 10 and 15 vehicles), is 39 to 64 s per vehicle worse.

**Fourth attempt: an action space in which judgement pays.** Every attempt above kept the
keep-or-advance action set, in which a controller must serve each of the four stages in turn, so an
empty protected left turn still received the minimum green and a clearance. Three additions change
that: a third action that skips the next green stage (through the same 3 s yellow), four observation
entries holding the vehicles waiting to turn left on each approach, and a team-reward option that
mixes each junction's reward with the network's mean.

Five seeds, waiting time in s per vehicle, mean ± standard deviation (full table and the rows behind
it in appendix K and `docs/results-data/skip-sweep.json`):

| Profile | fixed-time | minimum cycle | skip-empty rule | PPO skip | DQN skip |
| --- | --- | --- | --- | --- | --- |
| low | 75.74 ± 3.18 | 45.57 ± 3.87 | **25.81 ± 1.75** | 45.57 ± 3.87 | 37.75 ± 2.91 |
| moderate | 78.53 ± 3.59 | 46.54 ± 1.72 | **32.03 ± 2.44** | 46.54 ± 1.72 | 35.15 ± 1.52 |
| heavy | 91.93 ± 3.74 | 62.95 ± 6.03 | **43.73 ± 2.13** | 62.95 ± 6.03 | 43.71 ± 2.73 |
| asymmetric | 86.71 ± 2.14 | 57.05 ± 1.37 | **39.63 ± 3.48** | 57.05 ± 1.37 | 43.35 ± 2.42 |

Skipping an empty protected left turn is worth 14.5 to 19.8 s per vehicle, so the environment now contains
a decision that depends on the state. A three-line rule reading the same observation takes it. PPO does
not: three variants (trained on moderate demand, trained on a four-profile mix, and with the team
reward) all never skip, and a counterfactual probe that replaces the skipped movement's demand moves
0.0% of their decisions. DQN, on the same environment and observation, skips 7.4% of its decisions and
moves 29.5% of them under the same probe, and beats the minimum cycle on all four profiles.

The reading the evidence supports is that the failure is in the learner rather than in the
environment: the decision exists, the information to make it is in the observation, and one of the two
methods finds it. The team reward, measured over eight seeds against the independent baseline, changes
nothing at all, because both policies sit on the minimum-cycle corner where a shared reward has no
behaviour to change (appendix L).

**The reading the evidence supports.** On this grid, at these demand levels, a short fixed cycle is
close to the best available control, and it stays that way when the demand varies within the episode.
Four learning runs with three reward settings landed on the same corner of the action space, and the
fixed-short plan alone recovers most of the gap (76.34 to 62.34 s at moderate demand).

## 8. Multi-agent framing

Four agents, each with its own 17-value observation and its own two-action set, sharing one set of
policy parameters.

**What is delivered, and what is not.** All four agents are in the system that runs: each owns one
junction, observes its own approaches plus the incoming and outgoing queues of its two neighbours, and
is rewarded on its own junction alone. What the default run does not do is let them behave
differently. One PPO policy is shared across all four, so identical observations produce identical
decisions: in the recorded episode the four agents were in different stages in 0 of 120 decision
instants, and switched 40 times each at the same instants. Four policies that are free to differ, each
trained on its own junction's reward, exist in the coupled-network experiment in section 13. That
experiment is a separate run with its own network and its own rewards; it is not what the default
command starts, and the page replays the shared-policy episode.

### Agent roles and responsibilities

**Role and responsibility.** Each agent is the signal controller of exactly one junction: `J00` is
responsible for J00's green stages, `J01` for J01's, `J10` for J10's and `J11` for J11's. Its
responsibility ends at its own stop lines. It decides, every 5 s, whether to keep the stage it is
serving or move to the next one; it is paid for its own junction's waiting term and queue term and for
nothing else; and it has no authority over a neighbour's signal, no access to a neighbour's internal
state, and no way to act outside the safety limits. The table below states the same thing per agent,
with what each one observes and what it decides.

| Agent | Owns | Sees (17 values) | Decides | Paid for |
| --- | --- | --- | --- | --- |
| `J00` | the signal program of junction J00 and nothing else | its own four approach queues, its own four approach waiting times, its own current stage (one-hot), its own green elapsed, and the incoming and outgoing queue of `J01` and `J10` | every 5 s: keep the green stage it is serving, or move to the next one | its own junction's waiting term and queue term |
| `J01` | junction J01 | the same layout, with `J00` and `J11` as its neighbours | the same two actions | its own junction |
| `J10` | junction J10 | the same layout, with `J00` and `J11` as neighbours | the same two actions | its own junction |
| `J11` | junction J11 | the same layout, with `J01` and `J10` as neighbours | the same two actions | its own junction |

No agent can touch another agent's signal, read another agent's internal state, or act outside the
safety limits: the environment masks any action that would break a minimum green, a clearance or a
conflicting stage, and each agent's action is applied to its own junction only.

**Why the four roles are identical, on purpose.** The four junctions are geometrically identical, run
the same eight-state program, and expose the same observation layout, so the roles are identical by
design and not by omission: there is nothing for one junction to own that another does not, and giving
them different observation layouts would only add parameters without adding information. What differs
between the agents is the traffic in front of them, and that is the input that separates their
decisions. Section 12 of this report and `decision-trace.md` show what happened when they were given
the same policy: the roles stayed identical and the behaviour did too. Making the roles genuinely
different needs the junctions to differ first: shorter links so queues spill back, demand that is not
symmetric, and per-junction rewards that price the spillback a junction causes.

The coupled-network study in section 13 is the other half of that answer: it builds the condition
under which the agents can actually block one another, and measures what happens.

The comparison in section 5 is a measurement of how they interact: with a shared policy and
independent observations, the agents make independent decisions, and on this grid independent
decisions are as good as any coordination the neighbouring observations could provide.
That is one of the listed outcomes of the brief (agents that make independent decisions within the
environment) and it is measured here rather than assumed.

The decision-level evidence is in `decision-trace.md`: one episode recorded at every decision
instant for all four agents, with each agent's observation, the policy's switch probability and the
action it took. It shows the architecture working as four separate decision-makers, and it also shows
what the learned behaviour does to them. Under the trained policy the four agents never diverged and
switched 40 times each, at the same instants, with the served approaches empty; under the
queue-pressure rule in the same episode they diverged in 75 of 120. Independent decision-makers, identical decisions: that is the finding, not a defect in the trace.

## 9. Limitations

- The learned controllers are not adaptive in this environment, and adding demand that changes within
  the episode did not change that. What would plausibly make adaptation pay: shorter links so queues
  spill back across junctions, a stronger asymmetric shift, more than four stages with protected
  movements that can be skipped, or a reward that charges the lost time of each clearance explicitly.
- The queue-pressure reference is a single simple rule at three margins, not a tuned controller, so
  its poor result bounds one design rather than all adaptive rules.
- Five seeds on the first comparison and three on the coupled network. On the five seeds DQN leads on
  low, moderate and asymmetric demand; on heavy demand its 4.4 s advantage is inside the seed noise,
  so the ranking there is not settled.
- Both learned controllers were trained for 110 episodes; the earlier 100-episode DQN made the two
  algorithms look level when the matched comparison puts DQN ahead on three of four profiles.
- The ablation was run on the saturated policy, so its conclusion holds for that policy; a policy
  that actually used its observations could behave differently.
- The coupled-network study (section 13) uses three seeds and a single coupling strength, 150 m, so
  its ranking of the three controllers that land within a second of each other is not settled.
- Everything is simulation. No field data, no calibration against a real junction.

## 10. Running it

```bash
python -m pip install -r requirements.txt
python scripts/check_environment.py                       # checks, 2.4 s
python -m rltsc.run --controller fixed --profiles low,moderate,heavy,asymmetric --seed 42
python -m rltsc.run --controller ppo --checkpoint checkpoints/ppo-moderate.pt --profiles low,moderate,heavy,asymmetric --seed 42
python scripts/evaluate_all.py --seeds 1,2,3,4,5          # the five-seed sweep
python scripts/explain.py                                 # both XAI methods for PPO
python scripts/explain_dqn.py                             # both XAI methods for DQN
python scripts/ablation_check.py                          # the ablation check
python scripts/check_numbers.py                           # the printed three-seed means against the rows
python -m rltsc.train --profile moderate --episodes 110    # retrain PPO, 1.4 s per episode (161 s for 110)
python -m rltsc.dqn --profile moderate --episodes 110 --duration 500
python -m rltsc.train --profiles surge,flip --episodes 110 --min-green 18 --switch-cost 0.3 --checkpoint checkpoints/ppo-varying.pt
python gui/build_page.py && python -m http.server 8000 --directory gui   # the replay page
```

The two timings in that block are wall-clock measurements on the single-vCPU machine described in the
README's timing note, not estimates: 2.4 s for the checks, and 1.4 s per training episode.

## 11. Where everything lives

| Path | Content |
| --- | --- |
| `net/` | network sources, generated network and signal programs, build script |
| `rltsc/` | environment, signal model, demand, controllers, PPO, DQN, metrics, entry points |
| `scripts/` | checks, evaluation sweep, explanations, ablation check, saturation check, the recording tools |
| `checkpoints/` | trained PPO and DQN policies, including the second attempt |
| `docs/` | this report, the thirteen appendix pages, the figures and the recordings |
| `docs/results-data/` | the raw rows behind every table: the multi-seed sweeps, the training logs, the coordination comparison and the state-dependence probes |
| `gui/` | the interactive replay page: `index.html`, the recorded `data.json`, and the two scripts that build them |
| `deck/` | the presentation deck: `slides.pptx`, `slides.pdf`, the build script and its two figures |
| `runs/` | generated per-episode output, not tracked |

**Scripts that are not in the one-command run.** `scripts/reproduce.py` calls most of the scripts; five
are called by nothing, and each of them produced a file that is committed:

| Script | What it produced |
| --- | --- |
| `scripts/plot_network.py` | `docs/network.png`, the drawing of the 2 x 2 grid that the README shows |
| `scripts/demo_two_agents.py` | `docs/demo-two-agents.mp4` |
| `scripts/demo_explanation.py` | `docs/demo-explanation.mp4` |
| `scripts/demo_two_agents_learned.py` | `docs/demo-two-agents-learned.mp4` |
| `scripts/capture_run.py` | frames of an episode from `sumo-gui`, written to `docs/frames` (not committed) |

`docs/demo.mp4` has no script that writes it end to end: the footage is frames drawn by
`scripts/render_run.py`, which needs no display, joined with ffmpeg, with the opening and closing
cards assembled separately.

**The interactive page.** `gui/index.html` replays one recorded episode for the three controllers side
by side: the same vehicles on the same demand pattern, one plate each for the fixed-time plan, PPO and
DQN, with play, pause, a scrubber and keyboard control. Each plate carries the network as it was
recorded, the stage each junction is serving and the queue on its approaches, and two live figures:
waiting time per vehicle present and vehicles queued per junction. Below the plates, four decisions the
PPO policy actually took are shown with the integrated-gradients attribution of the eight largest
observation entries for each. The page is one self-contained file with no libraries and no network
requests, and every number on it comes from a real recorded episode, not from the display code. To
open it:

```bash
python gui/build_page.py && python -m http.server 8000 --directory gui
```

then open http://localhost:8000/index.html. The built page is committed, so it also opens directly
from the repository.

## 12. Where the implementation stands, and what is left

This section is a status page, written so a reader can see what is finished and what is not without
reading the rest of the report.

**Built and working.**

| Piece | State |
| --- | --- |
| 2×2 grid with four signalised junctions, 400 m links | built, generated from `net/build_network.py` |
| Environment: per-junction observation, two actions, safety limits | built, `scripts/check_environment.py` passes |
| Six demand profiles, two of them changing inside the episode (`surge`, `flip`) | built |
| Controllers: fixed-time, fixed-short, minimum-cycle, queue-pressure, random, PPO, DQN | built |
| Training: PPO and DQN, 13 PPO checkpoints and 2 DQN checkpoints | built, `checkpoints/`: PPO for the moderate and varying-demand policies, the two second-attempt policies, the no-neighbours ablation policy, the coupled shared policy and its four per-junction policies, and the three skipping-action-space policies (`ppo-skip`, `ppo-skip-mixed`, `ppo-skip-mixed-team`); DQN for the moderate profile and for the skipping action space (`dqn-moderate`, `dqn-skip`) |
| Evaluation method 1: paired multi-seed comparison | built, `evaluate_all.py`, five seeds |
| Evaluation method 2: coordination ablation | built, `ablation_check.py` |
| Explainability: permutation importance and integrated gradients, for PPO and for DQN | built, two pages |
| Per-agent decision trace | built, `decision_trace.py`, `decision-trace.md` |
| Coupled network (150 m links), its demand profile, spillback reward and per-junction policies | built, `coupled-network.md` |
| Demonstration recordings | built, four: `demo.mp4` (33 s: fixed, PPO, DQN and an explanation), `demo-two-agents.mp4` (16 s: two agents on screen under the queue-pressure rule, then an evaluation run), `demo-explanation.mp4` (13 s: integrated gradients built up for one PPO decision) and `demo-two-agents-learned.mp4` (20 s: two agents under the learned DQN skipping policy, 73 of 180 decisions different) |
| Written report and thirteen appendix pages | built |
| Interactive replay page, three controllers, explained decisions | built, `gui/index.html` |
| Presentation deck, 14 slides, editable plus PDF | built, `deck/slides.pptx`, rebuilt by `python deck/build_deck.py` |

**Submission items to confirm.**

1. The team has four members.
2. The brief requires one shared Google Drive link with separate Phase 1, Phase 2 and Phase 3
   folders. The Phase 2 folder should hold the implementation report, source, results and demo.
   The Phase 3 folder should hold the final implementation, final report and remaining deliverables.

**What would strengthen the result rather than pad it.** A coupling strength shorter than 150 m, where
blocking would be the normal case rather than the exception, and a second seed set on the coupled
network. The matched training budget for DQN was on this list and is done, in section 4.

## 13. The coupled network: what interaction costs, and what it buys

Everything above runs on a grid whose junctions are 400 m apart, where a queue never reaches the
next junction. That makes the multi-agent question unanswerable: if no agent can hurt another, the
agents cannot have anything to coordinate about. This section reports a second network built to
answer it, with junctions 150 m apart, 1900 veh/h spread unevenly over the eight entries, most
traffic continuing straight, and an optional reward that charges each junction for the queue it
pushes onto its own outgoing links. Full detail, tables and reproduction commands are in
`coupled-network.md`.

**What interaction costs.** The queue-pressure rule, already the weakest hand-written rule on the
loose grid (40 to 72 s per vehicle worse than the short fixed plan), collapses on the coupled
network: 144.46 s per vehicle against 55.47 for the minimum cycle, with a mean queue 2.8 times as
long. A rule that looks only at its own approaches cannot see that it is pushing a queue into the
junction behind it, and at 150 m that queue arrives.

**What it buys, measured.** Nothing that the minimum cycle does not already give. Six controllers
were compared over three seeds: the fixed plan at 85.86 s per vehicle, a short fixed plan at 57.13,
the minimum cycle at 55.47, the pressure rule at 144.46, the shared PPO policy at 55.47 and four
per-junction PPO policies at 55.47. The learned policies land on the minimum cycle to the last
decimal again, and giving each junction its own policy with its own spillback weight changes the
weights without changing the behaviour.

**The four agents agree under every controller compared here.** Under the six controllers in this
study, on the coupled network, in every seed, the four junctions served different stages in 0.0% of
decision instants. The pressure rule is the only one of the six whose agents differ, at 87.9%, and it
is the worst of the six. Together with the trace finding in `decision-trace.md` (0 of 120 instants
under the PPO policy on the loose grid), this is one conclusion rather than two coincidences: with a
symmetric four-stage program and demand heavy enough that every approach always has vehicles,
"switch when the minimum green allows" is the same answer at every junction, and no amount of
per-junction reward weight changes an answer that is already optimal for the junction's own
objective.

**It is not a general law, and the counter-example is measured.** The same measure on the loose grid
gives 0.0% for the fixed plan, the minimum cycle and the PPO policy, and **100%** for the DQN policy
in all five seeds over 121 decision instants per episode: four junctions, four different stages, at
every instant. DQN is also the best controller on that grid at moderate demand, 41.47 ± 2.54 s per
vehicle against PPO's 46.54 ± 1.72, so four agents deciding independently is not a cost there.
Divergence measures independence, not quality: the pressure rule diverges 62.5% on the loose grid and
87.9% on this one and is the worst controller on both, DQN diverges 100% and is the best.

**Why it is still worth reporting.** The brief asks how the agents interact, cooperate, compete or
decide independently. This section answers it with measurements rather than assertions: they can
interact (89 s per vehicle of damage when a rule ignores it), they do decide independently (four
observations, four actions, 100% divergence under DQN on the loose grid, 88% under pressure here),
and under this program and this demand the PPO policy and the hand-written plans converge. A negative result about learning, documented with its numbers, is worth more than a
weak positive one, and it identifies the condition that would have to change for coordination to
pay: shorter links still, or demand high enough that blocking is the normal case rather than the
exception.
