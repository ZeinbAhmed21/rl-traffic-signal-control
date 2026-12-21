# Reinforcement Learning project: traffic signal control with a four-member team

Final report, Phase 2 and Phase 3.

Faculty of Computers and Information, Helwan National University.

| Team member | Student ID |
| --- | --- |
| ابراهيم حمدى ابراهيم محمد | 931230009 |
| زينب احمد انور خليل | 931230127 |
| احمد رجب صابر عبدالجليل | 931230026 |
| افنان محمد امين سعد | 931250541 |

| Project details | |
| --- | --- |
| Repository | https://github.com/ZeinbAhmed21/rl-traffic-signal-control |
| Simulation | SUMO 1.29, 2 x 2 grid, four signalised junctions |

This document is the implementation report followed by its appendices. The main report is the
argument; the appendices are the measurements it refers to, kept in full so every number in the
report can be traced to the run that produced it.


\newpage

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



## Appendix A: The coupled network: what changes when a queue reaches the next junction

The main study runs on a 2 x 2 grid whose junctions are 400 m apart. At the demand levels used
there, a queue never reaches the junction behind it, so no agent can hurt another one and there is
nothing for coordination to fix. This study builds the same grid with the junctions 150 m apart,
gives each junction a different load, and charges each junction for the queue it pushes onto its own
outgoing links. Everything else is the same: four agents, the same four-stage signal program, the
same safety rules, PPO as the learning method, waiting time as the measurement.

![coupled comparison](coupled-comparison.png)

## What was built

| Piece | Change from the main study |
| --- | --- |
| Network | `net/build_network.py --spacing 150` writes `grid2x2-short.net.xml` and its signal programs: same topology, junctions 150 m apart, external legs 112.5 m |
| Demand | new profile `coupled`: 1900 veh/h spread unevenly across the eight entries (400, 400, 400, 200, 200, 100, 100, 100), with 75% of vehicles biased towards continuing straight instead of turning out at the first exit |
| Reward | an optional spillback term, one weight per junction, charging the queued vehicles on the links leaving that junction |
| Policies | the shared policy, and one policy per junction trained with different spillback weights (0, 0.5, 1, 2) |
| Measurement | waiting time per vehicle, mean queue, and the share of decision instants in which the four junctions were serving different stages |

The four per-junction checkpoints are genuinely different networks: the largest weight difference
between any two of them is 0.56 to 0.59, and each was trained for 110 episodes.

## Results

Three seeds, 900 s episodes, measured over the last 600 s. Source: `docs/results-data/coupled.json`
(18 episodes: 6 controllers x 3 seeds, with the per-instant divergence share for each).

| Controller | Waiting time (s/veh) | Per seed | Mean queue | Instants where the four junctions differed |
| --- | --- | --- | --- | --- |
| fixed-time plan, 112 s cycle | 85.86 | 74.48 / 88.44 / 94.67 | 1.31 | 0.0% |
| fixed, 12 s green | 57.13 | 50.27 / 55.52 / 65.59 | 0.85 | 0.0% |
| minimum cycle | 55.47 | 51.45 / 51.55 / 63.41 | 0.82 | 0.0% |
| queue-pressure rule | 144.46 | 138.89 / 134.49 / 159.99 | 2.32 | 87.9% |
| PPO, one shared policy | 55.47 | 51.45 / 51.55 / 63.41 | 0.82 | 0.0% |
| PPO, one policy per junction | 55.47 | 51.45 / 51.55 / 63.41 | 0.82 | 0.0% |

## Finding 1: a controller that ignores what it pushes downstream actively hurts here

The queue-pressure rule switches a junction to whichever of its approaches is busier. On the loose
grid it was already the weakest of the hand-written rules, 40 to 72 s per vehicle worse than the
short fixed plan on the two varying-demand profiles. On the coupled network it is catastrophic:
144.46 s per vehicle against 55.47 for the minimum cycle, 2.6 times worse, and its mean queue is
nearly three times as long.

The mechanism is visible in the number, not inferred: at 150 m a queue that a junction does not
clear reaches the junction behind it, and a rule that only looks at its own approaches has no way to
know it is blocking the neighbour. Every switch it makes to serve its own busier approach pushes the
problem upstream. This is the argument for coordination in one measurement, and it is the reason the
coupled network was worth building: on the loose grid the same rule was merely mediocre, and the
question of whether interaction matters could not be answered.

## Finding 2: the four agents agree under every controller compared here

Under the six controllers in the table above, on this network, in every seed, the four junctions
served different stages in **0.0%** of decision instants. Not a small number: zero, for the fixed
plans, the minimum cycle, the shared policy, and the four per-junction policies with different
reward weights.

That is not a bug in the environment or in the measurement. The four junctions run the same program,
the demand is heavy enough that every approach always has vehicles waiting, and the shortest legal
cycle serves every approach at the same rate everywhere. When the correct action is "switch as soon
as the minimum green allows" at all four junctions, four independent agents will take that action at
the same instants, whether they share one network or have four different ones. The per-junction
policies differ in their weights and agree in what they do.

Read together with the main study, the two results are one conclusion rather than two coincidences.
On the loose grid the PPO policy sat on the minimum cycle and the trace showed 0 of 120 decision
instants with differing stages; here the same agreement appears under six controllers and survives
giving each junction its own policy and its own reward. Symmetry in the program, not a defect in the
learning, is what produces identical behaviour.

**How far that reaches, measured.** Agreement is what these controllers do on this program; it is not
what four independent agents have to do. The same measure on the loose grid, with the same code and
the same 121 decision instants per episode, gives 0.0% for the fixed plan, the minimum cycle and the
shared PPO policy, and **100%** for the DQN policy in all five seeds (`docs/results-data/divergence-symmetric.json`,
written by `python scripts/evaluate_coupled.py --network grid2x2 --profile moderate --controllers
fixed,min-cycle,pressure,ppo,dqn --seeds 1,2,3,4,5`):
four junctions serving four different stages at every instant of every episode. That policy is also
the best controller on that grid at moderate demand, 41.47 ± 2.54 s per vehicle against PPO's 46.54 ±
1.72, so its independence costs nothing there. DQN has no checkpoint on this network, which is why it
is not in the table above; the divergence comparison is on the loose grid.

**Divergence is independence, not quality.** The pressure rule diverges in 62.5% of instants on the
loose grid and 87.9% here, and it is the worst controller on both. DQN diverges in 100% on the loose
grid and is the best there. What separates them is not how often the agents disagree but whether the
disagreement does anything: the pressure rule's switches push a queue into the junction behind it,
DQN's serve the approach that is actually loaded. The lockstep result is real, and it is a property
of this program and of these policies rather than a general law about multi-agent control.

## What this means for the multi-agent requirement

The brief asks for a demonstration of how the agents interact, cooperate, compete or make
independent decisions. What this study establishes, with numbers:

- the agents **can** interact: on a network where a queue reaches the next junction, one junction's
  decisions change another's state, and a rule that ignores this loses 89 s per vehicle;
- the agents **do** decide independently: four separate observations, four separate actions, and a
  controller (pressure) in which they demonstrably take different actions 88% of the time;
- the learned agents **converge**: given this program and this demand, independent decision-making
  and one shared policy produce the same behaviour, and neither beats a three-line minimum cycle.

That is a negative result about learning, and it is documented as one rather than dressed up. It is
also a positive result about the environment: the coupling experiment shows the condition under
which coordination would start to matter, and it is not the condition the main study runs in.

## Limits

- Three seeds here against five in the main study; the spread is large (the fixed plan ranges over
  20 s per vehicle across seeds), so the ranking of the three near-identical controllers is not
  settled and is not claimed.
- One coupling strength: 150 m. A shorter spacing, or higher demand, would make blocking more
  frequent and could change the picture.
- The spillback weights were tried as 0, 0.5, 1 and 2 per junction. That is one family of settings,
  not a search.
- The pressure rule was not retuned for the coupled network; it is the same rule as in the main
  study, which is the point of the comparison, but a rule designed with downstream queues in view
  would do better.

## Reproduce

```bash
python net/build_network.py --spacing 150 --suffix=-short
python -m rltsc.train --profile coupled --network grid2x2-short --spillback 0,0.5,1,2 \
    --episodes 110 --checkpoint checkpoints/ppo-coupled.pt
python -m rltsc.train --profile coupled --network grid2x2-short --spillback 0,0.5,1,2 --per-agent \
    --episodes 110 --checkpoint checkpoints/ppo-coupled.pt
python scripts/evaluate_coupled.py --seeds 1,2,3 --out docs/results-data/coupled.json
python scripts/plot_coupled.py
```


## Appendix B: The four agents, decision by decision

Each junction is its own agent. Every 5 simulated seconds each of the four agents reads its
own observation vector, asks the same shared policy a question, and acts on its own answer.
Nothing in the loop forces them to agree: an agent can switch while its neighbour keeps
serving the same green, and the pressure rule below does exactly that.

Both traces come from the same episode settings as the report: `moderate` demand, seed
42, 900 s, plotted from 300 s so the demand is warm. Each run
records 480 individual decisions in the plotted window.

## The trained policy

![decision trace](decision-trace.png)

Top panel: the green stage each agent served, with a short grey gap for every yellow
clearance, and a black tick wherever that agent chose to switch rather than keep. Middle
panel: the policy's own probability of switching, asked separately for each junction at
each decision. The four probability curves sit exactly on top of each other, which is why
one colour is visible: at every decision instant the four agents held the same stage for the
same length of time and read the same queues, so the policy answered identically four times.
Bottom panel: vehicles queued at that junction's four approaches.

## The queue-pressure rule, same episode, same seed

![decision trace under the pressure rule](decision-trace-pressure.png)

This is the rule from `evaluation-comparison.md`: switch when the approaches that are
currently red are busier than the ones being served. It reads the same observation vector
and decides per junction with no shared policy.

## One decision instant, all four agents

At t = 400 s under the trained policy, each agent was asked at the same moment and
answered for itself:

| agent | stage | green held (s) | queue N/E/S/W | neighbour queue | action |
|---|---|---|---|---|---|
| J00 | 2 | 12 | 0/0/0/0 | 0 | switch |
| J01 | 2 | 12 | 0/0/0/0 | 0 | switch |
| J10 | 2 | 12 | 0/0/0/0 | 0 | switch |
| J11 | 2 | 12 | 0/0/0/0 | 0 | switch |

## Every switch the trained policy made

First 12 of 160 switch decisions in the plotted window:

| t (s) | agent | stage | green held (s) | queue N/E/S/W | neighbour queue |
|---|---|---|---|---|---|
| 310 | J00 | 0 | 12 | 0/0/0/1 | 0 |
| 310 | J01 | 0 | 12 | 0/0/0/0 | 0 |
| 310 | J10 | 0 | 12 | 0/0/0/0 | 0 |
| 310 | J11 | 0 | 12 | 0/0/0/0 | 0 |
| 325 | J00 | 1 | 12 | 0/0/0/1 | 0 |
| 325 | J01 | 1 | 12 | 0/0/0/0 | 0 |
| 325 | J10 | 1 | 12 | 0/0/0/0 | 0 |
| 325 | J11 | 1 | 12 | 0/0/0/0 | 0 |
| 340 | J00 | 2 | 12 | 0/0/0/0 | 0 |
| 340 | J01 | 2 | 12 | 0/0/0/0 | 0 |
| 340 | J10 | 2 | 12 | 0/0/0/0 | 0 |
| 340 | J11 | 2 | 12 | 0/0/0/0 | 0 |

## What the traces actually show

Two things, and the second one is the uncomfortable one.

**The architecture is four independent decision-makers.** Each junction has its own
observation, its own legal actions, and its own action every 5 s. The pressure rule shows
what independent decisions look like when the state drives them: the four junctions
diverged in 75 of 120 decision instants, switching J00 2, J01 2, J10 3, J11 1 times
in the window.

**The learned policy collapses them into lockstep.** Under PPO the four agents were in
different stages in 0 of 120 decision instants, and each of the four
switched 40 times at the same instants. The cause is visible in the
table above: the queue on the served approaches is at or near zero when the switch happens,
so the decision does not depend on the traffic at all. Each agent simply holds its green
for the minimum and then switches, and because the grid is symmetric and the policy is
shared, all four do it together. Mean queue per junction over the window: J00 0.5, J01 0.4, J10 0.3, J11 0.2 vehicles,
against J00 1.0, J01 1.3, J10 0.7, J11 1.1 under the pressure rule.

This is the same finding as `what-the-policy-learned.md` and `explainability.md`, reached
from the other end: a three-line minimum-cycle controller reproduces the learned policy
exactly, and the trace shows why. The neighbour queues are in the observation and the
attribution puts almost no weight on them, so the information needed for coordination is
available and unused.

For the project this means the agents demonstrably interact with the environment and decide
independently in code, but the behaviour they learned is not coordination. The pressure rule
is the comparison that shows what a state-driven, non-identical set of decisions looks like
in the same grid.


## Appendix C: Evaluation method 1: paired multi-seed comparison

5 seeds per profile (1, 2, 3, 4, 5), four demand profiles, three
controllers. Every controller gets the same vehicles for a given seed, so the seeds are paired.
900 s simulated, measured over the last 600 s. Values are mean and standard deviation over the
5 seeds.

Source: `docs/results-data/multiseed.json` (60 episodes: 3 controllers x 4 profiles x 5 seeds, written by
`python scripts/evaluate_all.py --seeds 1,2,3,4,5 --controllers fixed,ppo,dqn --out docs/results-data/multiseed.json`).
Every table in method 1, including the paired differences below, is computed from those rows.

## Mean waiting time [s per vehicle]

| Profile | fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 75.7 ± 3.2 | 45.6 ± 3.9 | 38.7 ± 2.6 |
| moderate | 78.5 ± 3.6 | 46.5 ± 1.7 | 41.5 ± 2.5 |
| heavy | 91.9 ± 3.7 | 62.9 ± 6.0 | 58.5 ± 3.9 |
| asymmetric | 86.7 ± 2.1 | 57.0 ± 1.4 | 50.1 ± 1.0 |

## All four measurements

| Profile | Controller | Queue [veh/lane] | Throughput [veh/h] | Travel time [s] |
| --- | --- | --- | --- | --- |
| low | fixed-time | 0.29 ± 0.02 | 452 ± 23 | 176.1 ± 3.6 |
| low | PPO | 0.17 ± 0.02 | 468 ± 26 | 145.6 ± 6.0 |
| low | DQN | 0.15 ± 0.01 | 464 ± 15 | 138.8 ± 4.4 |
| moderate | fixed-time | 0.76 ± 0.06 | 1122 ± 93 | 181.7 ± 4.0 |
| moderate | PPO | 0.44 ± 0.04 | 1120 ± 45 | 149.2 ± 2.0 |
| moderate | DQN | 0.39 ± 0.02 | 1138 ± 81 | 144.5 ± 2.7 |
| heavy | fixed-time | 1.90 ± 0.09 | 2239 ± 125 | 200.0 ± 4.5 |
| heavy | PPO | 1.29 ± 0.10 | 2239 ± 95 | 170.2 ± 7.2 |
| heavy | DQN | 1.20 ± 0.08 | 2262 ± 114 | 165.6 ± 4.9 |
| asymmetric | fixed-time | 1.43 ± 0.11 | 1960 ± 76 | 193.7 ± 3.1 |
| asymmetric | PPO | 0.93 ± 0.07 | 1936 ± 93 | 162.8 ± 1.8 |
| asymmetric | DQN | 0.81 ± 0.07 | 1946 ± 73 | 155.9 ± 2.0 |

## Is PPO better than DQN, or are they level?

Both were trained for 110 episodes. The first version of this page compared a 100-episode DQN
against a 110-episode PPO and found them level; with the budgets matched, the comparison changes.

Paired difference in waiting time, PPO minus DQN, one pair per seed, with the paired t statistic
(5 pairs, |t| below 2.776 means the difference is not distinguishable from seed noise):

| Profile | mean difference [s] | sd | t | reading |
| --- | --- | --- | --- | --- |
| low | +6.9 | 2.3 | +6.71 | DQN better |
| moderate | +5.1 | 3.6 | +3.16 | DQN better |
| heavy | +4.4 | 4.8 | +2.07 | level within seed noise |
| asymmetric | +6.9 | 1.4 | +11.00 | DQN better |

## What this says

Every learned controller beats the fixed-time plan on every profile, and the gap is far larger than the
seed spread: the learned controllers sit 29 to 37 seconds per vehicle below the fixed plan on these
means, while their own standard deviation over five seeds is a few seconds.

At a matched budget DQN waits less than PPO on all four profiles, and the difference is larger than
the seed noise on three of them: 6.9 s per vehicle on low, 5.1 s on moderate, 6.9 s on asymmetric,
each with a paired t well above the 2.776 threshold. On heavy demand the difference is 4.4 s with
t = 2.07, which is inside the noise, so the honest reading is "DQN leads on three profiles and is
level on the fourth".

That is a change from the first version of this page, and the cause is the training budget, not the
evaluation: the earlier DQN had 100 episodes against PPO's 110, and on heavy demand it was also far
less stable across seeds (standard deviation 18.8 s, against 3.9 s at the matched budget). A tenth of
the budget was enough to make the two algorithms look equal.

![comparison](comparison.png)

---

# Evaluation method 2: coordination ablation

The same PPO algorithm and training recipe, but with the four neighbouring-queue entries of the
observation zeroed, so each junction sees only its own approaches. 95 training episodes against 110
for the full policy, evaluated on the same five seeds and the same demand as everything above. The 20 episodes are in
`docs/results-data/ablation.json`; its waiting times equal the PPO rows of `docs/results-data/multiseed.json` exactly.
The three checks in the table below are printed by `scripts/ablation_check.py`, which writes no data file.

## Result

The ablated policy reproduces the full policy's waiting time to the last decimal on all five seeds
and all four profiles. That looked like a wiring fault, so it was checked directly with
`scripts/ablation_check.py`:

| Check | Result |
| --- | --- |
| A. does the environment switch work? | neighbour entries non-zero in 80 of 81 sampled states when enabled, 0 of 81 when disabled |
| B. how much do those entries move the full policy's switch probability? | mean change 0.0004, largest 0.0030, decisions moved by more than 0.01: **0 of 240** |
| B. same for the ablated policy | mean change 0.0001, largest 0.0004, 0 of 240 |
| C. do the two independently trained policies agree? | **240 of 240 decisions identical** |

So it is not a wiring fault. The trained policy gives the neighbouring-queue entries essentially no
weight, and two independent training runs converge to the same purely local rule, which is why the
ablation changes nothing.

## What this says

On this grid, explicit coordination through neighbouring queues adds nothing measurable. Each junction
does as well by looking only at its own four approaches. That is a real result about this
environment, and the plausible reasons are worth stating: the four junctions are 400 m apart, so at
these demand levels queues rarely spill back across a junction; the junctions are identical and share
one policy, so the best local rule is the same everywhere; and the four stages already give each
approach a fair share of green, which leaves little for a neighbour's queue to improve.

The caveat to carry into the report: this shows coordination is not needed *here*, not that
coordination never helps. A grid with shorter links, heavier demand or asymmetric layouts could still
benefit, and that would need its own ablation.

Reproduce:

```bash
python -m rltsc.train --profile moderate --episodes 95 --no-neighbours --checkpoint checkpoints/ppo-no-neighbours.pt
python scripts/evaluate_all.py --seeds 1,2,3,4,5 --controllers ppo-ablation --out docs/results-data/ablation.json
python scripts/ablation_check.py
```


## Appendix D: PPO against the fixed-time baseline

> **Read [what-the-policy-learned.md](what-the-policy-learned.md) with this page.** The learned
> policies ask to switch at every decision, which makes them the shortest legal cycle; a
> hand-written controller reproduces their numbers exactly. The measurements here are correct,
> the interpretation is not complete without that page.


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


## Appendix E: DQN against the fixed-time baseline and PPO

The shared PPO policy reproduces the shortest legal cycle. DQN exhibits a different signal pattern
on the loose grid. See [the coupled-network analysis](coupled-network.md) for the measured divergence.

Same environment, same observation, same two actions, same demand seeds as the PPO comparison, so
the three controllers see identical traffic. Waiting time in seconds per vehicle, 900 s simulated
and measured over the last 600 s. Source for every seed below:
`docs/results-data/seed42-44.json`, the same file as the PPO page.

## Waiting time

### Seed 42

| Profile | Fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 82.5 | 44.5 | 38.4 |
| moderate | 76.3 | 47.9 | 43.8 |
| heavy | 95.5 | 57.0 | 78.6 |
| asymmetric | 81.5 | 53.9 | 43.5 |

### Seed 43

| Profile | Fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 75.2 | 41.5 | 45.1 |
| moderate | 75.9 | 47.4 | 40.9 |
| heavy | 84.8 | 56.6 | 47.6 |
| asymmetric | 105.5 | 68.6 | 58.9 |

### Seed 44

| Profile | Fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 70.9 | 45.4 | 39.6 |
| moderate | 78.3 | 52.3 | 46.2 |
| heavy | 92.0 | 69.4 | 66.0 |
| asymmetric | 88.5 | 53.1 | 49.9 |

## All four measurements, seed 42

| Profile | Controller | Queue [veh/lane] | Throughput [veh/h] | Travel time [s] |
| --- | --- | --- | --- | --- |
| low | fixed | 0.32 | 486 | 184.9 |
| low | PPO | 0.17 | 462 | 147.7 |
| low | DQN | 0.16 | 462 | 139.9 |
| moderate | fixed | 0.71 | 1176 | 181.1 |
| moderate | PPO | 0.47 | 1158 | 151.8 |
| moderate | DQN | 0.42 | 1134 | 147.9 |
| heavy | fixed | 1.98 | 2310 | 206.2 |
| heavy | PPO | 1.15 | 2352 | 164.1 |
| heavy | DQN | 1.68 | 2202 | 190.3 |
| asymmetric | fixed | 1.32 | 1860 | 188.2 |
| asymmetric | PPO | 0.89 | 1800 | 159.2 |
| asymmetric | DQN | 0.72 | 1824 | 147.2 |

## What the numbers say

Averaged over the three seeds:

| Profile | Fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 76.2 | 43.8 | 41.0 |
| moderate | 76.8 | 49.2 | 43.7 |
| heavy | 90.7 | 61.0 | 64.1 |
| asymmetric | 91.9 | 58.6 | 50.7 |

Both learned controllers beat the fixed-time plan in every profile and on all three seeds. DQN is
now trained for the same 110 episodes as PPO; the earlier version of this page reported a
100-episode DQN, which made the two algorithms look level when they were not.

Where the two learned controllers separate is profile-dependent, and the honest summary is narrower
than "DQN is better":

- **moderate and asymmetric:** DQN waits less than PPO on all three seeds, and in the five-seed
  paired comparison in [evaluation-comparison.md](evaluation-comparison.md) the difference is
  outside seed noise on both (5.1 and 6.9 s per vehicle).
- **low:** DQN wins two of the three seeds (38.4 against 44.5, 39.6 against 45.4) and loses one
  (45.1 against 41.5); the five-seed paired difference there is 6.9 s in DQN's favour with
  t = 6.71, so the average favours DQN while a single seed can go the other way.
- **heavy:** the two swap places depending on which seeds are used. On seeds 42, 43 and 44 PPO
  averages 61.0 s against DQN's 64.1 s; on seeds 1 to 5 the same two checkpoints give DQN 58.5 s
  against PPO's 62.9 s, and that paired difference is inside the noise (t = 2.07). Heavy demand is
  the one profile where this page does not claim a ranking.

What holds everywhere: every learned controller waits less than the fixed-time plan, by 26.7 s per
vehicle at the smallest gap (heavy, DQN 64.1 against 90.7), and DQN does it with a simpler algorithm
and a much smaller network.

![training curve](training-dqn.png)

The curve is the 50-episode DQN run, not the 110-episode run whose checkpoint is evaluated above:
mean reward per decision for each episode (grey) and its 10-episode mean (orange). The 110-episode
run's per-episode log is not committed, so the figure has not been replotted for it.

## Reproduce

```bash
python -m rltsc.dqn --profile moderate --episodes 110 --duration 500
python -m rltsc.run --controller dqn --checkpoint checkpoints/dqn-moderate.pt \
    --profiles low,moderate,heavy,asymmetric --seed 42
```


## Appendix F: Second attempt: a realistic minimum green and a switching cost

The first learned policies turned out to be the shortest legal cycle, not adaptive controllers
([what-the-policy-learned.md](what-the-policy-learned.md)). This is the attempt to make the policy
state dependent, and its result.

## What changed

- minimum green raised from 10 s to 18 s, a realistic value for a junction of this size;
- a switching cost added to the reward, so a switch has to earn itself: 0.3 in one run and 1.5 in
  another, against a waiting term that typically sits between 0.1 and 0.3;
- two fixed baselines under the same rules: the old 25 s green plan (112 s cycle) and the shortest
  legal cycle (18 s green, 84 s cycle), which is what a degenerate policy would do.

PPO was retrained from scratch for 110 episodes on the moderate profile for each switch cost.

## Waiting time, s per vehicle, seed 42

These four columns are single-seed output of `python -m rltsc.run` (see Reproduce) and of the saturation
check. They are not committed as rows in `docs/results-data/`: `evaluate_all.py` has no entry for the two
second-attempt checkpoints, so this table has no data file behind it.

| Profile | fixed-long | fixed-short | PPO cost 0.3 | PPO cost 1.5 |
| --- | --- | --- | --- | --- |
| low | 82.49 | 67.53 | 67.53 | 67.53 |
| moderate | 76.34 | 62.34 | 62.34 | 62.34 |
| heavy | 95.51 | 83.82 | 83.82 | 83.82 |
| asymmetric | 81.51 | 69.29 | 69.29 | 69.29 |

## Result

Both retrained policies are the minimum-cycle controller again. Their numbers equal the fixed-short
column to the last decimal on every profile, and the saturation check shows why:

| Policy | P(switch) across 640 decisions | switch preferred |
| --- | --- | --- |
| PPO, switch cost 0.3 | min 0.879, median 0.985, max 0.986 | 100% |
| PPO, switch cost 1.5 | 0.892 to 0.893 | 100% |

At the higher cost the network's output is not merely saturated, it is constant: the same switch
probability in every state, which means it stopped reading the observations at all.

## What this says

Raising the minimum green and pricing the switch did not produce judgement, and the honest reading is
the one the evidence supports: **in this environment the shortest legal cycle is close to the best
available policy, so there is very little state-dependent advantage to find.** Two signals support
that rather than contradicting it:

- the fixed-short plan alone recovers most of the gap to the learned controllers (76.34 to 62.34 s at
  moderate demand), so most of the original gain was cycle length;
- three different learning runs, with three different reward settings, all arrived at the same corner
  of the action space instead of at a subtle policy.

The report should therefore not claim adaptive control on this grid. What it can claim, and defend:
the learned controllers match the best fixed plan for this demand, the comparison isolates why, and
the environment as configured rewards short cycles more than it rewards judgement.

## What would actually test adaptation

The environment has to contain something to adapt to. Any of these would do it, none is done here:

- demand that changes over time within an episode, so the right cycle length is not constant;
- a strongly asymmetric layout where one approach saturates while another is empty;
- shorter links, so queues spill back across junctions and coordination starts to matter;
- a reward that charges for lost time at every clearance explicitly, rather than through a constant
  per-switch cost.

## Reproduce

```bash
python -m rltsc.train --profile moderate --episodes 110 --min-green 18 --switch-cost 0.3 --checkpoint checkpoints/ppo-v2.pt
python -m rltsc.train --profile moderate --episodes 110 --min-green 18 --switch-cost 1.5 --checkpoint checkpoints/ppo-v2-cost1p5.pt
python scripts/saturation_check.py --checkpoint checkpoints/ppo-v2.pt --min-green 18
python -m rltsc.run --controller min-cycle --min-green 18 --profiles low,moderate,heavy,asymmetric --seed 42
```


## Appendix G: Time-varying demand: the test the proposal actually asked for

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


## Appendix H: Explaining the PPO policy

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


## Appendix I: Explaining the DQN policy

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


## Appendix J: What the learned policy actually does

This page exists because a measurement changed the interpretation of the comparison, and the
numbers in [results-ppo.md](results-ppo.md) and [results-dqn.md](results-dqn.md) have to be read
together with it. The measurements themselves are correct. What they mean is not what they first
appeared to mean.

## The measurement

The trained PPO policy asks to switch in **every** decision sampled: across 500 real decisions taken
under moderate and heavy demand, the probability of switching stayed between 0.954 and 0.975, and the
preferred action was switch in 100% of them. The environment masks that request during the minimum
green and during a clearance, so the effective behaviour is: switch at the earliest legal moment,
every time.

That is the shortest cycle the safety rules allow: a 10 s minimum green, a 3 s clearance, so 13 s per
stage and a 52 s cycle.

## The test

If that reading is right, a hand-written controller with no learning at all, which simply asks to
switch every time, must reproduce the learned policy exactly. `MinimumCycleController` in
`rltsc/controllers.py` is three lines. Waiting time in seconds per vehicle (rows: `docs/results-data/seed42-44.json`,
which also holds seed 44, where the two are identical as well):

| Seed | Profile | PPO policy | Hand-written minimum cycle | |
| --- | --- | --- | --- | --- |
| 42 | low | 44.49 | 44.49 | identical |
| 42 | moderate | 47.95 | 47.95 | identical |
| 42 | heavy | 57.02 | 57.02 | identical |
| 42 | asymmetric | 53.95 | 53.95 | identical |
| 43 | low | 41.53 | 41.53 | identical |
| 43 | moderate | 47.35 | 47.35 | identical |
| 43 | heavy | 56.62 | 56.62 | identical |
| 43 | asymmetric | 68.63 | 68.63 | identical |

8 of 8 episodes are identical to the last decimal. The learned policy and the
three-line controller are the same controller.

## What it means

The gain the learned controllers show over the fixed-time plan, 29 to 37 seconds per vehicle on the
five-seed means, comes
from the **cycle length**, not from adapting to traffic. The fixed plan uses a 112 s cycle, which is
far too long for this demand; the learned policy uses the shortest cycle the rules permit, which is
close to what a traffic engineer would pick for light demand. That is a real improvement in the
measurements and a real finding, but it is not evidence that the policy has learned to respond to
traffic, and the report must not claim that it has.

It also explains the other results:

- the coordination ablation changed nothing, because a controller that ignores its observations has
  nothing to coordinate;
- the permutation importance of every observation entry is close to zero, because the decision is
  saturated and no input can move it;
- DQN landed in the same place from a different algorithm, which is what happens when the best
  available strategy is a corner of the action space rather than a subtle policy.

## Why it happened

The reward has no cost for switching, and the minimum green is 10 s, so a shorter cycle always
reduces waiting time in this setting. The agent found that corner of the action space and stayed
there. Nothing in the environment pushed it back towards a policy that looks at the queues.

## What to change before the report claims adaptation

1. Add a switching cost to the reward, or charge for lost time at every clearance, so a short cycle
   is no longer free.
2. Raise the minimum green to a realistic 15 to 20 s, which removes the degenerate corner entirely.
3. Compare against a short fixed cycle as well as the 112 s plan, so the comparison isolates
   adaptation from cycle length.

Until one of those is done, the honest statement about the learned controllers is: they match the
shortest legal cycle and beat a badly tuned fixed plan, and their behaviour is not state-dependent.

## Reproduce

```bash
python scripts/explain.py
python -m rltsc.run --controller min-cycle --profiles low,moderate,heavy,asymmetric --seed 42
```


## Appendix K: Stage skipping: an action space where judgement is worth something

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


## Appendix L: Coordination: a team reward against independent rewards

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


## Appendix M: The requirements, one by one, against the files

The course document asks for a set of components in Phase 2 and Phase 3. This page takes
each one and names the file that carries it, so a reader can open the file instead of
taking the report's word for it. Everything below is implemented in this repository and
was run from it; the commands are in the reproduction section of the report and in the
README.

## A. Multi-agent system

| Requirement | Where it is |
| --- | --- |
| At least two intelligent agents interacting with the environment | Four agents, one per junction, in `rltsc/env.py`; the environment exposes `agents`, `step`, `reset` and per-agent observations, rewards and legal actions |
| The role and responsibility of each agent | `docs/final-report.md` section 2 and 3: one agent per signalised junction, responsible for that junction's green stages only, with no authority over its neighbours |
| State space, action space and reward function per agent | `rltsc/env.py` (`observation_layout`, `action_size`, `legal_actions`, `_reward`), `rltsc/signals.py` (the stage program and the safety limits), summarised in `docs/final-report.md` section 2 |
| How the agents interact, cooperate, compete or decide independently | `docs/coupled-network.md` (interaction through spillback, measured), `docs/results-coordination.md` (a shared team reward against independent rewards, measured), `docs/results-data/divergence-symmetric.json`, written by `scripts/evaluate_coupled.py` and reported in `docs/coupled-network.md` (four junctions serving different stages in 100% of decision instants under the learned DQN policy, 0% under the shared PPO policy) |

## B. Reinforcement learning techniques

| Requirement | Where it is |
| --- | --- |
| At least two RL techniques | PPO in `rltsc/ppo.py` with the shared actor-critic in `rltsc/policy.py`; DQN in `rltsc/dqn.py` |
| The implementation of each technique and its role | `docs/final-report.md` section 3, `docs/results-ppo.md`, `docs/results-dqn.md` |
| A comparison based on performance | `docs/evaluation-comparison.md` (the five-seed paired sweep), `docs/results-skip.md` (both techniques under the skipping action space) |

## C. Evaluation methods

| Requirement | Where it is |
| --- | --- |
| At least two evaluation methods | (1) the paired multi-seed comparison in `scripts/evaluate_all.py` with the statistics in `scripts/paired_stats.py`; (2) the coordination ablation in `scripts/ablation_check.py`; plus the saturation and counterfactual probes in `scripts/saturation_check.py` and `scripts/state_dependence.py` |
| Quantitative results and the significance of each method | `docs/evaluation-comparison.md` (rows: `docs/results-data/multiseed.json`, `ablation.json`) and `docs/results-coordination.md` (rows: `coordination-8seed.json`); see the table-by-table list under section 3 for the rest |

## D. Explainable AI

| Requirement | Where it is |
| --- | --- |
| At least two XAI methods | Permutation feature importance (`scripts/explain.py`, `scripts/explain_dqn.py`) and integrated gradients on recorded decisions (`scripts/explain.py`, `scripts/decision_trace.py`) |
| Used on actual agent decisions | Every explanation is computed from decisions the committed policies took in a real SUMO episode; `docs/decision-trace.md` prints the decision and its attribution |
| How the explanations improve interpretability | `docs/explainability.md`, `docs/explainability-dqn.md`, and the plain-language reading in `docs/what-the-policy-learned.md` |

## 1. Implementation report

| Section the document asks for | Where it is |
| --- | --- |
| Project overview and objectives | `docs/final-report.md` section 1 |
| System architecture | section 2, with `docs/network.png` |
| Description of the implemented agents | section 3 |
| Explanation of the two RL techniques | section 3 |
| Description of the evaluation methods | sections 4 and 5 |
| Description of the two XAI methods | section 6 |
| Current progress and remaining work | section 12, "Where the implementation stands, and what is left" |

The submitted PDF, `docs/final-report.pdf`, is built from `docs/final-report.md` by
`scripts/build_report.py`.

## 2. Source code

| Requirement | Where it is |
| --- | --- |
| Complete source code for the implemented components | `rltsc/` (environment, controllers, PPO, DQN, metrics), `scripts/` (every experiment and figure), `net/` (the network and its programs), `gui/`, `deck/` |
| Clearly organised files and folders | `docs/final-report.md` section 11, "Where everything lives" |
| Instructions for running the project | README "Installation" and "Run the whole project in one command" |
| Required libraries and dependencies | `requirements.txt`, pinned; `scripts/check_environment.py` verifies them |

## 3. Experimental results

| Requirement | Where it is |
| --- | --- |
| Evaluation results for the implemented techniques | `docs/results-ppo.md`, `docs/results-dqn.md`, `docs/results-v2.md`, `docs/results-varying-demand.md`, `docs/results-skip.md` |
| Comparison tables and graphs | `docs/evaluation-comparison.md`, `docs/comparison.png`, `docs/coupled-comparison.png`, `docs/training.png`, `docs/training-dqn.png` |
| Evidence of the agents' interaction and decision-making | `docs/coupled-network.md`, `docs/decision-trace.md`, `docs/results-coordination.md`, `docs/results-skip.md` |
| Examples of the explanations | `docs/importance.png`, `docs/importance-dqn.png`, `docs/attribution.png`, `docs/attribution-dqn.png`, `docs/explanation-panel.png`, and the replay page's explanation panel |

Which committed file each table in `docs/` was built from:

| Page | Rows behind its tables |
| --- | --- |
| `docs/evaluation-comparison.md` | `docs/results-data/multiseed.json` (method 1), `docs/results-data/ablation.json` (method 2 sweep) |
| `docs/results-ppo.md`, `docs/results-dqn.md`, `docs/what-the-policy-learned.md` | `docs/results-data/seed42-44.json` |
| `docs/coupled-network.md` | `docs/results-data/coupled.json`, `docs/results-data/divergence-symmetric.json` |
| `docs/results-varying-demand.md` | `docs/results-data/varying.json`, `varying-pressure-margin0p5.json`, `varying-pressure-margin1.json`, `varying-pressure-margin1p5.json`, and `varying-pressure.json` with `varying-pressure-margin6.json` (the degenerate margins 3 and 6, byte-identical) |
| `docs/results-skip.md` | `docs/results-data/skip-sweep.json`, `state-dependence-skip-mixed.json`, `state-dependence-dqn-skip.json`, `state-dependence-ppo.json`, the `*-training.csv` files |
| `docs/results-coordination.md` | `docs/results-data/coordination-8seed.json`, `coordination-stats.json`, the two team training curves |

Not backed by a data file, and said so on the page: the seed-42 table in `docs/results-v2.md` (the
second-attempt checkpoints are not wired into `evaluate_all.py`, so those four columns come from
`python -m rltsc.run` and are not committed as rows). The tables in `docs/explainability.md`,
`docs/explainability-dqn.md` and `docs/decision-trace.md` are written directly into those pages by
`scripts/explain.py`, `scripts/explain_dqn.py` and `scripts/decision_trace.py`; they are
regenerated, not read from a rows file. The three-line printout of `scripts/ablation_check.py` is
likewise a script output. The multiseed, coupled, divergence, varying, ablation and seed42-44 files were regenerated
from the committed checkpoints with the commands on each page and reproduce every printed figure.

Every figure is drawn by a script in `scripts/`.

## 4. Demonstration

| Requirement | Where it is |
| --- | --- |
| A working demonstration of the system | `gui/index.html` (an interactive replay of a recorded episode for three controllers), `scripts/reproduce.py` (the whole pipeline in one command) |
| Demonstration of at least two agents | `docs/demo-two-agents-learned.mp4` (20 s, 120 frames, one per decision), made by `scripts/demo_two_agents_learned.py`: it runs the learned DQN policy with stage skipping and records two junctions deciding for themselves, which take different actions in 73 of 180 decisions |
| Demonstration of the two RL techniques | `docs/demo.mp4` (fixed time, PPO and DQN on the same traffic, then an explanation of one decision) |
| Demonstration of the evaluation and XAI components | `docs/demo-explanation.mp4` (`scripts/demo_explanation.py`), the evaluation figures, and the replay page's explanation panel |

## 5. What is not in this repository

The team has four members. The contributions table and the single Google Drive link with
the three phase folders are team administration, not code: they are assembled by the team
outside this repository.
