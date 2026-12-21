# Intelligent Adaptive Traffic Signal Control

Using Multi-Agent Reinforcement Learning and Explainable AI

A Reinforcement Learning course project, studied entirely in simulation: four connected signalized intersections in a 2 x 2 SUMO road grid, one reinforcement learning agent per junction, and an analysis of what the learned policies respond to.

## Overview

Urban congestion causes avoidable waiting, travel delays, and inefficient use of road space. Fixed-time signals cannot reliably adapt to changing arrival patterns, and optimizing one intersection on its own can push queues into its neighbours. This project learns signal control for a small network, explains what the learned policies respond to, and tests whether they beat a fixed-time plan. Whether coordination between the junctions helps is measured rather than assumed, and on this grid it does not: the neighbouring observations carry no weight, and the coupled-network study is where they would.

## Control loop

Sense, decide, enforce, learn, explain. Python and TraCI read per-approach traffic measurements from SUMO, each agent chooses an action at fixed decision intervals, the signal controller enforces safety rules, a reward is computed, and the trained policy is later analyzed with feature attribution.

## RL formulation

| Element | Definition |
| --- | --- |
| Agent | One traffic-light controller at each intersection (four agents). |
| State | Per-approach queue length and waiting time, current phase, elapsed green time, and selected neighbouring queues. |
| Action | Maintain the current allowed green phase, or request the next legal phase at a decision boundary. |
| Reward | R_t = -(alpha * W_t + beta * Q_t + switch cost), where W_t is the waiting time over the interval and Q_t is the queue length. Terms are normalized, alpha and beta are both 1 in the main study, and the switch cost is 0 there and 0.3 or 1.5 in the second attempt. |
| Policy | Parameter-shared PPO (Proximal Policy Optimization): one set of parameters, with observations and actions kept intersection-specific. |
| Safety constraints | Minimum green durations, yellow transitions, and non-conflicting phase sequences are enforced independently of the learned policy. |

## Coordination

Each agent acts on its own observations and also receives the incoming and outgoing queues of its two neighbours. Parameters are shared across the four agents, and each agent is paid for its own junction's waiting and queue terms, not for network-wide performance. On this grid the trained policy gives the neighbour entries no weight: removing them moves no decision, and a policy trained without them reproduces the full one (see the ablation under Evaluation). The coupled-network study is the setting where those entries could matter, because there the links are short enough for a queue to reach the next junction.

## Explainable AI

Permutation feature importance measures how shuffling each observation changes the PPO switch probability or the DQN Q-value margin. Integrated gradients attributes the chosen action score on recorded decisions from both controllers. Run `python scripts/explain.py` and `python scripts/explain_dqn.py` to regenerate the explanations.

## Read this before the results

PPO reduced waiting against the 25-second fixed-time plan. In the published experiments,
the [PPO analysis](docs/what-the-policy-learned.md) shows that it asks to switch at every legal
opportunity. That yields the shortest legal cycle, and a hand-written
three-line controller reproduces its numbers exactly on all four profiles and both seeds. The gain is
the cycle length, not adaptation to traffic.

Demand that changes inside the episode (a mid-episode surge on one corridor, and a scenario where the
heavy direction flips) does not change it either: the retrained policy equals the fixed-short plan
again, and a hand-written queue-pressure rule is 40 to 72 s per vehicle worse
([results-varying-demand.md](docs/results-varying-demand.md)).

A second attempt with a realistic 18 s minimum green and a switching cost of 0.3 and then 1.5
([results-v2.md](docs/results-v2.md)) collapsed to the same place: both retrained policies equal the
shortest legal fixed cycle to the last decimal, and at the higher cost the network's output is
constant in every state. The reading the evidence supports is that on this grid the shortest legal
cycle is close to the best available policy, so there is little state-dependent advantage to find.
The numbers below are correct; the interpretation has to include those two pages.

**A fourth attempt changed the action space instead of the reward**, and its result is different in
kind. A third action lets a controller skip the next green stage, four observation entries say whether
the protected left turn it would serve has anyone waiting, and the reward can be mixed with the
network's mean. Skipping an empty left turn is then worth 14.5 to 19.8 s per vehicle, and the learned
policies part company: PPO still never skips (0.0% of decisions, and a counterfactual probe moves none
of them), while DQN skips 7.4% and moves 29.5% under the same probe, beating the minimum cycle on all
four profiles. [results-skip.md](docs/results-skip.md) has the table and the reading: the failure is in
the learner, not in the environment. [results-coordination.md](docs/results-coordination.md) reports the
team-reward comparison, which changes nothing at all for the reason that neither policy reads its
neighbours.

## The interactive replay page

[`gui/index.html`](gui/index.html) is a working page, not a figure: it replays one recorded episode
for the fixed-time plan, PPO and DQN side by side. The same vehicles run on three plates, with
play/pause, a scrubber and keyboard control, live waiting time per vehicle and queue per junction on
each plate, and a panel that explains four decisions the PPO policy actually took, with the
integrated-gradients attribution behind each one. It is one self-contained file: no libraries, no
network requests, and every number on it comes from a real SUMO episode recorded into
`gui/data.json`.

```
python gui/build_page.py && python -m http.server 8000 --directory gui
```

Then open http://localhost:8000/index.html. The page is committed, so it also opens by
double-clicking `gui/index.html`; the command above rebuilds it from the recorded data and serves it.

## The presentation deck

[`deck/slides.pptx`](deck/slides.pptx) is the fourteen-slide talk for this work, with the same numbers
as the report and speaker notes on every slide; `deck/slides.pdf` is the same deck for handing in.
It is generated by `deck/build_deck.py` (python-pptx), so a number that changes in the report is
changed in one place in the script. `deck/source-notes.txt` gives the report file behind every figure
on a slide, and `deck/README.md` gives the rebuild command.

## The demonstration recordings

Four short recordings are in `docs/`, and the repository also holds the script that makes each one:

| File | Length | What it shows | Made by |
| --- | --- | --- | --- |
| `docs/demo.mp4` | 33 s | the same traffic under the fixed-time plan, PPO and DQN, then an explanation of one decision | frames drawn by `scripts/render_run.py`, joined with ffmpeg; the opening and closing cards were assembled separately, so no committed script writes this file end to end |
| `docs/demo-two-agents.mp4` | 16 s | two junctions, J00 and J10, deciding separately under the queue-pressure rule, then an evaluation run | `scripts/demo_two_agents.py` |
| `docs/demo-explanation.mp4` | 13 s | integrated gradients built up entry by entry for a decision the PPO policy actually took | `scripts/demo_explanation.py` |
| `docs/demo-two-agents-learned.mp4` | 20 s | two junctions deciding separately under the learned DQN policy with stage skipping, each frame drawn from the running simulation with both agents' choices on screen, one frame per decision over the 600 s the episode is measured; they take different actions in 73 of 180 decisions | `scripts/demo_two_agents_learned.py` |

`scripts/capture_run.py` is the other recording tool: it captures frames of an episode from `sumo-gui`
into `docs/frames`, which is not committed. The two `demo_*.py` scripts and `capture_run.py` need
ffmpeg, and `capture_run.py` also needs a display, so the recordings are committed and none of that
is needed to watch them.

## Evaluation plan

Learned control is compared with a fixed-time schedule under identical network layouts, demand profiles, and evaluation seeds. The scenarios cover low, moderate, heavy, and directionally asymmetric traffic.

| Metric | Measurement | Desired trend |
| --- | --- | --- |
| Waiting time | seconds per vehicle | lower is better |
| Queue length | vehicles | lower is better |
| Throughput | completed trips per hour | higher is better |
| Travel time | seconds per trip | lower is better |

Results are reported as mean and variability across repeated random-seed evaluations. A controlled ablation removes the neighbouring observations to test whether coordination adds measurable value.

## Stack

SUMO, TraCI, Python, PyTorch (PPO and DQN), NumPy and matplotlib.

## Installation

Use 64-bit Python 3.10-3.13. On Windows, run the following from the project folder in PowerShell:

```bash
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux or macOS, create the environment with `python3 -m venv .venv` and activate it with
`source .venv/bin/activate` before installing. The pinned SUMO wheel supplies the simulator.
Check that Python can find it:

```bash
python -c "from rltsc.env import find_sumo_binary; print(find_sumo_binary())"
```

## Run the whole project in one command

```bash
python scripts/reproduce.py --quick --skip-network  # checks, five-seed comparison, both explanations, the ablation, the report
python scripts/reproduce.py                         # also rebuilds the networks, retrains, and runs the coupled study and the decision trace
```

Both modes rebuild `docs/final-report.md` and then `docs/final-report.pdf`. The PDF step needs Pandoc
and wkhtmltopdf on PATH; without them the script writes the markdown and says the PDF was skipped. The
committed `docs/final-report.pdf` is the output of that step, so rebuilding it from a clone gives the
same document again, with whatever fonts the machine provides. The full run updates the PPO and DQN
checkpoints.

Two notes. `--skip-network` keeps the committed network files untouched: rebuilding them rewrites
the generation timestamp and the absolute paths inside the XML, so the content is identical but the
files show as modified. The training seeds are fixed. Compare reproduced results using the same dependencies and platform.

### On Windows: one command

`start.cmd` at the repository root does the whole setup and run in one step: it finds Python
3.10-3.13, creates `.venv`, installs `requirements.txt`, runs `scripts/check_environment.py`, then
builds the replay page and opens it at http://localhost:8000/index.html. `start.cmd full` runs the
whole pipeline instead. SUMO is a prerequisite and comes from the pinned `eclipse-sumo` wheel
(https://eclipse.dev/sumo/); if it is missing, the script says so and stops with the reason.

### How long the commands take

Wall-clock measurements on one machine: a single container with one vCPU of an AMD EPYC 9655, 1 GB of
memory, CPU-only PyTorch (`torch 2.14.1+cpu`, no CUDA), SUMO 1.29 headless through TraCI, and Python
3.10.12.

| Command | Time on that machine |
| --- | --- |
| `scripts/check_environment.py` | 2.4 s (three runs: 2.40, 2.36, 2.39 s) |
| `gui/record_episode.py` | 8.2 s |
| `python -m rltsc.train --profile moderate --episodes 110` | 1.4 s per episode; 161 s for 110 episodes |

The training figure is the sum of two measured runs, 60 episodes in 88 s and 50 in 73 s, because a
single command here is capped at two minutes; the per-episode cost is the part that carries over. The
simulation is single-threaded and the networks are small, so a slower core makes all of these longer
and a GPU does not change them. Scale from the per-episode figure rather than trusting these totals
on another machine.

## Running an episode

```bash
python -m rltsc.run --controller fixed --profile moderate --seed 42
python -m rltsc.run --controller fixed --profiles low,moderate,heavy,asymmetric --seed 42
```

One line per profile, and the seed is printed with the numbers. Routes, the SUMO
configuration, the per-vehicle trip records and the run statistics are written to
`runs/`, which is not tracked.

Useful options: `--duration`, `--burn-in`, `--decision-interval`, `--min-green`,
`--max-green`, `--workdir`, `--gui` (opens sumo-gui), `--json`.

## The environment

`rltsc.env.TrafficSignalEnv` wraps one SUMO run:

```python
from rltsc.config import EnvConfig
from rltsc.env import TrafficSignalEnv

env = TrafficSignalEnv(EnvConfig())
observations, info = env.reset(seed=42, profile="moderate")
done = False
while not done:
    actions = {agent: 0 for agent in env.agents}          # 0 keeps every green
    observations, rewards, done, info = env.step(actions)
env.close()
```

Four agents, one per junction: `J00 J01 J10 J11`. All four share the same signal
program, so one policy can drive all of them.

### Observation (17 values per agent)

| Values | Meaning |
| --- | --- |
| 4 | queue length per approach, in halting vehicles, normalised by 10 and clipped at 3 |
| 4 | accumulated waiting time per approach, in seconds, normalised by 60 s and clipped at 3 |
| 4 | current green stage, one-hot |
| 1 | elapsed green time divided by the maximum green |
| 4 | neighbouring queues: for each of the two adjacent junctions, the queue on the edge arriving from it and on the edge leaving towards it, in vehicles per lane |

`env.observation_layout()` returns the same list in order. Approaches are ordered
north, east, south, west.

### Action

`0` keeps the current green stage, `1` requests the next one. `env.legal_actions(agent)`
returns `(0,)` while the minimum green has not elapsed and `(0, 1)` afterwards.
`env.action_size` is 2.

### Safety rules

Enforced in the environment, so no controller can override them:

- a green stage lasts at least `min_green` seconds (10 by default);
- every switch passes through the 3 s yellow clearance written into the program,
  and the stages only ever run in cycle order, so conflicting movements are never
  green together;
- a green is forced to switch at `max_green` seconds (60 by default), which is also
  the duration written into the signal program, so SUMO enforces the ceiling even
  if a controller stops asking.

### Reward

    R_t = -(alpha * waiting term + beta * queue term)

with the waiting term the mean accumulated waiting time per vehicle on the
junction's approaches divided by 60 s, and the queue term the mean halting vehicles
per approach lane divided by 10 vehicles. `alpha`, `beta` and both reference values
are settings in `EnvConfig`, so the weights can be tuned without touching code.

### Demand profiles

`rltsc/config.py` defines seven profiles. Six run on the committed 2 x 2 grid; the seventh,
`coupled`, belongs to the 150 m network of the coupled study ([section 13 of the report](docs/coupled-network.md)).

| Profile | Offered flow | Description |
| --- | --- | --- |
| `low` | 480 veh/h | light traffic |
| `moderate` | 1200 veh/h | busy but free flowing |
| `heavy` | 2400 veh/h | near saturation |
| `asymmetric` | 2000 veh/h | 1600 of them on the east-west corridor |
| `surge` | 800 veh/h, 2400 for 320 s, then 800 | a rush hour on the east-west corridor in the middle of the episode |
| `flip` | 2120 veh/h | the heavy direction flips from east-west to north-south at 450 s |
| `coupled` | 1900 veh/h, uneven per entry | the 150 m network, most traffic continuing straight |

The first four hold their flow for the whole episode, and they are the ones the comparisons in this
README use. `surge` and `flip` change inside the episode, which is what gives a policy something to
respond to; their flow comes from a schedule rather than one rate per axis, so the figure above is
the total offered at each stage of the episode.

Demand is generated once per episode from the seed, as a route file that the
simulator reads before it starts. The same profile and seed therefore give the
same vehicles at the same moments to every controller, which is what makes a
comparison between two controllers meaningful.

### Measurements

| Metric | Source |
| --- | --- |
| mean waiting time | per-vehicle `waitingTime` from SUMO trip records, averaged over trips that finished after the warm-up |
| mean queue length | halting vehicles per signalised approach lane, sampled every decision interval |
| throughput | trips finished inside the measured window, per hour |
| mean travel time | per-vehicle trip duration |

The default episode is 900 s, measured over the last 600 s.

## Network

The network is committed, so nothing has to be regenerated to run the project:

| File | Content |
| --- | --- |
| `net/grid2x2.net.xml` | the four junctions, 24 edges, two lanes per direction at 50 km/h |
| `net/grid2x2.tll.xml` | the four-stage signal program for each junction |
| `net/nodes.nod.xml`, `net/edges.edg.xml` | the plain inputs |
| `net/build_network.py` | regenerates both generated files and checks every movement |

```bash
python net/build_network.py     # only needed if the layout changes
```

![network](docs/network.png)

## Checks

```bash
python scripts/check_environment.py
```

Runs the program checks (every movement green exactly once per cycle, fixed yellow
clearance), the demand checks (same seed, same vehicles), the safety checks (the
minimum green masks the action, the maximum green forces a switch), a short episode
that watches the signal states second by second, and a random policy through the
full metric path.

## First measurements

Fixed-time plan, 25 s green per stage, 3 s yellow, one episode per profile, seed 42,
900 s measured from 300 s:

| Profile | Mean waiting time [s/veh] | Mean queue [veh/lane] | Throughput [veh/h] | Mean travel time [s] |
| --- | --- | --- | --- | --- |
| low | 82.5 | 0.32 | 486 | 184.9 |
| moderate | 76.3 | 0.71 | 1176 | 181.1 |
| heavy | 95.5 | 1.98 | 2310 | 206.2 |
| asymmetric | 81.5 | 1.32 | 1860 | 188.2 |

These are the numbers a learned controller has to beat. The plan gives every stage
the same 25 s whether or not its road is empty, which is why the waiting time at
the low demand level is as high as at the heavy one.

![simulation](docs/simulation.png)

## PPO results

One shared policy across the four junctions, trained on the moderate profile for 110 episodes and
then evaluated unchanged on all four profiles, with the same demand seed as the baseline. Bold is
PPO, seed 42:

| Profile | Waiting time [s/veh] |  | Queue [veh/lane] |  | Throughput [veh/h] |  | Travel time [s] |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| low | 82.5 | **44.5** (-46%) | 0.32 | **0.17** | 486 | **462** | 184.9 | **147.7** |
| moderate | 76.3 | **47.9** (-37%) | 0.71 | **0.47** | 1176 | **1158** | 181.1 | **151.8** |
| heavy | 95.5 | **57.0** (-40%) | 1.98 | **1.15** | 2310 | **2352** | 206.2 | **164.1** |
| asymmetric | 81.5 | **53.9** (-34%) | 1.32 | **0.89** | 1860 | **1800** | 188.2 | **159.2** |

Waiting time falls in every profile on all three seeds, by 25% to 46% and 37% on average across the
twelve runs, queue length and travel time fall with it, and throughput stays level: within a
few percent either way, slightly lower at low demand because a shorter wait leaves a few more
vehicles still driving when the episode ends. The
other two seeds, the training curve and the reproduction commands are in
[docs/results-ppo.md](docs/results-ppo.md).

```bash
python -m rltsc.train --profile moderate --episodes 110      # 1.4 s per episode, see the timings below
python -m rltsc.run --controller ppo --checkpoint checkpoints/ppo-moderate.pt \
    --profiles low,moderate,heavy,asymmetric --seed 42
```

## DQN results

A second learned controller on the same environment, observation and action set, trained on the
moderate profile for 110 episodes. Waiting time in seconds per vehicle, averaged over seeds 42-44:

| Profile | Fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 76.2 | 43.8 | 41.0 |
| moderate | 76.8 | 49.2 | 43.7 |
| heavy | 90.7 | 61.0 | 64.1 |
| asymmetric | 91.9 | 58.6 | 50.7 |

Both learned controllers had shorter waiting times than fixed time on all three seeds. Heavy demand
shows the largest variation in the DQN results. Full tables and the training curve are in [docs/results-dqn.md](docs/results-dqn.md).

```bash
python -m rltsc.dqn --profile moderate --episodes 110 --duration 500
python -m rltsc.run --controller dqn --checkpoint checkpoints/dqn-moderate.pt \
    --profiles low,moderate,heavy,asymmetric --seed 42
```

## Evaluation

### Method 1: paired multi-seed comparison

Every controller on every profile over five seeds, paired by seed so the traffic is identical, with the
mean and the spread instead of a single number (waiting time, s per vehicle):

| Profile | fixed-time | PPO | DQN |
| --- | --- | --- | --- |
| low | 75.7 ± 3.2 | 45.6 ± 3.9 | 38.7 ± 2.6 |
| moderate | 78.5 ± 3.6 | 46.5 ± 1.7 | 41.5 ± 2.5 |
| heavy | 91.9 ± 3.7 | 62.9 ± 6.0 | 58.5 ± 3.9 |
| asymmetric | 86.7 ± 2.1 | 57.0 ± 1.4 | 50.1 ± 1.0 |

With 110 training episodes per controller, DQN had lower mean waiting times on all four profiles.
The paired differences exceeded the study's threshold on low, moderate and asymmetric demand. See
the [full evaluation](docs/evaluation-comparison.md) for the four traffic metrics and paired statistics.

```bash
python scripts/evaluate_all.py --seeds 1,2,3,4,5 --out docs/results-data/multiseed.json
```

![comparison](docs/comparison.png)

### Method 2: coordination ablation

The same PPO recipe trained with the neighbouring-queue observations zeroed. It reproduces the full
policy exactly, and `scripts/ablation_check.py` shows why: the trained policy gives those entries no
weight (removing them moves no decision by more than 0.01), and two independent runs converge to the
same local rule (240 of 240 decisions identical). On this grid, coordination through neighbouring
queues adds nothing measurable. Full reasoning and caveats in
[docs/evaluation-comparison.md](docs/evaluation-comparison.md).

```bash
python -m rltsc.train --profile moderate --episodes 95 --no-neighbours --checkpoint checkpoints/ppo-no-neighbours.pt
python scripts/ablation_check.py
```

## Repository status

The environment, the fixed-time baseline, the PPO and DQN controllers, both evaluation methods, both
explainability methods, the second attempt with a realistic minimum green and a switching cost, the
fourth attempt with a skippable-stage action space and a team reward, and the raw rows behind every
table in `docs/results-data/` are in place. The shared PPO policies reproduced the minimum legal cycle in the tested settings. The DQN
policy produced distinct per-junction stages on the loose grid, as measured in
[the coupled-network study](docs/coupled-network.md). The
implementation report, the supporting pages, the demonstration recordings and the interactive replay
page are all in the repository as well, and the work is merged into `main`.
