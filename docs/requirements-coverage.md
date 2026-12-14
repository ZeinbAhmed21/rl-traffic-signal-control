# The requirements, one by one, against the files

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
