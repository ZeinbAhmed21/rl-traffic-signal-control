# Intelligent Adaptive Traffic Signal Control

Using Multi-Agent Reinforcement Learning and Explainable AI

A Reinforcement Learning course project, studied entirely in simulation: four connected signalized intersections in a 2 x 2 SUMO road grid, one reinforcement learning agent per junction, and an analysis of what the learned policies respond to.

## Overview

Urban congestion causes avoidable waiting, travel delays, and inefficient use of road space. Fixed-time signals cannot reliably adapt to changing arrival patterns, and optimizing one intersection on its own can push queues into its neighbours. This project learns coordinated, interpretable signal control for a small network and tests whether it performs better than a fixed-time schedule.

## Control loop

Sense, decide, enforce, learn, explain. Python and TraCI read per-approach traffic measurements from SUMO, each agent chooses an action at fixed decision intervals, the signal controller enforces safety rules, a reward is computed, and the trained policy is later analyzed with feature attribution.

## RL formulation

| Element | Definition |
| --- | --- |
| Agent | One traffic-light controller at each intersection (four agents). |
| State | Per-approach queue length and waiting time, current phase, elapsed green time, and selected neighbouring queues. |
| Action | Maintain the current allowed green phase, or request the next legal phase at a decision boundary. |
| Reward | R_t = -(alpha * W_t + beta * Q_t), where W_t is the waiting time over the interval and Q_t is the queue length. Terms are normalized and the weights are tuned. |
| Policy | Parameter-shared PPO (Proximal Policy Optimization): one set of parameters, with observations and actions kept intersection-specific. |
| Safety constraints | Minimum green durations, yellow transitions, and non-conflicting phase sequences are enforced independently of the learned policy. |

## Coordination

Each agent acts on its own observations but also receives selected measurements from adjacent intersections, so it can anticipate downstream queue spillback. Parameters are shared across the four agents, and the objective is network-level traffic performance rather than isolated junction throughput.

## Explainable AI

After training, SHAP-based feature attribution examines which observations are associated with a chosen action: queues, delays, current phase, and neighbouring traffic. Explanations are shown for routine and high-congestion cases. Attribution indicates model association, not verified causality.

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

SUMO simulation, TraCI, Python, PyTorch (PPO), SHAP, pandas, matplotlib.

## Repository status

This repository starts from the Phase 1 project proposal. The SUMO network, the TraCI control interface, training code, evaluation scripts, and the explainability analysis follow in the next phases.

## Team

| # | Name | Student ID |
| --- | --- | --- |
| 1 | Ibrahim Hamdy Ibrahim Mohamed | 931230009 |
| 2 | Zeinab Ahmed Anwar Khalil | 931230127 |
| 3 | Ahmed Ragab Saber Abdeljalil | 931230026 |
| 4 | Afnan Mohamed Amin Saad | 931250541 |

## Scope

This is a simulation-only study; field deployment is outside the project scope. The working hypothesis is that adaptive multi-agent control can reduce delays and queues in selected scenarios. It is to be tested, not assumed.
