"""Proximal policy optimisation over the shared policy.

One update pools the transitions of all four junctions, so the single set of
parameters is trained on everything that happened in the episode. Advantages come
from generalised advantage estimation computed separately along each junction's
own trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .policy import SharedPolicy


@dataclass
class PpoSettings:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    learning_rate: float = 3e-4
    epochs: int = 4
    minibatch: int = 256
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5


@dataclass
class Trajectory:
    """One junction's transitions during one episode."""

    observations: list
    actions: list
    log_probs: list
    values: list
    rewards: list
    masks: list


def advantages_and_returns(trajectory: Trajectory, settings: PpoSettings):
    rewards = trajectory.rewards
    values = trajectory.values + [0.0]
    advantage = 0.0
    advantages = []
    for index in reversed(range(len(rewards))):
        delta = rewards[index] + settings.gamma * values[index + 1] - values[index]
        advantage = delta + settings.gamma * settings.gae_lambda * advantage
        advantages.append(advantage)
    advantages.reverse()
    returns = [advantage + value for advantage, value in zip(advantages, trajectory.values)]
    return advantages, returns


class PpoTrainer:
    def __init__(self, observation_size: int, action_size: int, settings: PpoSettings | None = None,
                 hidden: int = 64):
        self.settings = settings or PpoSettings()
        self.observation_size = observation_size
        self.action_size = action_size
        self.policy = SharedPolicy(observation_size, action_size, hidden=hidden)
        self.optimiser = torch.optim.Adam(self.policy.parameters(), lr=self.settings.learning_rate)

    @torch.no_grad()
    def act(self, observation_vector, mask):
        observations = torch.tensor([observation_vector], dtype=torch.float32)
        logits, value = self.policy(observations)
        logits = SharedPolicy.masked_logits(logits, mask.unsqueeze(0))
        distribution = torch.distributions.Categorical(logits=logits)
        action = distribution.sample()
        return int(action.item()), float(distribution.log_prob(action).item()), float(value.item())

    def update(self, trajectories: list[Trajectory]) -> dict:
        observations, actions, old_log_probs, masks = [], [], [], []
        advantages, returns = [], []
        for trajectory in trajectories:
            traj_advantages, traj_returns = advantages_and_returns(trajectory, self.settings)
            observations.extend(trajectory.observations)
            actions.extend(trajectory.actions)
            old_log_probs.extend(trajectory.log_probs)
            masks.extend(trajectory.masks)
            advantages.extend(traj_advantages)
            returns.extend(traj_returns)

        observations = torch.tensor(observations, dtype=torch.float32)
        actions = torch.tensor(actions, dtype=torch.long)
        old_log_probs = torch.tensor(old_log_probs, dtype=torch.float32)
        masks = torch.tensor(masks, dtype=torch.float32)
        advantages = torch.tensor(advantages, dtype=torch.float32)
        returns = torch.tensor(returns, dtype=torch.float32)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        count = len(actions)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "updates": 0}
        for _ in range(self.settings.epochs):
            order = torch.randperm(count)
            for start in range(0, count, self.settings.minibatch):
                batch = order[start:start + self.settings.minibatch]
                logits, values = self.policy(observations[batch])
                logits = SharedPolicy.masked_logits(logits, masks[batch])
                distribution = torch.distributions.Categorical(logits=logits)
                log_probs = distribution.log_prob(actions[batch])
                entropy = distribution.entropy().mean()

                ratio = (log_probs - old_log_probs[batch]).exp()
                unclipped = ratio * advantages[batch]
                clipped = ratio.clamp(1 - self.settings.clip, 1 + self.settings.clip) * advantages[batch]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(values, returns[batch])
                loss = policy_loss + self.settings.value_coef * value_loss - self.settings.entropy_coef * entropy

                self.optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.settings.max_grad_norm)
                self.optimiser.step()

                stats["policy_loss"] += float(policy_loss.item())
                stats["value_loss"] += float(value_loss.item())
                stats["entropy"] += float(entropy.item())
                stats["updates"] += 1

        for key in ("policy_loss", "value_loss", "entropy"):
            stats[key] /= max(1, stats["updates"])
        return stats

    def save(self, path, **metadata) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.policy.state_dict(),
                "observation_size": self.observation_size,
                "action_size": self.action_size,
                **metadata,
            },
            path,
        )
