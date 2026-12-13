"""The shared actor-critic network and a controller that runs it.

One network serves all four junctions: the same parameters read each junction's
own observation and produce that junction's action. That is the parameter sharing
the project plan asks for, and it is what lets four agents be trained from one
stream of experience.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

NEGATIVE_INFINITY = -1e9


class SharedPolicy(nn.Module):
    """Small multilayer perceptron with a policy head and a value head."""

    def __init__(self, observation_size: int, action_size: int, hidden: int = 64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(observation_size, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.policy_head = nn.Linear(hidden, action_size)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, observations: torch.Tensor):
        hidden = self.body(observations)
        return self.policy_head(hidden), self.value_head(hidden).squeeze(-1)

    @staticmethod
    def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mask holds 1 for a legal action and 0 otherwise."""
        return logits.masked_fill(mask <= 0, NEGATIVE_INFINITY)


def legal_mask(env, agents) -> torch.Tensor:
    """Build the action mask for the current decision from the environment."""
    mask = torch.zeros(len(agents), env.action_size)
    for row, agent in enumerate(agents):
        for action in env.legal_actions(agent):
            mask[row, action] = 1.0
    return mask


class PpoController:
    """Greedy use of a trained policy, behind the same interface as the baseline."""

    name = "ppo"

    def __init__(self, checkpoint: str | Path, deterministic: bool = True):
        self.checkpoint = Path(checkpoint)
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.policy = SharedPolicy(state["observation_size"], state["action_size"])
        self.policy.load_state_dict(state["model"])
        self.policy.eval()
        self.deterministic = deterministic
        self.metadata = {key: value for key, value in state.items() if key != "model"}

    def describe(self) -> str:
        trained = self.metadata.get("episodes", "?")
        return f"PPO policy trained for {trained} episodes ({self.checkpoint.name})"

    @torch.no_grad()
    def act(self, observations, env) -> dict[str, int]:
        agents = env.agents
        tensor = torch.tensor([observations[agent] for agent in agents], dtype=torch.float32)
        mask = legal_mask(env, agents)
        logits, _ = self.policy(tensor)
        logits = SharedPolicy.masked_logits(logits, mask)
        if self.deterministic:
            chosen = logits.argmax(dim=1)
        else:
            chosen = torch.distributions.Categorical(logits=logits).sample()
        return {agent: int(chosen[row]) for row, agent in enumerate(agents)}


class PerJunctionController:
    """One trained policy per junction, each with its own reward weights.

    The coupled-network study needs the four agents to be able to behave differently.
    A shared policy on a shared reward cannot do that: it learns one answer for four
    identical inputs. This controller gives each junction its own network, trained on
    that junction's own reward, so a junction charged for spillback can learn to hold
    its green while a junction that is not charged learns something else.
    """

    name = "ppo-per-junction"

    def __init__(self, checkpoints: dict[str, str | Path], deterministic: bool = True):
        self.policies = {}
        for agent, path in checkpoints.items():
            state = torch.load(Path(path), map_location="cpu", weights_only=False)
            policy = SharedPolicy(state["observation_size"], state["action_size"])
            policy.load_state_dict(state["model"])
            policy.eval()
            self.policies[agent] = policy
        self.deterministic = deterministic

    def describe(self) -> str:
        return f"one PPO policy per junction ({len(self.policies)} checkpoints)"

    @torch.no_grad()
    def act(self, observations, env) -> dict[str, int]:
        actions = {}
        for row, agent in enumerate(env.agents):
            policy = self.policies[agent]
            state = torch.tensor([observations[agent]], dtype=torch.float32)
            mask = legal_mask(env, [agent])
            logits, _ = policy(state)
            logits = SharedPolicy.masked_logits(logits, mask)
            if self.deterministic:
                actions[agent] = int(torch.argmax(logits, dim=1).item())
            else:
                actions[agent] = int(torch.distributions.Categorical(logits=logits).sample().item())
        return actions
