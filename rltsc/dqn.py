"""Deep Q-learning over the same shared policy idea.

One Q-network scores both actions for every junction, so the four agents share one
set of parameters exactly as the PPO policy does. Learning uses a replay buffer, a
target network and an epsilon-greedy behaviour policy; actions are masked to the
legal set in both the behaviour and the target, so the value of an illegal switch is
never learned.

    python -m rltsc.dqn --profile moderate --episodes 300
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
from collections import deque
from pathlib import Path

import torch
from torch import nn

from .config import EnvConfig
from .env import TrafficSignalEnv
from .policy import NEGATIVE_INFINITY, legal_mask

Transition = tuple  # (observation, action, reward, next_observation, done, mask, next_mask)


class QNetwork(nn.Module):
    def __init__(self, observation_size: int, action_size: int, hidden: int = 64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(observation_size, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.head = nn.Linear(hidden, action_size)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(observations))


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000):
        self.data: deque[Transition] = deque(maxlen=capacity)

    def add(self, *transition) -> None:
        self.data.append(transition)

    def sample(self, batch: int):
        batch_items = random.sample(self.data, batch)
        columns = list(zip(*batch_items))
        observations = torch.tensor(columns[0], dtype=torch.float32)
        actions = torch.tensor(columns[1], dtype=torch.long)
        rewards = torch.tensor(columns[2], dtype=torch.float32)
        next_observations = torch.tensor(columns[3], dtype=torch.float32)
        dones = torch.tensor(columns[4], dtype=torch.float32)
        masks = torch.tensor(columns[5], dtype=torch.float32)
        next_masks = torch.tensor(columns[6], dtype=torch.float32)
        return observations, actions, rewards, next_observations, dones, masks, next_masks

    def __len__(self) -> int:
        return len(self.data)


class DqnTrainer:
    def __init__(self, observation_size: int, action_size: int, learning_rate: float = 1e-3,
                 gamma: float = 0.99, hidden: int = 64):
        self.observation_size = observation_size
        self.action_size = action_size
        self.gamma = gamma
        self.online = QNetwork(observation_size, action_size, hidden=hidden)
        self.target = QNetwork(observation_size, action_size, hidden=hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.optimiser = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.buffer = ReplayBuffer()
        self.steps = 0

    @torch.no_grad()
    def act(self, observation, mask, epsilon: float) -> int:
        if random.random() < epsilon:
            legal = [index for index, allowed in enumerate(mask) if allowed > 0]
            return random.choice(legal)
        values = self.online(torch.tensor([observation], dtype=torch.float32))
        values = values.masked_fill(torch.tensor([mask]) <= 0, NEGATIVE_INFINITY)
        return int(values.argmax(dim=1).item())

    def remember(self, observation, action, reward, next_observation, done, mask, next_mask) -> None:
        self.buffer.add(observation, action, reward, next_observation, done, mask, next_mask)

    def learn(self, batch_size: int = 128) -> float:
        if len(self.buffer) < batch_size:
            return 0.0
        observations, actions, rewards, next_observations, dones, _, next_masks = self.buffer.sample(batch_size)
        chosen = self.online(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_values = self.target(next_observations).masked_fill(next_masks <= 0, NEGATIVE_INFINITY)
            target = rewards + self.gamma * (1.0 - dones) * next_values.max(dim=1).values
        loss = nn.functional.smooth_l1_loss(chosen, target)
        self.optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimiser.step()
        self.steps += 1
        if self.steps % 200 == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path: Path, **metadata) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": self.online.state_dict(),
            "observation_size": self.observation_size,
            "action_size": self.action_size,
            **metadata,
        }, path)


class DqnController:
    """Greedy use of a trained Q-network, behind the same interface as the baseline."""

    name = "dqn"

    def __init__(self, checkpoint: str | Path):
        self.checkpoint = Path(checkpoint)
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.network = QNetwork(state["observation_size"], state["action_size"])
        self.network.load_state_dict(state["model"])
        self.network.eval()
        self.metadata = {key: value for key, value in state.items() if key != "model"}

    def describe(self) -> str:
        return f"DQN policy trained for {self.metadata.get('episodes', '?')} episodes ({self.checkpoint.name})"

    @torch.no_grad()
    def act(self, observations, env) -> dict[str, int]:
        agents = env.agents
        tensor = torch.tensor([observations[agent] for agent in agents], dtype=torch.float32)
        mask = legal_mask(env, agents)
        values = self.network(tensor).masked_fill(mask <= 0, NEGATIVE_INFINITY)
        chosen = values.argmax(dim=1)
        return {agent: int(chosen[row]) for row, agent in enumerate(agents)}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a DQN traffic signal policy.")
    parser.add_argument("--profile", default="moderate")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--duration", type=float, default=600.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--training-seeds", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epsilon-start", type=float, default=0.5)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--min-green", type=float, default=EnvConfig.min_green)
    parser.add_argument("--switch-cost", type=float, default=EnvConfig.switch_cost)
    parser.add_argument("--skip-stages", action="store_true",
                        help="offer the third action: skip the next green stage")
    parser.add_argument("--turn-features", action="store_true",
                        help="add the four left-turn queues to the observation")
    parser.add_argument("--team-weight", type=float, default=EnvConfig.team_weight,
                        help="share of the network's mean reward in every junction's reward")
    parser.add_argument("--checkpoint", default="checkpoints/dqn-moderate.pt")
    parser.add_argument("--log", default="runs/dqn-training.csv")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    config = EnvConfig().with_overrides(duration=args.duration, burn_in=0.0, profile=args.profile,
                                        min_green=args.min_green, switch_cost=args.switch_cost,
                                        skip_stages=args.skip_stages,
                                        turn_features=args.turn_features,
                                        team_weight=args.team_weight)
    checkpoint = Path(args.checkpoint)
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with TrafficSignalEnv(config, workdir=Path("runs")) as env:
        trainer = DqnTrainer(env.observation_size, env.action_size, learning_rate=args.learning_rate)
        done_episodes = 0
        if args.resume and checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            trainer.online.load_state_dict(state["model"])
            trainer.target.load_state_dict(state["model"])
            done_episodes = int(state.get("episodes", 0))
            print(f"resuming from {checkpoint} after {done_episodes} episodes")

        print(f"training DQN on {args.profile}: {args.episodes} episodes of {args.duration:g} s, "
              f"{env.observation_size} inputs, {env.action_size} actions, {len(env.agents)} junctions sharing one network")

        for episode in range(1, args.episodes + 1):
            seed = args.seed + (episode - 1) % max(1, args.training_seeds)
            epsilon = max(args.epsilon_end,
                          args.epsilon_start - (args.epsilon_start - args.epsilon_end) * episode / max(1, args.episodes))
            observations, _ = env.reset(seed=seed, profile=args.profile)
            losses, episode_reward = [], 0.0
            done = False
            while not done:
                mask = legal_mask(env, env.agents)
                actions = {}
                for row, agent in enumerate(env.agents):
                    actions[agent] = trainer.act(observations[agent], mask[row].tolist(), epsilon)
                previous = observations
                observations, rewards, done, _ = env.step(actions)
                next_mask = legal_mask(env, env.agents)
                for row, agent in enumerate(env.agents):
                    trainer.remember(previous[agent], actions[agent], rewards[agent], observations[agent],
                                     float(done), mask[row].tolist(), next_mask[row].tolist())
                    episode_reward += rewards[agent] / len(env.agents)
                loss = trainer.learn(args.batch_size)
                if loss:
                    losses.append(loss)

            mean_queue = statistics.mean(value for _, value in env.queue_samples)
            rows.append({"episode": episode, "seed": seed, "epsilon": epsilon,
                         "mean_reward": episode_reward / max(1, len(env.queue_samples)),
                         "mean_queue": mean_queue, "loss": statistics.mean(losses) if losses else 0.0})
            if episode % max(1, args.save_every) == 0:
                trainer.save(checkpoint, episodes=done_episodes + episode, profile=args.profile,
                             duration=args.duration, seed=args.seed, training_seeds=args.training_seeds)
            if not args.quiet and (episode == 1 or episode % 10 == 0):
                window = rows[-20:]
                print(f"episode {episode:4d}  epsilon {epsilon:4.2f}  "
                      f"mean reward {statistics.mean(row['mean_reward'] for row in window):7.3f}  "
                      f"mean queue {statistics.mean(row['mean_queue'] for row in window):5.2f}  "
                      f"loss {statistics.mean(row['loss'] for row in window):6.3f}")

        trainer.save(checkpoint, episodes=done_episodes + args.episodes, profile=args.profile,
                     duration=args.duration, seed=args.seed, training_seeds=args.training_seeds)

    append = args.resume and log_path.exists()
    with log_path.open("a" if append else "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if not append:
            writer.writeheader()
        writer.writerows(rows)
    print(f"saved {checkpoint} and {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
