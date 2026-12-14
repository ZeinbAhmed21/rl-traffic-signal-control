"""Train the shared PPO policy on one demand profile.

    python -m rltsc.train --profile moderate --episodes 150

Writes a checkpoint and a per-episode log. Training episodes use rotating seeds,
so the policy sees more than one pattern of arrivals; the comparison afterwards
uses the same seed as the fixed-time baseline.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

from .config import EnvConfig
from .env import TrafficSignalEnv
from .policy import legal_mask
from .ppo import PpoSettings, PpoTrainer, Trajectory


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the shared PPO traffic signal policy.")
    parser.add_argument("--profile", default="moderate")
    parser.add_argument("--profiles", default=None,
                        help="comma separated profiles to rotate through during training")
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--duration", type=float, default=600.0, help="episode length during training")
    parser.add_argument("--decision-interval", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=1, help="seed of the first training episode")
    parser.add_argument("--training-seeds", type=int, default=8, help="how many seeds to rotate through")
    parser.add_argument("--update-every", type=int, default=2, help="episodes collected per update")
    parser.add_argument("--checkpoint", default="checkpoints/ppo-moderate.pt")
    parser.add_argument("--log", default="runs/ppo-training.csv")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--save-every", type=int, default=25, help="checkpoint interval in episodes")
    parser.add_argument("--resume", action="store_true", help="continue from an existing checkpoint")
    parser.add_argument("--min-green", type=float, default=EnvConfig.min_green)
    parser.add_argument("--max-green", type=float, default=EnvConfig.max_green)
    parser.add_argument("--switch-cost", type=float, default=EnvConfig.switch_cost,
                        help="reward cost charged for switching stage")
    parser.add_argument("--no-neighbours", action="store_true",
                        help="coordination ablation: zero the neighbouring-queue observations")
    parser.add_argument("--network", default="grid2x2",
                        help="grid2x2 (junctions 400 m apart) or grid2x2-short (150 m, coupled)")
    parser.add_argument("--spillback", default=None,
                        help="comma separated spillback weight per junction, e.g. 0,0.5,1,2")
    parser.add_argument("--per-agent", action="store_true",
                        help="train one policy per junction instead of one shared policy")
    parser.add_argument("--skip-stages", action="store_true",
                        help="offer the third action: skip the next green stage")
    parser.add_argument("--turn-features", action="store_true",
                        help="add the four left-turn queues to the observation")
    parser.add_argument("--team-weight", type=float, default=EnvConfig.team_weight,
                        help="share of the network's mean reward in every junction's reward")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def save_all(trainers, checkpoint: Path, agents, args, episodes: int) -> None:
    """Save the shared checkpoint, or one checkpoint per junction."""
    for index, agent_trainer in enumerate(trainers):
        target = checkpoint
        if args.per_agent:
            target = checkpoint.with_name(f"{checkpoint.stem}-{agents[index]}{checkpoint.suffix}")
        agent_trainer.save(
            target, episodes=episodes, profile=args.profile,
            duration=args.duration, decision_interval=args.decision_interval,
            training_seeds=args.training_seeds, seed=args.seed,
            neighbour_features=not args.no_neighbours, switch_cost=args.switch_cost,
            min_green=args.min_green, network=args.network,
            skip_stages=args.skip_stages, turn_features=args.turn_features,
            team_weight=args.team_weight,
            spillback=[float(value) for value in args.spillback.split(",")] if args.spillback else [],
            agent=agents[index] if args.per_agent else "shared",
        )


def main(argv=None) -> int:
    args = parse_args(argv)
    training_profiles = ([p.strip() for p in args.profiles.split(",")] if args.profiles
                         else [args.profile])
    spillback = tuple(float(value) for value in args.spillback.split(",")) if args.spillback else ()
    config = EnvConfig().with_overrides(
        duration=args.duration, burn_in=0.0, decision_interval=args.decision_interval, profile=args.profile,
        neighbour_features=not args.no_neighbours,
        switch_cost=args.switch_cost,
        min_green=args.min_green,
        max_green=args.max_green,
        network=args.network,
        spillback=spillback,
        skip_stages=args.skip_stages,
        turn_features=args.turn_features,
        team_weight=args.team_weight,
    )
    settings = PpoSettings(learning_rate=args.learning_rate, entropy_coef=args.entropy)
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = Path(args.checkpoint)
    rows = []
    with TrafficSignalEnv(config, workdir=Path("runs")) as env:
        trainers = [
            PpoTrainer(env.observation_size, env.action_size, settings)
            for _ in (env.agents if args.per_agent else [None])
        ]
        trainer = trainers[0]
        done_episodes = 0
        if args.resume:
            import torch

            if args.per_agent:
                # each junction continues from its own checkpoint, never from the shared one
                for index, agent in enumerate(env.agents):
                    path = checkpoint.with_name(f"{checkpoint.stem}-{agent}{checkpoint.suffix}")
                    if path.exists():
                        state = torch.load(path, map_location="cpu", weights_only=False)
                        trainers[index].policy.load_state_dict(state["model"])
                        done_episodes = max(done_episodes, int(state.get("episodes", 0)))
                print(f"resuming per-junction policies after {done_episodes} episodes")
            elif checkpoint.exists():
                state = torch.load(checkpoint, map_location="cpu", weights_only=False)
                trainer.policy.load_state_dict(state["model"])
                done_episodes = int(state.get("episodes", 0))
                print(f"resuming from {checkpoint} after {done_episodes} episodes")
        print(f"training on {args.profile}: {args.episodes} episodes of {args.duration:g} s, "
              f"{env.observation_size} inputs, {env.action_size} actions, {len(env.agents)} junctions sharing one policy")

        pending: list[Trajectory] = []
        for episode in range(1, args.episodes + 1):
            seed = args.seed + (episode - 1) % max(1, args.training_seeds)
            profile = training_profiles[(episode - 1) % len(training_profiles)]
            observations, _ = env.reset(seed=seed, profile=profile)
            trajectories = [Trajectory([], [], [], [], [], []) for _ in env.agents]
            episode_reward = 0.0
            done = False
            while not done:
                mask = legal_mask(env, env.agents)
                actions = {}
                for row, agent in enumerate(env.agents):
                    action, log_prob, value = trainers[row if args.per_agent else 0].act(
                        observations[agent], mask[row])
                    actions[agent] = action
                    trajectory = trajectories[row]
                    trajectory.observations.append(observations[agent])
                    trajectory.actions.append(action)
                    trajectory.log_probs.append(log_prob)
                    trajectory.values.append(value)
                    trajectory.masks.append(mask[row].tolist())
                observations, rewards, done, _ = env.step(actions)
                for row, agent in enumerate(env.agents):
                    trajectories[row].rewards.append(rewards[agent])
                episode_reward += sum(rewards.values()) / len(rewards)

            if args.per_agent:
                pending = [trajectories[row] for row in range(len(env.agents))]
            else:
                pending.extend(trajectories)
            stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
            if episode % max(1, args.update_every) == 0:
                if args.per_agent:
                    results = [agent_trainer.update([trajectory])
                               for agent_trainer, trajectory in zip(trainers, pending)]
                    stats = {
                        key: statistics.mean(result[key] for result in results)
                        for key in ("policy_loss", "value_loss", "entropy")
                    }
                else:
                    stats = trainer.update(pending)
                pending = [] if args.per_agent else []

            mean_queue = statistics.mean(value for _, value in env.queue_samples)
            rows.append({
                "episode": episode,
                "seed": seed,
                "mean_reward": episode_reward / max(1, len(env.queue_samples)),
                "mean_queue": mean_queue,
                "policy_loss": stats["policy_loss"],
                "value_loss": stats["value_loss"],
                "entropy": stats["entropy"],
            })
            if episode % max(1, args.save_every) == 0:
                save_all(trainers, checkpoint, env.agents, args, done_episodes + episode)
            if not args.quiet and (episode == 1 or episode % 5 == 0):
                window = rows[-10:]
                print(f"episode {episode:4d}  seed {seed:2d}  "
                      f"mean reward {statistics.mean(row['mean_reward'] for row in window):7.3f}  "
                      f"mean queue {statistics.mean(row['mean_queue'] for row in window):5.2f}  "
                      f"entropy {statistics.mean(row['entropy'] for row in window):5.3f}")

        save_all(trainers, checkpoint, env.agents, args, done_episodes + args.episodes)

    append = args.resume and log_path.exists()
    with log_path.open("a" if append else "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if not append:
            writer.writeheader()
        writer.writerows(rows)
    print(f"saved {args.checkpoint} and {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
