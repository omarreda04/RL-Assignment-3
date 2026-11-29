import argparse
import os
import random
import time

import gymnasium as gym
import numpy as np
import torch
import wandb

from src.agent import DQNAgent

DEFAULT_EPISODES = {"CartPole-v1": 500, "Acrobot-v1": 300, "MountainCar-v0": 1000}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1", choices=list(DEFAULT_EPISODES))
    p.add_argument("--algo", default="dqn", choices=["dqn", "ddqn"])
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eps-decay", type=float, default=0.995)
    p.add_argument("--memory-size", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--shaping", type=float, default=0.0,
                   help="MountainCar only: velocity reward-shaping scale (0 = off)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="", help="suffix for run/model name")
    p.add_argument("--project", default="rl-assignment-3")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    args = parse_args()
    if args.episodes is None:
        args.episodes = DEFAULT_EPISODES[args.env]
    if args.shaping and args.env != "MountainCar-v0":
        raise SystemExit("--shaping is only defined for MountainCar-v0")
    set_seed(args.seed)

    run_name = f"{args.algo}_{args.env}" + (f"_{args.tag}" if args.tag else "")
    wandb.init(project=args.project, name=run_name, group=args.env, config=vars(args))

    env = gym.make(args.env)
    agent = DQNAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        double=(args.algo == "ddqn"),
        gamma=args.gamma,
        lr=args.lr,
        eps_decay=args.eps_decay,
        memory_size=args.memory_size,
        batch_size=args.batch_size,
        eps_end=args.eps_end,
        tau=args.tau,
        hidden=args.hidden,
    )

    start_time = time.time()
    episode_rewards = []
    best_avg = -float("inf")
    os.makedirs("models", exist_ok=True)
    for ep in range(args.episodes):
        state, _ = env.reset(seed=args.seed if ep == 0 else None)
        total_reward, steps, losses = 0.0, 0, []
        done = False

        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)

            # Potential-based shaping, phi(s) = scale * |velocity|: rewards building speed
            # (rocking back and forth) without changing which policy is optimal.
            # Only the agent sees it; episode_reward below stays the true env reward.
            train_reward = reward
            if args.shaping:
                next_phi = 0.0 if terminated else abs(next_state[1])
                train_reward += args.shaping * (args.gamma * next_phi - abs(state[1]))

            # Only a real termination cuts off the future; a time-limit truncation does not.
            agent.memory.push(state, action, train_reward, next_state, float(terminated))

            loss = agent.learn()
            if loss is not None:
                losses.append(loss)

            state = next_state
            total_reward += reward
            steps += 1
            done = terminated or truncated

        agent.decay_epsilon()
        episode_rewards.append(total_reward)
        avg100 = float(np.mean(episode_rewards[-100:]))

        if len(episode_rewards) >= 100 and avg100 > best_avg:
            best_avg = avg100
            agent.save(f"models/{run_name}_best.pt")
            wandb.run.summary["best_avg_reward_100"] = best_avg

        metrics = {
            "episode_reward": total_reward,
            "episode_length": steps,
            "avg_reward_100": avg100,
            "epsilon": agent.epsilon,
            "elapsed_sec": time.time() - start_time,
        }
        if losses:  # no loss before the replay memory holds one batch
            metrics["loss"] = float(np.mean(losses))
        wandb.log(metrics, step=ep)
        if (ep + 1) % 10 == 0:
            print(f"[{run_name}] ep {ep + 1}/{args.episodes} "
                  f"reward {total_reward:.1f} avg100 {avg100:.1f} eps {agent.epsilon:.3f}")

    train_time = time.time() - start_time
    wandb.run.summary["train_time_sec"] = train_time
    print(f"[{run_name}] training time {train_time:.1f}s")
    agent.save(f"models/{run_name}.pt")
    env.close()
    wandb.finish()


if __name__ == "__main__":
    main()