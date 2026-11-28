import argparse
import json
import os

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

from src.agent import DQNAgent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1")
    p.add_argument("--algo", default="dqn", choices=["dqn", "ddqn"])
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--tag", default="", help="same tag used when training")
    p.add_argument("--best", action="store_true",
                   help="load the best checkpoint instead of the last one")
    p.add_argument("--video", type=int, default=0, metavar="N",
                   help="record the first N test episodes to videos/ (0 = no video)")
    p.add_argument("--project", default="rl-assignment-3")
    return p.parse_args()


def main():
    args = parse_args()
    run_name = f"{args.algo}_{args.env}" + (f"_{args.tag}" if args.tag else "")
    model_path = f"models/{run_name}_best.pt" if args.best else f"models/{run_name}.pt"

    wandb.init(project=args.project, name=f"test_{run_name}", group=args.env,
               job_type="test", config=vars(args))

    env = gym.make(args.env, render_mode="rgb_array" if args.video else None)
    if args.video:
        env = gym.wrappers.RecordVideo(
            env, video_folder="videos", name_prefix=run_name,
            episode_trigger=lambda e: e < args.video,
        )

    _, hidden = DQNAgent.read_checkpoint(model_path)
    agent = DQNAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        double=(args.algo == "ddqn"),
        hidden=hidden,
    )
    agent.load(model_path)

    durations, rewards = [], []
    for i in range(args.episodes):
        state, _ = env.reset(seed=1000 + i)   # different fixed seed per test episode
        done, steps, total = False, 0, 0.0
        while not done:
            action = agent.select_action(state, greedy=True)   # no exploration
            state, reward, terminated, truncated, _ = env.step(action)
            steps += 1
            total += reward
            done = terminated or truncated
        durations.append(steps)
        rewards.append(total)
        wandb.log({"test_episode_duration": steps, "test_episode_reward": total}, step=i)

    durations, rewards = np.array(durations), np.array(rewards)
    summary = {
        "env": args.env, "algo": args.algo, "episodes": args.episodes,
        "checkpoint": "best" if args.best else "last",
        "duration_mean": float(durations.mean()), "duration_std": float(durations.std()),
        "duration_min": int(durations.min()), "duration_max": int(durations.max()),
        "reward_mean": float(rewards.mean()),
    }
    print(json.dumps(summary, indent=2))
    wandb.summary.update(summary)

    # Chart: duration per test episode + mean line
    os.makedirs("results", exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(durations, marker="o", markersize=3, linewidth=1)
    plt.axhline(durations.mean(), color="red", linestyle="--",
                label=f"mean = {durations.mean():.1f} (std {durations.std():.1f})")
    plt.xlabel("Test episode")
    plt.ylabel("Episode duration (steps)")
    plt.title(f"{args.algo.upper()} on {args.env}: {args.episodes} test episodes")
    plt.legend()
    plt.tight_layout()
    fig_path = f"results/test_{run_name}.png"
    plt.savefig(fig_path, dpi=120)
    plt.close()
    wandb.log({"test_duration_chart": wandb.Image(fig_path)})

    with open(f"results/test_{run_name}.json", "w") as f:
        json.dump(summary, f, indent=2)

    env.close()
    wandb.finish()


if __name__ == "__main__":
    main()