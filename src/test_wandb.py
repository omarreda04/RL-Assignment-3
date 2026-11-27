import random
import wandb

run = wandb.init(project="rl-assignment-3", name="quickstart-test")

for step in range(20):
    wandb.log({"fake_reward": random.random() + step * 0.1, "step": step})

run.finish()