# RL Assignment 3: DQN and DDQN with Weights & Biases

DQN and Double DQN (DDQN) agents written in PyTorch, trained and tested on three Gymnasium classic-control environments: **CartPole-v1**, **Acrobot-v1** and **MountainCar-v0**. Every training and test run is tracked with Weights & Biases.

## Repository layout

| Path | Contents |
|---|---|
| `src/model.py` | Q-network: 2 hidden layers of 128 units (ReLU) |
| `src/replay_memory.py` | Experience replay buffer |
| `src/agent.py` | DQN/DDQN agent: ε-greedy actions, learning step, soft target update, save/load |
| `src/train.py` | Training script (logs to W&B, saves models) |
| `src/test.py` | 100-episode greedy test, duration chart, JSON summary, optional video |
| `models/` | Trained networks: `<run>.pt` (last) and `<run>_best.pt` (best 100-episode average) |
| `results/` | Test results per run: `test_<run>.json` (mean/std/min/max duration) and `test_<run>.png` |
| `videos/` | Short recordings of trained agents (Gymnasium `RecordVideo`) |
| `charts/` | Charts exported from W&B |

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
wandb login            # paste your API key
```

To log to the shared team project, set the W&B entity first:

```bash
export WANDB_ENTITY=omarreda-cairo-university            # Linux/macOS
$env:WANDB_ENTITY = "omarreda-cairo-university"           # Windows PowerShell
```

To run without W&B, set `WANDB_MODE=disabled`.

## Training

```bash
python -m src.train --env <ENV> --algo <dqn|ddqn> [options]
```

| Option | Default | Meaning |
|---|---|---|
| `--env` | `CartPole-v1` | `CartPole-v1`, `Acrobot-v1` or `MountainCar-v0` |
| `--algo` | `dqn` | `dqn` or `ddqn` |
| `--episodes` | 500 / 300 / 1000 | training episodes (CartPole / Acrobot / MountainCar) |
| `--gamma` | 0.99 | discount factor |
| `--eps-decay` | 0.995 | ε is multiplied by this after every episode |
| `--eps-end` | 0.05 | minimum ε |
| `--lr` | 1e-3 | learning rate (AdamW) |
| `--memory-size` | 10000 | replay memory size |
| `--batch-size` | 64 | learning batch size |
| `--tau` | 0.005 | soft target-network update rate |
| `--hidden` | 128 | hidden layer width |
| `--shaping` | 0 (off) | MountainCar only: reward-shaping scale (see below) |
| `--seed` | 0 | random seed |
| `--tag` | | suffix for the run and model name |

The run name is `<algo>_<env>_<tag>`, for example `dqn_MountainCar-v0_s0`.

### Examples

```bash
# CartPole, default settings
python -m src.train --env CartPole-v1 --algo dqn
python -m src.train --env CartPole-v1 --algo ddqn

# CartPole, main seeded runs
python -m src.train --env CartPole-v1 --algo dqn --episodes 1000 --eps-decay 0.99 --lr 5e-4 --seed 0 --tag s0

# Acrobot, default settings
python -m src.train --env Acrobot-v1 --algo dqn

# MountainCar, main settings (with reward shaping)
python -m src.train --env MountainCar-v0 --algo dqn --shaping 300 --eps-decay 0.99 \
    --memory-size 50000 --episodes 1000 --seed 0 --tag s0

# Hyperparameter experiment: change one setting and give it its own tag
python -m src.train --env Acrobot-v1 --algo dqn --gamma 0.95 --tag g0.95
```

### Reward shaping for MountainCar

MountainCar gives −1 on every step, and a random agent almost never reaches the flag, so plain DQN/DDQN never learn (see `dqn_MountainCar-v0_default_s0` and `dqn_MountainCar-v0_noshaping_s0`). `--shaping K` adds potential-based shaping during training:

```
shaped reward = r + γ·Φ(s') − Φ(s),   Φ(s) = K · |velocity|
```

This rewards building speed without changing the optimal policy (Ng et al., 1999). It is used only for learning. The logged rewards and all test results use the real environment reward.

## Testing

```bash
python -m src.test --env <ENV> --algo <dqn|ddqn> --tag <tag> --best [--video 2]
```

- Runs **100 greedy episodes** (no exploration) with fixed seeds 1000–1099, on the unmodified environment.
- `--best` loads the best checkpoint (`<run>_best.pt`); without it, the last one.
- Writes `results/test_<run>.json` and `results/test_<run>.png` (episode duration per test episode) and logs a `test_<run>` run to W&B.
- `--video N` records the first N test episodes to `videos/`.

Example:

```bash
python -m src.test --env MountainCar-v0 --algo ddqn --tag s0 --best --video 2
```

## Main results (100 test episodes, duration mean ± std)

| Environment | DQN | DDQN | Notes |
|---|---|---|---|
| CartPole-v1 (500 = perfect) | 500 ± 0 / 312 ± 126 | 457 ± 138 / 440 ± 144 | seeds 0 / 1 |
| Acrobot-v1 (lower is better) | 83.8 ± 11.1 | 80.5 ± 13.4 | default settings |
| MountainCar-v0 (lower is better, 200 = fail) | 102.7 ± 8.8 / 133.2 ± 42.1 | 102.2 ± 13.7 / 99.3 ± 9.1 | seeds 0 / 1, with shaping |
| MountainCar-v0, no shaping | 200 ± 0 | 200 ± 0 | never reached the flag |

Full results, hyperparameter experiments and answers to the assignment questions are in the report.

## Weights & Biases

All runs are in the team project `omarreda-cairo-university/rl-assignment-3`:
https://forge.coreweave.com/wandb/omarreda-cairo-university/rl-assignment-3

Training runs log per episode: `episode_reward`, `episode_length`, `avg_reward_100`, `epsilon`, `loss`, `elapsed_sec`, and `train_time_sec` at the end. Test runs (`test_<run>`) log each test episode's duration plus the summary statistics.
