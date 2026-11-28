import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from src.model import QNetwork
from src.replay_memory import ReplayMemory


class DQNAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        double=False,        # False -> DQN, True -> DDQN
        gamma=0.99,          # discount factor
        lr=1e-3,             # NN learning rate
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=0.995,     # epsilon decay rate (multiplied every episode)
        memory_size=10000,   # replay memory size
        batch_size=64,       # learning batch size
        tau=0.005,           # soft target update rate
        hidden=128,          # width of the two hidden layers
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_dim = action_dim
        self.hidden = hidden
        self.double = double
        self.gamma = gamma
        self.epsilon = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.batch_size = batch_size
        self.tau = tau

        self.policy_net = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=lr)
        self.memory = ReplayMemory(memory_size)

    def select_action(self, state, greedy=False):
        """Epsilon-greedy: explore randomly with prob epsilon, else exploit."""
        if not greedy and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return self.policy_net(s).argmax(dim=1).item()

    def decay_epsilon(self):
        self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)

    def learn(self):
        if len(self.memory) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        states, actions = states.to(self.device), actions.to(self.device)
        rewards, dones = rewards.to(self.device), dones.to(self.device)
        next_states = next_states.to(self.device)

        # Q(s, a) for the actions that were actually taken
        q_values = self.policy_net(states).gather(1, actions)

        with torch.no_grad():
            if self.double:
                # DDQN: policy net CHOOSES the action, target net EVALUATES it
                best_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, best_actions)
            else:
                # DQN: target net both chooses and evaluates (max)
                next_q = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            targets = rewards + self.gamma * next_q * (1 - dones)

        loss = F.smooth_l1_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()

        self._soft_update()
        return loss.item()

    def _soft_update(self):
        """target <- tau * policy + (1 - tau) * target"""
        for tp, pp in zip(self.target_net.parameters(), self.policy_net.parameters()):
            tp.data.copy_(self.tau * pp.data + (1 - self.tau) * tp.data)

    def save(self, path):
        # Store the network width with the weights so test.py can rebuild the same net.
        torch.save({"state_dict": self.policy_net.state_dict(), "hidden": self.hidden}, path)

    @staticmethod
    def read_checkpoint(path):
        """Returns (state_dict, hidden). Older checkpoints hold only weights (hidden=128)."""
        ckpt = torch.load(path, map_location="cpu")
        if "state_dict" in ckpt:
            return ckpt["state_dict"], ckpt["hidden"]
        return ckpt, 128

    def load(self, path):
        state_dict, _ = self.read_checkpoint(path)
        self.policy_net.load_state_dict(state_dict)
        self.target_net.load_state_dict(self.policy_net.state_dict())