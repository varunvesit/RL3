"""
Q-Learning Agent for the Delivery environment.
"""

import numpy as np
import json
import os
from typing import Tuple, Optional
from environment import DeliveryEnv, EnvConfig


class QLearningAgent:
    """Tabular Q-Learning with epsilon-greedy exploration."""

    def __init__(self, env: DeliveryEnv, lr: float = 0.1, gamma: float = 0.95,
                 epsilon: float = 1.0, epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.995):
        self.env = env
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        G, _, B = env.state_space_size()
        self.q_table = np.zeros((G, G, B + 1, env.action_space_size()))

    def choose_action(self, state: Tuple[int,int,int]) -> int:
        if np.random.random() < self.epsilon:
            return np.random.randint(self.env.action_space_size())
        r, c, b = state
        return int(np.argmax(self.q_table[r, c, b]))

    def best_action(self, state: Tuple[int,int,int]) -> int:
        r, c, b = state
        return int(np.argmax(self.q_table[r, c, b]))

    def update(self, state, action, reward, next_state, done):
        r, c, b = state
        nr, nc, nb = next_state
        old = self.q_table[r, c, b, action]
        best_next = 0.0 if done else float(np.max(self.q_table[nr, nc, nb]))
        td_target = reward + self.gamma * best_next
        self.q_table[r, c, b, action] += self.lr * (td_target - old)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str = "q_table.npy"):
        np.save(path, self.q_table)
        print(f"Q-table saved to {path}")

    def load(self, path: str = "q_table.npy"):
        if os.path.exists(path):
            self.q_table = np.load(path)
            self.epsilon = self.epsilon_min
            print(f"Q-table loaded from {path}")
        else:
            print(f"No saved Q-table found at {path}")


class Trainer:
    """Runs training loop and collects metrics."""

    def __init__(self, agent: QLearningAgent, episodes: int = 300):
        self.agent = agent
        self.episodes = episodes
        self.rewards_history = []
        self.delivery_history = []
        self.epsilon_history = []
        self.step_history = []

    def train(self, verbose: bool = True, callback=None):
        for ep in range(1, self.episodes + 1):
            state = self.agent.env.reset()
            ep_reward = 0.0
            done = False

            while not done:
                action = self.agent.choose_action(state)
                next_state, reward, done, info = self.agent.env.step(action)
                self.agent.update(state, action, reward, next_state, done)
                state = next_state
                ep_reward += reward

            self.agent.decay_epsilon()
            env = self.agent.env

            self.rewards_history.append(ep_reward)
            self.delivery_history.append(env.deliveries_made)
            self.epsilon_history.append(self.agent.epsilon)
            self.step_history.append(env.steps)

            if callback:
                callback(ep, ep_reward, env.deliveries_made, self.agent.epsilon)

            if verbose and ep % 50 == 0:
                avg = np.mean(self.rewards_history[-50:])
                avg_del = np.mean(self.delivery_history[-50:])
                print(f"Episode {ep:4d}/{self.episodes}  "
                      f"Avg Reward: {avg:7.2f}  "
                      f"Avg Deliveries: {avg_del:.2f}  "
                      f"Epsilon: {self.agent.epsilon:.4f}")

        return {
            "rewards": self.rewards_history,
            "deliveries": self.delivery_history,
            "epsilon": self.epsilon_history,
            "steps": self.step_history,
        }

    def metrics_summary(self) -> dict:
        if not self.rewards_history:
            return {}
        r = self.rewards_history
        d = self.delivery_history
        w = 20
        return {
            "total_episodes": len(r),
            "best_reward": float(max(r)),
            "avg_reward_last_20": float(np.mean(r[-w:])),
            "avg_deliveries_last_20": float(np.mean(d[-w:])),
            "max_deliveries": int(max(d)),
            "final_epsilon": float(self.agent.epsilon),
        }


if __name__ == "__main__":
    cfg = EnvConfig()
    env = DeliveryEnv(cfg)
    agent = QLearningAgent(env, lr=0.1, gamma=0.95, epsilon=1.0,
                           epsilon_decay=0.995, epsilon_min=0.01)
    trainer = Trainer(agent, episodes=300)
    metrics = trainer.train(verbose=True)
    agent.save()
    print("\n── Summary ──")
    for k, v in trainer.metrics_summary().items():
        print(f"  {k}: {v}")
