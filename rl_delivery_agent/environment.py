"""
Delivery Agent RL Environment
States : (row, col, battery_level)
Actions: 0=Up, 1=Down, 2=Left, 3=Right, 4=Recharge (if at charger)
Goal   : Maximize deliveries with minimum cost
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, List, Set, Optional

@dataclass
class EnvConfig:
    grid_size: int = 6
    battery_capacity: int = 20
    delivery_reward: float = 20.0
    step_cost: float = -1.0
    dead_battery_penalty: float = -20.0
    recharge_reward: float = 2.0
    obstacle_penalty: float = -1.0
    max_steps: int = 100

    # Fixed layout
    chargers: List[Tuple[int,int]] = field(default_factory=lambda: [(0,0),(5,5)])
    deliveries: List[Tuple[int,int]] = field(default_factory=lambda: [(0,5),(5,0),(2,2),(3,4),(1,3),(4,1)])
    obstacles: List[Tuple[int,int]] = field(default_factory=lambda: [(1,1),(2,3),(3,2),(4,4)])


class DeliveryEnv:
    """Grid-world delivery environment for Q-learning."""

    ACTIONS = [(-1,0),(1,0),(0,-1),(0,1)]  # up, down, left, right
    ACTION_NAMES = ["Up","Down","Left","Right"]

    def __init__(self, config: Optional[EnvConfig] = None):
        self.cfg = config or EnvConfig()
        G = self.cfg.grid_size
        self._charger_set: Set = set(map(tuple, self.cfg.chargers))
        self._delivery_set: Set = set(map(tuple, self.cfg.deliveries))
        self._obstacle_set: Set = set(map(tuple, self.cfg.obstacles))
        self.reset()

    # ── Public API ─────────────────────────────────────────────────────────

    def reset(self) -> Tuple:
        self.row = 0
        self.col = 0
        self.battery = self.cfg.battery_capacity
        self.steps = 0
        self.total_reward = 0.0
        self.deliveries_made = 0
        self.delivered: Set = set()
        self.done = False
        self.history: List[dict] = []
        return self._state()

    def step(self, action: int) -> Tuple:
        """Returns (next_state, reward, done, info)."""
        assert 0 <= action <= 3, f"Invalid action {action}"
        if self.done:
            return self._state(), 0.0, True, {}

        dr, dc = self.ACTIONS[action]
        nr, nc = self.row + dr, self.col + dc
        reward = self.cfg.step_cost

        # Boundary / obstacle check
        if not self._valid(nr, nc):
            nr, nc = self.row, self.col   # stay in place
            reward += self.cfg.obstacle_penalty

        self.row, self.col = nr, nc
        self.battery -= 1

        # Delivery
        pos = (self.row, self.col)
        if pos in self._delivery_set and pos not in self.delivered:
            self.delivered.add(pos)
            self.deliveries_made += 1
            reward += self.cfg.delivery_reward

        # Charger
        if pos in self._charger_set:
            reward += self.cfg.recharge_reward
            self.battery = self.cfg.battery_capacity

        # Terminal conditions (only if not recharged)
        elif self.battery <= 0:
            reward += self.cfg.dead_battery_penalty
            self.done = True

        self.steps += 1
        if self.steps >= self.cfg.max_steps:
            self.done = True

        self.total_reward += reward

        info = {
            "position": (self.row, self.col),
            "battery": self.battery,
            "deliveries": self.deliveries_made,
            "action_name": self.ACTION_NAMES[action],
        }
        self.history.append(info)
        return self._state(), reward, self.done, info

    def state_space_size(self) -> Tuple[int,int,int]:
        G = self.cfg.grid_size
        return (G, G, self.cfg.battery_capacity + 1)

    def action_space_size(self) -> int:
        return 4

    def render_text(self) -> str:
        G = self.cfg.grid_size
        lines = []
        for r in range(G):
            row_chars = []
            for c in range(G):
                pos = (r, c)
                if (r, c) == (self.row, self.col):
                    row_chars.append("A")
                elif pos in self._obstacle_set:
                    row_chars.append("#")
                elif pos in self._charger_set:
                    row_chars.append("C")
                elif pos in self._delivery_set:
                    row_chars.append("✓" if pos in self.delivered else "D")
                else:
                    row_chars.append(".")
            lines.append(" ".join(row_chars))
        lines.append(f"Battery: {self.battery}/{self.cfg.battery_capacity}  "
                     f"Deliveries: {self.deliveries_made}  Steps: {self.steps}")
        return "\n".join(lines)

    # ── Private ─────────────────────────────────────────────────────────────

    def _state(self) -> Tuple[int,int,int]:
        return (self.row, self.col, self.battery)

    def _valid(self, r: int, c: int) -> bool:
        G = self.cfg.grid_size
        return 0 <= r < G and 0 <= c < G and (r, c) not in self._obstacle_set
