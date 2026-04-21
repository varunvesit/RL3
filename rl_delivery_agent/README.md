# RL Delivery Agent

A reinforcement learning project implementing Q-Learning for a delivery robot
navigating a grid world with battery constraints.

## Problem Setup

| Component    | Description                                      |
|--------------|--------------------------------------------------|
| **States**   | `(row, col, battery_level)` — position + energy |
| **Actions**  | Up, Down, Left, Right                            |
| **Goal**     | Maximize deliveries, minimize cost               |
| **Rewards**  | +20 delivery, −1 step, −20 dead battery, +2 recharge |

Grid layout (6×6):
- `⚡` Chargers at (0,0) and (5,5)
- `📦` Delivery spots scattered across grid
- `▪` Obstacles blocking movement
- `🤖` Agent (starts at top-left)

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the web dashboard
python app.py

# 3. Open browser
#    http://localhost:5000
```

## Project Structure

```
rl_delivery_agent/
├── environment.py      # DeliveryEnv class (states, actions, rewards)
├── agent.py            # QLearningAgent + Trainer
├── app.py              # Flask web server with SSE live streaming
├── templates/
│   └── index.html      # Full 4-tab dashboard frontend
└── requirements.txt
```

## Dashboard Tabs

| Tab          | Features                                              |
|--------------|-------------------------------------------------------|
| 🎯 Training  | Live grid animation, reward/delivery charts, episode log |
| 🗺️ Heatmap  | Q-value visualization + learned policy arrows         |
| 🕹️ Interact | Manual control (keyboard/buttons) + policy playback   |
| 📊 Analysis  | Hyperparameter sliders, smoothed metrics, epsilon decay |

## CLI Training (no web)

```bash
python agent.py
```

## Hyperparameters

| Parameter        | Default | Description                  |
|------------------|---------|------------------------------|
| Learning rate α  | 0.10    | Q-table update step size     |
| Discount γ       | 0.95    | Future reward discount       |
| Epsilon decay    | 0.995   | Exploration → exploitation   |
| Battery capacity | 20      | Max battery before dead      |
| Episodes         | 200     | Training episodes            |

## Algorithm: Q-Learning

```
Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') − Q(s,a)]
```

- **Exploration**: ε-greedy (epsilon decays each episode)
- **State space**: 6×6×21 = 756 states
- **Q-table**: 756 × 4 = 3,024 values

## Tips

- Watch the battery bar — plan routes to chargers before running out
- After ~100 episodes the agent learns to visit chargers strategically
- Use the Interact tab to manually test vs the trained policy
- Adjust delivery reward vs step cost to change agent behavior
