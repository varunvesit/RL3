"""
Flask web server for RL Delivery Agent Dashboard.
Run:  python app.py
Open: http://localhost:5000
"""

import json, time, threading, queue
from flask import Flask, render_template, jsonify, request, Response, stream_with_context
import numpy as np

from environment import DeliveryEnv, EnvConfig
from agent import QLearningAgent, Trainer

app = Flask(__name__)

# ── Shared training state ─────────────────────────────────────────────────
train_queue: queue.Queue = queue.Queue(maxsize=500)
train_state = {
    "running": False,
    "paused": False,
    "episode": 0,
    "total_episodes": 200,
    "rewards": [],
    "deliveries": [],
    "epsilon_hist": [],
    "steps_hist": [],
    "last_ep_data": {},
}
lock = threading.Lock()

# Global env / agent (re-created on reset)
env: DeliveryEnv = None
agent: QLearningAgent = None
cfg: EnvConfig = None

def make_env_agent(params: dict = None):
    global env, agent, cfg
    p = params or {}
    cfg = EnvConfig(
        battery_capacity=int(p.get("battery", 20)),
        delivery_reward=float(p.get("del_rew", 20)),
        step_cost=-abs(float(p.get("step_cost", 1))),
        dead_battery_penalty=-abs(float(p.get("dead_pen", 20))),
        max_steps=int(p.get("max_steps", 100)),
    )
    env = DeliveryEnv(cfg)
    agent = QLearningAgent(
        env,
        lr=float(p.get("lr", 0.1)),
        gamma=float(p.get("gamma", 0.95)),
        epsilon=float(p.get("epsilon", 1.0)),
        epsilon_decay=float(p.get("eps_decay", 0.995)),
        epsilon_min=0.01,
    )

make_env_agent()

# ── Training thread ───────────────────────────────────────────────────────
def training_thread(episodes: int):
    global train_state
    for ep in range(1, episodes + 1):
        with lock:
            if not train_state["running"]:
                break

        # Wait if paused
        while train_state["paused"] and train_state["running"]:
            time.sleep(0.05)

        state = env.reset()
        done = False
        ep_frames = []

        while not done:
            action = agent.choose_action(state)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            ep_frames.append({
                "r": env.row, "c": env.col,
                "bat": env.battery,
                "delivered": list(map(list, env.delivered)),
                "reward": round(reward, 2),
                "action": env.ACTION_NAMES[action],
                "done": done,
            })

        agent.decay_epsilon()
        ep_reward = env.total_reward
        ep_del = env.deliveries_made
        ep_steps = env.steps

        with lock:
            train_state["episode"] = ep
            train_state["rewards"].append(round(ep_reward, 2))
            train_state["deliveries"].append(ep_del)
            train_state["epsilon_hist"].append(round(agent.epsilon, 4))
            train_state["steps_hist"].append(ep_steps)
            train_state["last_ep_data"] = {
                "ep": ep,
                "reward": round(ep_reward, 2),
                "deliveries": ep_del,
                "epsilon": round(agent.epsilon, 4),
                "steps": ep_steps,
                "frames": ep_frames[-1:],  # last frame only for SSE
            }

        try:
            train_queue.put_nowait(json.dumps(train_state["last_ep_data"]))
        except queue.Full:
            pass

        # Small sleep so browser can keep up
        time.sleep(0.01)

    with lock:
        train_state["running"] = False

# ── Routes ────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/config")
def get_config():
    c = env.cfg
    return jsonify({
        "grid": c.grid_size,
        "battery": c.battery_capacity,
        "chargers": c.chargers,
        "deliveries": c.deliveries,
        "obstacles": c.obstacles,
        "del_rew": c.delivery_reward,
        "step_cost": abs(c.step_cost),
        "dead_pen": abs(c.dead_battery_penalty),
    })

@app.route("/api/train/start", methods=["POST"])
def train_start():
    global train_state, train_queue
    data = request.json or {}
    episodes = int(data.get("episodes", 200))
    params = data.get("params", {})

    if train_state["running"]:
        return jsonify({"status": "already_running"})

    # Re-init
    make_env_agent(params)
    train_queue = queue.Queue(maxsize=500)
    with lock:
        train_state.update({
            "running": True, "paused": False, "episode": 0,
            "total_episodes": episodes, "rewards": [], "deliveries": [],
            "epsilon_hist": [], "steps_hist": [], "last_ep_data": {},
        })

    t = threading.Thread(target=training_thread, args=(episodes,), daemon=True)
    t.start()
    return jsonify({"status": "started", "episodes": episodes})

@app.route("/api/train/pause", methods=["POST"])
def train_pause():
    with lock:
        train_state["paused"] = not train_state["paused"]
    return jsonify({"paused": train_state["paused"]})

@app.route("/api/train/stop", methods=["POST"])
def train_stop():
    with lock:
        train_state["running"] = False
    return jsonify({"status": "stopped"})

@app.route("/api/train/reset", methods=["POST"])
def train_reset():
    global train_state, train_queue
    with lock:
        train_state["running"] = False
    time.sleep(0.1)
    make_env_agent()
    train_queue = queue.Queue(maxsize=500)
    with lock:
        train_state.update({
            "running": False, "paused": False, "episode": 0,
            "rewards": [], "deliveries": [], "epsilon_hist": [],
            "steps_hist": [], "last_ep_data": {},
        })
    return jsonify({"status": "reset"})

@app.route("/api/train/status")
def train_status():
    with lock:
        return jsonify(dict(train_state, frames=None))

@app.route("/api/train/history")
def train_history():
    with lock:
        return jsonify({
            "rewards": train_state["rewards"],
            "deliveries": train_state["deliveries"],
            "epsilon": train_state["epsilon_hist"],
            "steps": train_state["steps_hist"],
        })

@app.route("/api/train/stream")
def train_stream():
    """Server-Sent Events endpoint for live episode updates."""
    def generate():
        yield "data: {\"type\":\"connected\"}\n\n"
        while True:
            try:
                msg = train_queue.get(timeout=1.0)
                yield f"data: {msg}\n\n"
            except queue.Empty:
                yield "data: {\"type\":\"heartbeat\"}\n\n"
                if not train_state["running"]:
                    yield "data: {\"type\":\"done\"}\n\n"
                    break
    return Response(stream_with_context(generate()),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache",
                             "X-Accel-Buffering": "no"})

@app.route("/api/qtable")
def get_qtable():
    """Return best Q-values and policy for heatmap visualization."""
    G = env.cfg.grid_size
    B = env.cfg.battery_capacity
    heatmap = []
    policy = []
    mid_bat = B // 2

    for r in range(G):
        row_h, row_p = [], []
        for c in range(G):
            qvals = agent.q_table[r, c, mid_bat].tolist()
            best_a = int(np.argmax(qvals))
            best_v = float(np.max(qvals))
            row_h.append(round(best_v, 2))
            row_p.append(best_a)
        heatmap.append(row_h)
        policy.append(row_p)

    return jsonify({"heatmap": heatmap, "policy": policy,
                    "action_names": env.ACTION_NAMES})

@app.route("/api/interact/reset", methods=["POST"])
def interact_reset():
    state = env.reset()
    return jsonify({
        "state": list(state),
        "done": env.done,
        "battery": env.battery,
        "deliveries": env.deliveries_made,
        "total_reward": env.total_reward,
        "delivered": list(map(list, env.delivered)),
    })

@app.route("/api/interact/step", methods=["POST"])
def interact_step():
    data = request.json or {}
    action = data.get("action")
    use_policy = data.get("use_policy", False)

    if env.done:
        return jsonify({"error": "episode_done", "done": True})

    state = (env.row, env.col, env.battery)
    if use_policy:
        action = agent.best_action(state)
    elif action is None:
        return jsonify({"error": "no_action"}), 400

    next_state, reward, done, info = env.step(int(action))
    return jsonify({
        "state": list(next_state),
        "reward": round(reward, 2),
        "done": done,
        "battery": env.battery,
        "deliveries": env.deliveries_made,
        "total_reward": round(env.total_reward, 2),
        "delivered": list(map(list, env.delivered)),
        "action_name": env.ACTION_NAMES[int(action)],
    })

@app.route("/api/metrics")
def get_metrics():
    with lock:
        r = train_state["rewards"]
        d = train_state["deliveries"]
        if not r:
            return jsonify({})
        w = 20
        smooth = [float(np.mean(r[max(0,i-w+1):i+1])) for i in range(len(r))]
        return jsonify({
            "best_reward": max(r),
            "avg_reward_last20": round(float(np.mean(r[-w:])), 2),
            "avg_deliveries_last20": round(float(np.mean(d[-w:])), 2),
            "max_deliveries": max(d) if d else 0,
            "smooth_rewards": smooth,
            "total_episodes": len(r),
        })


if __name__ == "__main__":
    print("=" * 50)
    print("  RL Delivery Agent Dashboard")
    print("  Open: http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, threaded=True, port=5000)
