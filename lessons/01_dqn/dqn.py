import copy

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GAMMA = 0.99
LR = 5e-4
BATCH = 128
BUFFER = 50_000
EPS_END = 0.05
EPS_DECAY = 20_000
TARGET_UPDATE = 500
MAX_GRAD_NORM = 10.0
STEPS = 100_000
WARMUP = 1_000
EVAL_EVERY = 5_000
DOUBLE = False
SEED = 0
LIVE_PLOT = True
PLOT_EVERY = 1_000
MAX_DISCOUNTED_RETURN = (1 - GAMMA ** 500) / (1 - GAMMA)


def mlp(in_dim, out_dim):
    return nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, out_dim))


class ReplayBuffer:
    def __init__(self, capacity=BUFFER):
        self.data = [np.zeros((capacity, n), dtype=np.float32) for n in (4, 1, 1, 4, 1)]
        self.capacity, self.pos, self.size = capacity, 0, 0

    def add(self, s, a, r, s2, terminated):
        for arr, x in zip(self.data, (s, a, r, s2, terminated)):
            arr[self.pos] = x
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.integers(self.size, size=batch_size)
        return [torch.as_tensor(arr[idx]) for arr in self.data]


@torch.no_grad()
def greedy(q_net, state):
    return int(q_net(torch.as_tensor(state)).argmax())


def act(q_net, state, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(2))
    return greedy(q_net, state)


@torch.no_grad()
def td_target(r, s2, done, q_net, q_target):
    if DOUBLE:
        a2 = q_net(s2).argmax(dim=1, keepdim=True)
        next_q = q_target(s2).gather(1, a2)
    else:
        next_q = q_target(s2).max(dim=1, keepdim=True).values
    return r + GAMMA * (1 - done) * next_q


def update(batch, q_net, q_target, optimizer):
    s, a, r, s2, done = batch
    y = td_target(r, s2, done, q_net, q_target)
    loss = F.smooth_l1_loss(q_net(s).gather(1, a.long()), y)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q_net.parameters(), MAX_GRAD_NORM)
    optimizer.step()


@torch.no_grad()
def evaluate(q_net):
    env = gym.make("CartPole-v1")
    scores, q_preds, q_trues = [], [], []
    for seed in range(10000, 10010):
        state, _ = env.reset(seed=seed)
        q_preds.append(q_net(torch.as_tensor(state)).max().item())
        score, discounted, discount, done = 0.0, 0.0, 1.0, False
        while not done:
            state, reward, terminated, truncated, _ = env.step(greedy(q_net, state))
            score += reward
            discounted += discount * reward
            discount *= GAMMA
            done = terminated or truncated
        scores.append(score)
        q_trues.append(discounted)
    env.close()
    return np.mean(scores), np.mean(q_preds), np.mean(q_trues)


class LivePlot:
    BLUE, LIGHT_BLUE, ORANGE = "#257de0", "#84b9f3", "#f47230"
    INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

    def __init__(self, title):
        plt.ion()
        self.fig, (ax_score, self.ax_q) = plt.subplots(1, 2, figsize=(12, 4.5))
        self.fig.canvas.manager.set_window_title(title)
        self.fig.suptitle(title, color=self.INK)
        self.train, = ax_score.plot([], [], color=self.LIGHT_BLUE, lw=1, label="Ván train")
        self.score, = ax_score.plot([], [], color=self.ORANGE, lw=2, marker="o", ms=8,
                                    label="Đánh giá (TB 10 ván)")
        self.q_pred, = self.ax_q.plot([], [], color=self.BLUE, lw=2, marker="o", ms=8,
                                      label="Q dự đoán: max Q(s₀)")
        self.q_true, = self.ax_q.plot([], [], color=self.ORANGE, lw=2, marker="o", ms=8,
                                      label="Return chiết khấu thật")
        self.ax_q.axhline(MAX_DISCOUNTED_RETURN, color=self.MUTED, lw=1, ls="--")
        self.ax_q.annotate(f"tối đa {MAX_DISCOUNTED_RETURN:.2f}", (STEPS, MAX_DISCOUNTED_RETURN),
                           xytext=(0, 4), textcoords="offset points", ha="right", color=self.MUTED)
        ax_score.set_ylim(0, 520)
        for ax, name in ((ax_score, "Điểm mỗi ván (tối đa 500)"), (self.ax_q, "Q(s₀): dự đoán vs thật")):
            ax.set_title(name, color=self.INK, loc="left")
            ax.set_xlim(0, STEPS)
            ax.set_xlabel("Bước", color=self.MUTED)
            ax.tick_params(colors=self.MUTED)
            ax.grid(color=self.GRID, lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(self.AXIS)
        ax_score.legend(frameon=False, loc="upper left", labelcolor=self.INK)
        self.ax_q.legend(frameon=False, loc="upper left", labelcolor=self.INK)
        self.fig.tight_layout()

    def add(self, line, t, y):
        line.set_data(np.append(line.get_xdata(), t), np.append(line.get_ydata(), y))

    def refresh(self):
        values = np.concatenate([self.q_pred.get_ydata(), self.q_true.get_ydata(), [0.0]])
        self.ax_q.set_ylim(min(0.0, values.min()), 1.35 * max(MAX_DISCOUNTED_RETURN, values.max()))
        plt.pause(0.001)

    def keep_open(self):
        plt.ioff()
        plt.show()


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    env = gym.make("CartPole-v1")

    q_net = mlp(4, 2)
    q_target = copy.deepcopy(q_net).requires_grad_(False)
    optimizer = torch.optim.Adam(q_net.parameters(), lr=LR)
    buffer = ReplayBuffer()
    name = "Double DQN" if DOUBLE else "DQN"
    plot = LivePlot(f"{name} – CartPole-v1 (seed {SEED})") if LIVE_PLOT else None
    print(f"{name} | Trước khi học: {evaluate(q_net)[0]:.1f} điểm/ván")

    state, _ = env.reset(seed=SEED)
    episode_return = 0.0
    for t in range(1, STEPS + 1):
        eps = max(EPS_END, 1 - (1 - EPS_END) * t / EPS_DECAY)
        action = act(q_net, state, eps, rng)
        next_state, reward, terminated, truncated, _ = env.step(action)
        buffer.add(state, action, reward, next_state, terminated)
        state = next_state
        episode_return += reward
        if terminated or truncated:
            if plot:
                plot.add(plot.train, t, episode_return)
            state, _ = env.reset()
            episode_return = 0.0

        if t > WARMUP:
            update(buffer.sample(BATCH, rng), q_net, q_target, optimizer)
        if t % TARGET_UPDATE == 0:
            q_target.load_state_dict(q_net.state_dict())
        if t % EVAL_EVERY == 0:
            score, q_pred, q_true = evaluate(q_net)
            print(f"Bước {t:6d} | ε {eps:.2f} | Điểm đánh giá: {score:5.1f} | "
                  f"Q dự đoán {q_pred:6.2f} vs return thật {q_true:6.2f}")
            if plot:
                plot.add(plot.score, t, score)
                plot.add(plot.q_pred, t, q_pred)
                plot.add(plot.q_true, t, q_true)
        if plot and t % PLOT_EVERY == 0:
            plot.refresh()

    print(f"Sau khi học:   {evaluate(q_net)[0]:.1f} điểm/ván")
    env.close()
    if plot:
        plot.keep_open()


if __name__ == "__main__":
    main()
