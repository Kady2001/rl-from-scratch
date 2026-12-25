import copy

import gymnasium as gym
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


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    env = gym.make("CartPole-v1")

    q_net = mlp(4, 2)
    q_target = copy.deepcopy(q_net).requires_grad_(False)
    optimizer = torch.optim.Adam(q_net.parameters(), lr=LR)
    buffer = ReplayBuffer()
    print(f"{'Double DQN' if DOUBLE else 'DQN'} | Trước khi học: {evaluate(q_net)[0]:.1f} điểm/ván")

    state, _ = env.reset(seed=SEED)
    for t in range(1, STEPS + 1):
        eps = max(EPS_END, 1 - (1 - EPS_END) * t / EPS_DECAY)
        action = act(q_net, state, eps, rng)
        next_state, reward, terminated, truncated, _ = env.step(action)
        buffer.add(state, action, reward, next_state, terminated)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()

        if t > WARMUP:
            update(buffer.sample(BATCH, rng), q_net, q_target, optimizer)
        if t % TARGET_UPDATE == 0:
            q_target.load_state_dict(q_net.state_dict())
        if t % EVAL_EVERY == 0:
            score, q_pred, q_true = evaluate(q_net)
            print(f"Bước {t:6d} | ε {eps:.2f} | Điểm đánh giá: {score:5.1f} | "
                  f"Q dự đoán {q_pred:6.2f} vs return thật {q_true:6.2f}")

    print(f"Sau khi học:   {evaluate(q_net)[0]:.1f} điểm/ván")
    env.close()


if __name__ == "__main__":
    main()
