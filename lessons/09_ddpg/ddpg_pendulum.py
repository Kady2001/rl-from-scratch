import copy

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GAMMA = 0.99
TAU = 0.005
LR = 3e-4
BATCH = 64
NOISE = 0.1
STEPS = 20_000
WARMUP = 1_000
EVAL_EVERY = 5_000
SEED = 42


def mlp(in_dim, out_dim, *last):
    return nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, out_dim), *last)


def Q(critic, s, a):
    return critic(torch.cat([s, a], dim=-1))


class ReplayBuffer:
    def __init__(self, capacity=100_000):
        self.data = [np.zeros((capacity, n), dtype=np.float32) for n in (3, 1, 1, 3, 1)]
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
def act(actor, state):
    return actor(torch.as_tensor(state)).numpy()


@torch.no_grad()
def soft_update(net, target):
    for p, p_target in zip(net.parameters(), target.parameters()):
        p_target.mul_(1 - TAU).add_(TAU * p)


def update(batch, actor, critic, actor_target, critic_target, actor_opt, critic_opt):
    s, a, r, s2, done = batch
    with torch.no_grad():
        y = r + GAMMA * (1 - done) * Q(critic_target, s2, actor_target(s2))
    critic_loss = F.mse_loss(Q(critic, s, a), y)
    critic_opt.zero_grad()
    critic_loss.backward()
    critic_opt.step()

    actor_loss = -Q(critic, s, actor(s)).mean()
    actor_opt.zero_grad()
    actor_loss.backward()
    actor_opt.step()

    soft_update(actor, actor_target)
    soft_update(critic, critic_target)


def evaluate(actor):
    env = gym.make("Pendulum-v1")
    scores = []
    for seed in range(10000, 10010):
        state, _ = env.reset(seed=seed)
        score, done = 0.0, False
        while not done:
            state, reward, terminated, truncated, _ = env.step(2.0 * act(actor, state))
            score += reward
            done = terminated or truncated
        scores.append(score)
    env.close()
    return sum(scores) / len(scores)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    env = gym.make("Pendulum-v1")

    actor = mlp(3, 1, nn.Tanh())
    critic = mlp(4, 1)
    actor_target = copy.deepcopy(actor).requires_grad_(False)
    critic_target = copy.deepcopy(critic).requires_grad_(False)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=LR)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=LR)
    buffer = ReplayBuffer()
    print(f"Trước khi học: {evaluate(actor):.1f} điểm/ván")

    state, _ = env.reset(seed=SEED)
    for t in range(1, STEPS + 1):
        if t <= WARMUP:
            action = rng.uniform(-1, 1, size=1).astype(np.float32)
        else:
            action = np.clip(act(actor, state) + NOISE * rng.standard_normal(1), -1, 1).astype(np.float32)
        next_state, reward, terminated, truncated, _ = env.step(2.0 * action)
        buffer.add(state, action, reward, next_state, terminated)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()

        if t > WARMUP:
            update(buffer.sample(BATCH, rng), actor, critic, actor_target, critic_target, actor_opt, critic_opt)
        if t % EVAL_EVERY == 0:
            print(f"Bước {t:6d} | Điểm đánh giá: {evaluate(actor):7.1f}")

    print(f"Sau khi học:   {evaluate(actor):.1f} điểm/ván")
    env.close()


if __name__ == "__main__":
    main()
