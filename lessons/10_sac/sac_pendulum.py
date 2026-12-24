import copy
import math

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

GAMMA = 0.99
TAU = 0.005
LR = 3e-4
BATCH = 64
ALPHA = 0.2
STEPS = 20_000
WARMUP = 1_000
EVAL_EVERY = 5_000
SEED = 42


def mlp(in_dim, out_dim):
    return nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, out_dim))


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


def sample_action(actor, s, deterministic=False):
    mu, log_std = actor(s).chunk(2, dim=-1)
    dist = Normal(mu, log_std.clamp(-20, 2).exp())
    u = mu if deterministic else dist.rsample()
    log_det = 2 * (math.log(2) - u - F.softplus(-2 * u))
    logp = (dist.log_prob(u) - log_det).sum(dim=-1, keepdim=True)
    return torch.tanh(u), logp


@torch.no_grad()
def act(actor, state, deterministic=False):
    return sample_action(actor, torch.as_tensor(state), deterministic)[0].numpy()


@torch.no_grad()
def soft_update(net, target):
    for p, p_target in zip(net.parameters(), target.parameters()):
        p_target.mul_(1 - TAU).add_(TAU * p)


def update(batch, actor, q1, q2, q1_target, q2_target, actor_opt, q_opt):
    s, a, r, s2, done = batch
    with torch.no_grad():
        a2, logp2 = sample_action(actor, s2)
        next_q = torch.minimum(Q(q1_target, s2, a2), Q(q2_target, s2, a2))
        y = r + GAMMA * (1 - done) * (next_q - ALPHA * logp2)
    q_loss = F.mse_loss(Q(q1, s, a), y) + F.mse_loss(Q(q2, s, a), y)
    q_opt.zero_grad()
    q_loss.backward()
    q_opt.step()

    a_new, logp = sample_action(actor, s)
    actor_loss = (ALPHA * logp - torch.minimum(Q(q1, s, a_new), Q(q2, s, a_new))).mean()
    actor_opt.zero_grad()
    actor_loss.backward()
    actor_opt.step()

    soft_update(q1, q1_target)
    soft_update(q2, q2_target)


def evaluate(actor):
    env = gym.make("Pendulum-v1")
    scores = []
    for seed in range(10000, 10010):
        state, _ = env.reset(seed=seed)
        score, done = 0.0, False
        while not done:
            state, reward, terminated, truncated, _ = env.step(2.0 * act(actor, state, deterministic=True))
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

    actor = mlp(3, 2)
    q1, q2 = mlp(4, 1), mlp(4, 1)
    q1_target = copy.deepcopy(q1).requires_grad_(False)
    q2_target = copy.deepcopy(q2).requires_grad_(False)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=LR)
    q_opt = torch.optim.Adam([*q1.parameters(), *q2.parameters()], lr=LR)
    buffer = ReplayBuffer()
    print(f"Trước khi học: {evaluate(actor):.1f} điểm/ván")

    state, _ = env.reset(seed=SEED)
    for t in range(1, STEPS + 1):
        if t <= WARMUP:
            action = rng.uniform(-1, 1, size=1).astype(np.float32)
        else:
            action = act(actor, state)
        next_state, reward, terminated, truncated, _ = env.step(2.0 * action)
        buffer.add(state, action, reward, next_state, terminated)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()

        if t > WARMUP:
            update(buffer.sample(BATCH, rng), actor, q1, q2, q1_target, q2_target, actor_opt, q_opt)
        if t % EVAL_EVERY == 0:
            print(f"Bước {t:6d} | Điểm đánh giá: {evaluate(actor):7.1f}")

    print(f"Sau khi học:   {evaluate(actor):.1f} điểm/ván")
    env.close()


if __name__ == "__main__":
    main()
