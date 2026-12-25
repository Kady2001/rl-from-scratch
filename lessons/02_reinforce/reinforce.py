import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

GAMMA = 0.99
LR = 1e-3
EPISODES = 1000
EVAL_EVERY = 50
SEED = 0


def mlp(in_dim, out_dim):
    return nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, out_dim))


def play(env, policy, seed=None):
    state, _ = env.reset(seed=seed)
    log_probs, rewards = [], []
    while True:
        dist = Categorical(logits=policy(torch.as_tensor(state)))
        action = dist.sample()
        log_probs.append(dist.log_prob(action))
        state, reward, terminated, truncated, _ = env.step(action.item())
        rewards.append(reward)
        if terminated or truncated:
            return torch.stack(log_probs), rewards


def discounted_returns(rewards):
    returns = [0.0] * len(rewards)
    G = 0.0
    for t in reversed(range(len(rewards))):
        G = rewards[t] + GAMMA * G
        returns[t] = G
    return torch.tensor(returns)


def update(optimizer, log_probs, rewards):
    G = discounted_returns(rewards)
    G = (G - G.mean()) / (G.std(unbiased=False) + 1e-8)
    loss = -(log_probs * G).sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


@torch.no_grad()
def evaluate(policy):
    env = gym.make("CartPole-v1")
    scores = []
    for seed in range(10000, 10010):
        state, _ = env.reset(seed=seed)
        score, done = 0.0, False
        while not done:
            action = int(policy(torch.as_tensor(state)).argmax())
            state, reward, terminated, truncated, _ = env.step(action)
            score += reward
            done = terminated or truncated
        scores.append(score)
    env.close()
    return np.mean(scores)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    env = gym.make("CartPole-v1")
    policy = mlp(4, 2)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LR)
    print(f"Trước khi học: {evaluate(policy):.1f} điểm/ván")

    scores = []
    for episode in range(1, EPISODES + 1):
        log_probs, rewards = play(env, policy, SEED if episode == 1 else None)
        update(optimizer, log_probs, rewards)
        scores.append(sum(rewards))
        if episode % EVAL_EVERY == 0:
            print(f"Ván {episode:4d} | Điểm TB khi thu dữ liệu: {np.mean(scores[-EVAL_EVERY:]):5.1f} | "
                  f"Điểm đánh giá: {evaluate(policy):5.1f}")

    print(f"Sau khi học:   {evaluate(policy):.1f} điểm/ván")
    env.close()


if __name__ == "__main__":
    main()
