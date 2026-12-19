import gymnasium as gym
import torch
from torch import nn
from torch.distributions import Categorical

GAMMA = 0.99
EPSILON = 0.2
LR = 0.01
EPISODES = 12
EPOCHS = 8
UPDATES = 35
SEED = 42


def discounted_returns(rewards):
    returns = [0.0] * len(rewards)
    G = 0.0
    for t in reversed(range(len(rewards))):
        G = rewards[t] + GAMMA * G
        returns[t] = G
    return returns


@torch.no_grad()
def play(env, actor, seed):
    state, _ = env.reset(seed=seed)
    states, actions, old_log_probs, rewards = [], [], [], []
    while True:
        s = torch.as_tensor(state, dtype=torch.float32)
        dist = Categorical(logits=actor(s))
        action = dist.sample()
        states.append(s)
        actions.append(action)
        old_log_probs.append(dist.log_prob(action))
        state, reward, terminated, truncated, _ = env.step(action.item())
        rewards.append(reward)
        if terminated or truncated:
            return states, actions, old_log_probs, rewards


def update_policy(actor, optimizer, states, actions, old_log_probs, advantages):
    for _ in range(EPOCHS):
        dist = Categorical(logits=actor(states))
        ratio = torch.exp(dist.log_prob(actions) - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - EPSILON, 1 + EPSILON) * advantages
        loss = -torch.minimum(surr1, surr2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def evaluate(env, actor):
    torch.manual_seed(10000)
    scores = [sum(play(env, actor, seed)[3]) for seed in range(10000, 10010)]
    return sum(scores) / len(scores)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    env = gym.make("CartPole-v1")
    actor = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
    optimizer = torch.optim.Adam(actor.parameters(), lr=LR)
    print(f"Trước khi học: {evaluate(env, actor):.1f} điểm/ván")
    torch.manual_seed(SEED)

    for i in range(UPDATES):
        states, actions, old_log_probs, returns, scores = [], [], [], [], []
        for j in range(EPISODES):
            s, a, log_p, rewards = play(env, actor, SEED + i * EPISODES + j)
            states.extend(s)
            actions.extend(a)
            old_log_probs.extend(log_p)
            returns.extend(discounted_returns(rewards))
            scores.append(sum(rewards))

        returns = torch.tensor(returns, dtype=torch.float32)
        advantages = (returns - returns.mean()) / (returns.std(unbiased=False) + 1e-8)
        update_policy(actor, optimizer, torch.stack(states), torch.stack(actions),
                      torch.stack(old_log_probs), advantages)
        print(f"Vòng {i + 1:2d} | Điểm TB khi thu dữ liệu: {sum(scores) / EPISODES:5.1f}")

    print(f"Sau khi học:   {evaluate(env, actor):.1f} điểm/ván")
    env.close()


if __name__ == "__main__":
    main()
