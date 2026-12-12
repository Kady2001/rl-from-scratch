import argparse
import csv
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.nn import MLP, log_softmax  # noqa: E402
from common.optim import Adam  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"


def select_action(policy, obs, rng):
    with torch.no_grad():
        logp = log_softmax(policy(torch.as_tensor(obs).unsqueeze(0)))[0]
    probs = logp.double().exp().numpy()
    return int(rng.choice(len(probs), p=probs / probs.sum()))


def run_episode(env, policy, rng, seed=None):
    obs, _ = env.reset(seed=seed)
    observations, actions, rewards = [], [], []
    while True:
        a = select_action(policy, obs, rng)
        next_obs, r, terminated, truncated, _ = env.step(a)
        observations.append(obs)
        actions.append(a)
        rewards.append(r)
        obs = next_obs
        if terminated or truncated:
            return np.array(observations), np.array(actions), np.array(rewards, dtype=np.float32)


def returns_to_go(rewards, gamma):
    G = np.zeros_like(rewards)  # G[t] = r_t + γ·r_{t+1} + γ²·r_{t+2} + ...
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        G[t] = running
    return G


@torch.no_grad()
def evaluate(policy, n_episodes, seed_offset=10_000):
    env = gym.make("CartPole-v1")
    returns = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        ret = 0.0
        while True:
            a = int(policy(torch.as_tensor(obs).unsqueeze(0)).argmax())
            obs, r, term, trunc, _ = env.step(a)
            ret += r
            if term or trunc:
                break
        returns.append(ret)
    return np.mean(returns), np.min(returns)


def train(args, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    env = gym.make("CartPole-v1")
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    policy = MLP([obs_dim, args.hidden, args.hidden, n_actions], seed=seed)
    optimizer = Adam(policy.parameters(), lr=args.lr)

    RESULTS.mkdir(parents=True, exist_ok=True)
    fields = ["episode", "env_steps", "train_return", "eval_return", "eval_return_min"]
    with open(RESULTS / f"reinforce_seed{seed}.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()

        env_steps = 0
        recent = []
        t0 = time.time()
        for episode in range(1, args.episodes + 1):
            obs, actions, rewards = run_episode(env, policy, rng, seed=seed if episode == 1 else None)
            env_steps += len(rewards)
            recent.append(rewards.sum())

            G = returns_to_go(rewards, args.gamma)
            G = (G - G.mean()) / (G.std() + 1e-8)

            logp_all = log_softmax(policy(torch.as_tensor(obs)))
            logp = logp_all.gather(1, torch.as_tensor(actions).unsqueeze(1)).squeeze(1)  # log π(a_t | s_t)
            loss = -(logp * torch.as_tensor(G)).sum()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if episode % args.eval_every == 0:
                eval_ret, eval_min = evaluate(policy, args.eval_episodes)
                row = {
                    "episode": episode,
                    "env_steps": env_steps,
                    "train_return": np.mean(recent),
                    "eval_return": eval_ret,
                    "eval_return_min": eval_min,
                }
                writer.writerow(row)
                csv_file.flush()
                recent = []
                print(
                    f"[reinforce s{seed}] ep {episode:>5} | steps {env_steps:>7} | "
                    f"train_return={row['train_return']:6.1f} | eval_return={eval_ret:6.1f} (min {eval_min:5.1f}) | "
                    f"{time.time() - t0:.0f}s",
                    flush=True,
                )


def parse_args():
    p = argparse.ArgumentParser(description="REINFORCE trên CartPole")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--episodes", type=int, default=1_000)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-episodes", type=int, default=10)
    return p.parse_args()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        train(args, seed)
