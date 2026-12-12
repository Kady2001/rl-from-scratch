import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rl_envs.gridworld import GridWorld  # noqa: E402


def value_iteration(P, R, gamma, tol=1e-8, max_iter=10_000):
    V = np.zeros(P.shape[0])
    for k in range(1, max_iter + 1):
        V_new = (R + gamma * P @ V).max(axis=1)
        delta = np.abs(V_new - V).max()
        V = V_new
        if delta < tol:
            break
    pi = (R + gamma * P @ V).argmax(axis=1)
    return V, pi, k


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--noise", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--living-reward", type=float, default=0.0)
    return p.parse_args()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    env = GridWorld(noise=args.noise, gamma=args.gamma, living_reward=args.living_reward)
    V, pi, iters = value_iteration(env.P, env.R, env.gamma)
    print(f"iterations: {iters}")
    env.render_values(V, "V*")
    env.render_policy(pi, "pi*")
