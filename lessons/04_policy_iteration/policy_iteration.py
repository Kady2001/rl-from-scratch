import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rl_envs.gridworld import GridWorld  # noqa: E402


def evaluate_policy(P, R, gamma, pi):
    states = np.arange(P.shape[0])
    P_pi = P[states, pi]
    R_pi = R[states, pi]
    return np.linalg.solve(np.eye(len(states)) - gamma * P_pi, R_pi)


def policy_iteration(P, R, gamma, max_iter=1000):
    pi = np.zeros(P.shape[0], dtype=np.int64)
    for k in range(1, max_iter + 1):
        V = evaluate_policy(P, R, gamma, pi)
        new_pi = (R + gamma * P @ V).argmax(axis=1)
        if np.array_equal(new_pi, pi):
            break
        pi = new_pi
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
    V, pi, iters = policy_iteration(env.P, env.R, env.gamma)
    print(f"iterations: {iters}")
    env.render_values(V, "V*")
    env.render_policy(pi, "pi*")
