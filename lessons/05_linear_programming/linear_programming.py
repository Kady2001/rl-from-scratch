import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rl_envs.gridworld import GridWorld  # noqa: E402


def linear_programming(P, R, gamma):
    nS, nA, _ = P.shape
    A_ub = (gamma * P - np.eye(nS)[:, None, :]).reshape(nS * nA, nS)
    b_ub = -R.reshape(nS * nA)
    res = linprog(np.ones(nS), A_ub=A_ub, b_ub=b_ub, bounds=(None, None))
    V = res.x
    pi = (R + gamma * P @ V).argmax(axis=1)
    return V, pi, res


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
    V, pi, res = linear_programming(env.P, env.R, env.gamma)
    print(f"status: {res.message}  constraints: {env.nS * env.nA}")
    env.render_values(V, "V*")
    env.render_policy(pi, "pi*")
