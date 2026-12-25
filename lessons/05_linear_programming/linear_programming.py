import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rl_envs.gridworld import GridWorld  # noqa: E402

NOISE = 0.2
GAMMA = 0.9
LIVING_REWARD = 0.0


def linear_programming(P, R, gamma):
    nS, nA, _ = P.shape
    A_ub = (gamma * P - np.eye(nS)[:, None, :]).reshape(nS * nA, nS)
    b_ub = -R.reshape(nS * nA)
    res = linprog(np.ones(nS), A_ub=A_ub, b_ub=b_ub, bounds=(None, None))
    V = res.x
    pi = (R + gamma * P @ V).argmax(axis=1)
    return V, pi, res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    env = GridWorld(noise=NOISE, gamma=GAMMA, living_reward=LIVING_REWARD)
    V, pi, res = linear_programming(env.P, env.R, env.gamma)
    print(f"status: {res.message}  constraints: {env.nS * env.nA}")
    env.render_values(V, "V*")
    env.render_policy(pi, "pi*")


if __name__ == "__main__":
    main()
