import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rl_envs.gridworld import GridWorld  # noqa: E402


def value_iteration(P, R, gamma, tol=1e-8):
    V = np.zeros(P.shape[0])
    while True:
        V_new = (R + gamma * P @ V).max(axis=1)
        if np.abs(V_new - V).max() < tol:
            return (R + gamma * P @ V_new).argmax(axis=1)
        V = V_new


def logsumexp(Q):
    m = Q.max(axis=1)
    return m + np.log(np.exp(Q - m[:, None]).sum(axis=1))


def soft_policy(P, r, gamma, done, tol=1e-8):
    V = np.zeros(P.shape[0])
    while True:
        Q = r[:, None] + gamma * P @ V
        V_new = logsumexp(Q)
        V_new[done] = 0.0
        if np.abs(V_new - V).max() < tol:
            return np.exp(Q - logsumexp(Q)[:, None])
        V = V_new


def expected_svf(P, policy, start_dist, horizon):
    D = start_dist
    svf = np.zeros_like(D)
    for _ in range(horizon):
        svf += D
        D = np.einsum("s,sa,sat->t", D, policy, P)
    return svf


def sample_demos(env, pi, n_demos, horizon, rng):
    starts = [s for s in range(env.done) if not env.is_exit(s)]
    demos = np.zeros((n_demos, horizon), dtype=np.int64)
    for i in range(n_demos):
        s = rng.choice(starts)
        for t in range(horizon):
            demos[i, t] = s
            s = rng.choice(env.nS, p=env.P[s, pi[s]])
    return demos


def maxent_irl(env, demos, horizon, n_iters, lr):
    n = env.done
    mu_expert = np.bincount(demos.ravel(), minlength=env.nS)[:n] / len(demos)
    start_dist = np.bincount(demos[:, 0], minlength=env.nS) / len(demos)
    theta = np.zeros(n)
    for _ in range(n_iters):
        policy = soft_policy(env.P, np.append(theta, 0.0), env.gamma, env.done)
        mu = expected_svf(env.P, policy, start_dist, horizon)[:n]
        theta += lr * (mu_expert - mu)
    return theta, np.abs(mu_expert - mu).sum()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--demos", type=int, default=200)
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    env = GridWorld()
    rng = np.random.default_rng(args.seed)

    expert_pi = value_iteration(env.P, env.R, env.gamma)
    demos = sample_demos(env, expert_pi, args.demos, args.horizon, rng)
    theta, svf_gap = maxent_irl(env, demos, args.horizon, args.iters, args.lr)

    r = np.append(theta, 0.0)
    learned_pi = value_iteration(env.P, np.repeat(r[:, None], env.nA, axis=1), env.gamma)
    free = [s for s in range(env.done) if not env.is_exit(s)]
    match = np.mean(learned_pi[free] == expert_pi[free])

    print(f"svf gap: {svf_gap:.4f}  policy match: {match:.0%}")
    env.render_values(r, "learned reward")
    env.render_policy(expert_pi, "expert pi")
    env.render_policy(learned_pi, "pi from learned reward")
