import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.nn import MLP, huber_loss  # noqa: E402
from common.optim import Adam, clip_grad_norm  # noqa: E402
from rl_envs import PointNav, plot_trajectory  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, seed=0):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0  # vị trí sẽ ghi tiếp theo (vòng lại 0 khi đầy)
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.ptr
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.terminated[i] = next_obs, float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device="cpu"):
        idx = self.rng.integers(0, self.size, size=batch_size)
        to_t = lambda x: torch.as_tensor(x[idx], device=device)  # noqa: E731
        return to_t(self.obs), to_t(self.actions), to_t(self.rewards), to_t(self.next_obs), to_t(self.terminated)


def linear_schedule(start, end, duration, t):
    frac = min(t / duration, 1.0)
    return start + frac * (end - start)


def select_action(q_net, obs, eps, env, rng, device="cpu"):
    if rng.random() < eps:
        return env.action_space.sample()
    with torch.no_grad():
        q = q_net(torch.as_tensor(obs, device=device).unsqueeze(0))
    return int(q.argmax(dim=1).item())


@torch.no_grad()
def compute_td_target(rewards, next_obs, terminated, q_net, target_net, gamma, double):
    if double:
        best_actions = q_net(next_obs).argmax(dim=1, keepdim=True)
        next_q = target_net(next_obs).gather(1, best_actions).squeeze(1)
    else:
        next_q = target_net(next_obs).max(dim=1).values
    return rewards + gamma * (1.0 - terminated) * next_q


@torch.no_grad()
def evaluate(q_net, n_episodes, gamma, device="cpu", seed_offset=10_000):
    env = PointNav()
    returns, successes, lengths, q_preds, q_trues = [], [], [], [], []
    trajectories = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        q0 = q_net(torch.as_tensor(obs, device=device).unsqueeze(0))
        q_preds.append(float(q0.max()))
        ret, disc_ret, discount = 0.0, 0.0, 1.0
        positions = [env.pos.copy()]
        while True:
            a = int(q_net(torch.as_tensor(obs, device=device).unsqueeze(0)).argmax())
            obs, r, term, trunc, info = env.step(a)
            positions.append(env.pos.copy())
            ret += r
            disc_ret += discount * r
            discount *= gamma
            if term or trunc:
                break
        returns.append(ret)
        q_trues.append(disc_ret)
        successes.append(info["is_success"])
        lengths.append(env.t)
        trajectories.append((np.array(positions), env.goal.copy(), info["is_success"]))
    stats = {
        "eval_return": np.mean(returns),
        "eval_success": np.mean(successes),
        "eval_length": np.mean(lengths),
        "q_pred": np.mean(q_preds),  # max_a Q(s0, a) mạng dự đoán
        "q_true": np.mean(q_trues),  # return có chiết khấu đo được khi chạy thật
    }
    return stats, trajectories


def train(args, algo, seed):
    double = algo == "ddqn"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = args.device

    env = PointNav()
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    sizes = [obs_dim, args.hidden, args.hidden, n_actions]

    q_net = MLP(sizes, seed=seed, device=device)
    target_net = MLP(sizes, seed=seed, device=device)
    target_net.copy_from(q_net)
    optimizer = Adam(q_net.parameters(), lr=args.lr)
    buffer = ReplayBuffer(args.buffer_size, obs_dim, seed=seed)

    RESULTS.mkdir(parents=True, exist_ok=True)
    fields = ["step", "epsilon", "loss", "eval_return", "eval_success", "eval_length", "q_pred", "q_true"]
    with open(RESULTS / f"{algo}_seed{seed}.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()

        obs, _ = env.reset(seed=seed)
        losses = []
        t0 = time.time()
        for step in range(1, args.total_steps + 1):
            eps = linear_schedule(1.0, args.eps_end, args.eps_decay_steps, step)
            action = select_action(q_net, obs, eps, env, rng, device)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            buffer.add(obs, action, reward, next_obs, terminated)
            obs = next_obs
            if terminated or truncated:
                obs, _ = env.reset()

            if step >= args.learning_starts and step % args.train_freq == 0:
                b_obs, b_act, b_rew, b_next, b_term = buffer.sample(args.batch_size, device)
                y = compute_td_target(b_rew, b_next, b_term, q_net, target_net, args.gamma, double)
                q_sa = q_net(b_obs).gather(1, b_act.unsqueeze(1)).squeeze(1)  # Q(s, a) của action đã chọn
                loss = huber_loss(q_sa, y)

                optimizer.zero_grad()
                loss.backward()
                clip_grad_norm(q_net.parameters(), args.max_grad_norm)
                optimizer.step()
                losses.append(loss.item())

            if step % args.target_update == 0:
                target_net.copy_from(q_net)

            if step % args.eval_every == 0:
                stats, _ = evaluate(q_net, args.eval_episodes, args.gamma, device)
                row = {"step": step, "epsilon": eps, "loss": np.mean(losses) if losses else np.nan, **stats}
                writer.writerow(row)
                csv_file.flush()
                losses = []
                print(
                    f"[{algo} s{seed}] step {step:>6} | ε={eps:.2f} | loss={row['loss']:.4f} | "
                    f"return={stats['eval_return']:6.2f} | success={stats['eval_success']:.0%} | "
                    f"len={stats['eval_length']:5.1f} | Q_pred={stats['q_pred']:6.2f} vs Q_true={stats['q_true']:6.2f} | "
                    f"{time.time() - t0:.0f}s",
                    flush=True,
                )

    save_trajectories(q_net, algo, seed, args.gamma, device)


def save_trajectories(q_net, algo, seed, gamma, device):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, trajs = evaluate(q_net, 6, gamma, device)
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for ax, (pos, goal, ok) in zip(axes.flat, trajs):
        plot_trajectory(pos, goal, ax=ax, title=f"{'tới đích' if ok else 'thất bại'} sau {len(pos) - 1} bước")
    fig.suptitle(f"{algo.upper()} (seed {seed}): đường đi của chính sách greedy")
    fig.tight_layout()
    fig.savefig(RESULTS / f"{algo}_seed{seed}_trajectories.png", dpi=110)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="DQN / Double DQN trên PointNav")
    p.add_argument("--algo", nargs="+", default=["dqn", "ddqn"], choices=["dqn", "ddqn"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--total-steps", type=int, default=100_000)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--buffer-size", type=int, default=100_000)
    p.add_argument("--learning-starts", type=int, default=1_000)
    p.add_argument("--train-freq", type=int, default=1)
    p.add_argument("--target-update", type=int, default=1_000)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-decay-steps", type=int, default=30_000)
    p.add_argument("--max-grad-norm", type=float, default=10.0)
    p.add_argument("--eval-every", type=int, default=5_000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--device", default="cpu")
    return p.parse_args()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    torch.set_num_threads(1)
    for algo in args.algo:
        for seed in args.seeds:
            train(args, algo, seed)
