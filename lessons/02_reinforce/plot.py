import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLOR = "#257de0"


def load():
    runs = []
    for path in sorted(RESULTS.glob("reinforce_seed*.csv")):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        runs.append({k: np.array([float(r[k]) for r in rows]) for k in rows[0]})
    n = min(len(r["episode"]) for r in runs)
    return {k: np.stack([r[k][:n] for r in runs]) for k in runs[0]}, len(runs)


def style(ax, title, xlabel):
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel("return", color=INK2, fontsize=9)
    ax.set_ylim(0, 520)
    ax.axhline(500, color=INK2, lw=1, ls=":")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)


def band(ax, x, y):
    m, s = y.mean(0), y.std(0)
    ax.fill_between(x, np.clip(m - s, 0, None), np.clip(m + s, None, 500), color=COLOR, alpha=0.15, lw=0)
    ax.plot(x, m, color=COLOR, lw=2)


def main():
    d, n_seeds = load()
    x = d["episode"][0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    band(axes[0], x, d["train_return"])
    band(axes[1], x, d["eval_return"])
    style(axes[0], f"Return khi train (chính sách ngẫu nhiên), {n_seeds} seed", "episode")
    style(axes[1], f"Return khi đánh giá (greedy, 10 episode), {n_seeds} seed", "episode")
    fig.tight_layout()
    out = HERE / "learning_curve.png"
    fig.savefig(out, dpi=120, facecolor="white")
    print("đã lưu", out)

    first_500 = []
    for i in range(n_seeds):
        hit = np.where(d["eval_return_min"][i] >= 500)[0]
        first_500.append((int(x[hit[0]]), int(d["env_steps"][i][hit[0]])) if len(hit) else None)
    print("\nseed | lần đầu cả 10 episode đánh giá = 500 (episode, số bước) | eval cuối")
    for i in range(n_seeds):
        print(f"{i:>4} | {str(first_500[i]):>35} | {d['eval_return'][i][-1]:6.1f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
