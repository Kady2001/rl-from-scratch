import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

COLORS = {"dqn": "#257de0", "ddqn": "#f47230"}
NAMES = {"dqn": "DQN", "ddqn": "Double DQN"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load(algo):
    runs = []
    for path in sorted(RESULTS.glob(f"{algo}_seed*.csv")):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        runs.append({k: np.array([float(r[k]) for r in rows]) for k in rows[0]})
    if not runs:
        return None
    n = min(len(r["step"]) for r in runs)
    return {k: np.stack([r[k][:n] for r in runs]) for k in runs[0]}, len(runs)


def style(ax, title, ylabel):
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel("bước tương tác với env", color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1000:.0f}k")


def band(ax, x, y, color, lo=None, hi=None, **kw):
    m, s = y.mean(0), y.std(0)
    ax.fill_between(x, np.clip(m - s, lo, hi), np.clip(m + s, lo, hi), color=color, alpha=0.15, lw=0)
    ax.plot(x, m, color=color, lw=2, **kw)


def main():
    data = {a: load(a) for a in COLORS}
    data = {a: d for a, d in data.items() if d is not None}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    for algo, (d, n_seeds) in data.items():
        c, x = COLORS[algo], d["step"][0]
        band(axes[0], x, d["eval_return"], c, lo=0, hi=500, label=f"{NAMES[algo]} ({n_seeds} seed)")
        band(axes[1], x, d["q_pred"], c, label=f"{NAMES[algo]}: Q dự đoán")
        band(axes[1], x, d["q_true"], c, ls="--", label=f"{NAMES[algo]}: return thật")

    style(axes[0], "Return khi đánh giá (greedy, 10 episode)", "return")
    axes[0].set_ylim(0, 520)
    axes[0].axhline(500, color=INK2, lw=1, ls=":")
    style(axes[1], "Q(s₀) dự đoán vs return thật", "giá trị (có chiết khấu)")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")

    fig.tight_layout()
    out = HERE / "learning_curve.png"
    fig.savefig(out, dpi=120, facecolor="white")
    print("đã lưu", out)

    print(f"\n{'thuật toán':<12}{'return cuối':>13}{'tốt nhất':>10}{'Q dự đoán':>11}{'Q thật':>9}")
    for algo, (d, _) in data.items():
        print(f"{NAMES[algo]:<12}{d['eval_return'][:, -1].mean():>13.1f}{d['eval_return'].mean(0).max():>10.1f}"
              f"{d['q_pred'][:, -1].mean():>11.2f}{d['q_true'][:, -1].mean():>9.2f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
