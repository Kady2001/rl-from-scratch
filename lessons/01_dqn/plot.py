"""
Vẽ learning curve so sánh DQN và Double DQN (trung bình ± độ lệch chuẩn qua các seed).

Chạy sau khi train:  python lessons/01_dqn/plot.py
Kết quả:             lessons/01_dqn/learning_curve.png
"""

import csv
from collections import defaultdict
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
    """Đọc mọi file <algo>_seed*.csv -> dict cột -> mảng (n_seeds, n_points)."""
    runs = []
    for path in sorted(RESULTS.glob(f"{algo}_seed*.csv")):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        runs.append({k: np.array([float(r[k]) for r in rows]) for k in rows[0]})
    if not runs:
        return None
    n = min(len(r["step"]) for r in runs)  # cắt về cùng độ dài nếu có run chưa xong
    out = defaultdict(list)
    for r in runs:
        for k, v in r.items():
            out[k].append(v[:n])
    return {k: np.stack(v) for k, v in out.items()}, len(runs)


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


def band(ax, x, y, color, **kw):
    m, s = y.mean(0), y.std(0)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, lw=0)
    return ax.plot(x, m, color=color, lw=2, **kw)[0]


def main():
    data = {a: load(a) for a in COLORS}
    data = {a: d for a, d in data.items() if d is not None}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    for algo, (d, n_seeds) in data.items():
        c, x = COLORS[algo], d["step"][0]
        label = f"{NAMES[algo]} ({n_seeds} seed)"
        band(axes[0], x, d["eval_success"] * 100, c, label=label)
        band(axes[1], x, d["eval_return"], c, label=label)
        band(axes[2], x, d["q_pred"], c, label=f"{NAMES[algo]}: Q dự đoán")
        band(axes[2], x, d["q_true"], c, ls="--", label=f"{NAMES[algo]}: return thật")

    style(axes[0], "Tỉ lệ tới đích (greedy)", "%")
    axes[0].set_ylim(0, 105)
    style(axes[1], "Return mỗi episode (greedy)", "return")
    axes[1].axhline(19.24, color=INK2, lw=1, ls=":")
    axes[1].annotate("bộ điều khiển viết tay = 19.24", (5000, 19.24), xytext=(2, 4), textcoords="offset points",
                     color=INK2, fontsize=8)
    style(axes[2], "Overestimation: Q(s₀) dự đoán vs return thật", "giá trị (có chiết khấu)")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")

    fig.tight_layout()
    out = HERE / "learning_curve.png"
    fig.savefig(out, dpi=120, facecolor="white")
    print("đã lưu", out)

    # Bảng tóm tắt giá trị cuối cùng (trung bình qua seed)
    print(f"\n{'thuật toán':<12}{'tới đích':>10}{'return':>9}{'số bước':>9}{'Q dự đoán':>11}{'Q thật':>9}{'lệch':>8}")
    for algo, (d, _) in data.items():
        last = {k: v[:, -1].mean() for k, v in d.items()}
        print(f"{NAMES[algo]:<12}{last['eval_success']:>10.0%}{last['eval_return']:>9.2f}{last['eval_length']:>9.1f}"
              f"{last['q_pred']:>11.2f}{last['q_true']:>9.2f}{last['q_pred'] - last['q_true']:>+8.2f}")


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định không in được tiếng Việt
    main()
