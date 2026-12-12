"""
PointNav 2D: điều khiển một chất điểm có quán tính tới đích.

    Trạng thái thật : vị trí p, vận tốc v (trong hộp [-1, 1]^2), vị trí đích g
    Observation     : [px, py, vx, vy, gx - px, gy - py]   (6 số thực)
    Action (rời rạc): 0 = không đẩy, 1 = +x, 2 = -x, 3 = +y, 4 = -y

Vì có quán tính, agent không thể chỉ "lao thẳng tới đích": nó phải học cả
tăng tốc lẫn phanh trước khi tới nơi. Đích đặt ngẫu nhiên mỗi episode nên
agent phải học một chính sách tổng quát, không học thuộc một đường đi.
"""

import numpy as np

from .core import Box, Discrete, Env

# Vector lực ứng với 5 action rời rạc
_DISCRETE_FORCES = np.array(
    [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=np.float32
)


class PointNav(Env):
    def __init__(
        self,
        max_steps=200,      # quá số bước này thì truncated = True
        dt=0.1,             # bước thời gian của mô phỏng
        drag=0.1,           # ma sát: mỗi bước vận tốc mất 10%
        goal_radius=0.1,    # khoảng cách coi là "tới đích"
        shaping_scale=10.0, # hệ số k của reward shaping
        step_penalty=0.01,  # phạt mỗi bước -> khuyến khích tới đích nhanh
        goal_reward=10.0,   # thưởng khi tới đích
    ):
        super().__init__()
        self.max_steps = max_steps
        self.dt = dt
        self.drag = drag
        self.goal_radius = goal_radius
        self.shaping_scale = shaping_scale
        self.step_penalty = step_penalty
        self.goal_reward = goal_reward

        self.action_space = Discrete(len(_DISCRETE_FORCES))
        # Chặn trên của từng chiều observation: vị trí 1, vận tốc ≤ dt/drag = 1, hiệu g - p ≤ 2
        high = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 2.0], dtype=np.float32)
        self.observation_space = Box(-high, high, shape=(6,))

    # ------------------------------------------------------------------ #
    def _reset(self):
        self.pos = self.np_random.uniform(-0.9, 0.9, size=2).astype(np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
        # Đặt đích cách điểm xuất phát ít nhất 0.5 để episode không quá dễ
        while True:
            self.goal = self.np_random.uniform(-0.9, 0.9, size=2).astype(np.float32)
            if np.linalg.norm(self.goal - self.pos) >= 0.5:
                break
        self.t = 0
        return self._obs()

    def _obs(self):
        return np.concatenate([self.pos, self.vel, self.goal - self.pos]).astype(np.float32)

    def _dist(self):
        return float(np.linalg.norm(self.goal - self.pos))

    # ------------------------------------------------------------------ #
    def step(self, action):
        assert self.action_space.contains(action), f"action không hợp lệ: {action}"
        force = _DISCRETE_FORCES[action]
        d_old = self._dist()

        # --- Vật lý (Euler 1 bước) ---
        # v <- (1 - drag) * v + F * dt ;  p <- p + v * dt
        self.vel = (1.0 - self.drag) * self.vel + force * self.dt
        self.pos = self.pos + self.vel * self.dt
        # Chạm tường: kẹp vị trí lại và triệt tiêu vận tốc theo hướng đó
        hit = np.abs(self.pos) > 1.0
        self.pos = np.clip(self.pos, -1.0, 1.0)
        self.vel[hit] = 0.0
        self.t += 1

        d_new = self._dist()
        terminated = d_new < self.goal_radius
        truncated = (not terminated) and self.t >= self.max_steps

        # --- Reward ---
        # Shaping theo khoảng cách: r = k·(d_cũ − d_mới) − phạt_bước (+ thưởng nếu tới đích)
        #   lại gần đích -> dương, ra xa -> âm, đứng yên -> 0.
        # Đây là potential-based shaping (Ng et al., 1999) F = γ·Φ(s') − Φ(s) với Φ = −k·d, lấy γ = 1.
        # Vì sao KHÔNG dùng đúng γ = 0.99? Khi đó đứng yên được +k·(1−γ)·d mỗi bước: agent
        # ngẫu nhiên đứng xa đích 200 bước cũng gom được ~+20 điểm, ngang agent giỏi -> đồ thị
        # return mất ý nghĩa. Dạng γ = 1 chỉ lệch rất nhỏ so với lý thuyết nhưng trực quan hơn nhiều.
        reward = self.shaping_scale * (d_old - d_new) - self.step_penalty
        if terminated:
            reward += self.goal_reward

        info = {"is_success": terminated, "distance": d_new}
        return self._obs(), float(reward), bool(terminated), bool(truncated), info


def plot_trajectory(positions, goal, ax=None, goal_radius=0.1, title=None):
    """Vẽ đường đi của agent (danh sách vị trí) và đích, dùng để xem agent đã học gì."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))
    positions = np.asarray(positions)
    ax.plot(positions[:, 0], positions[:, 1], "-", lw=1.5, color="tab:blue")
    ax.plot(*positions[0], "o", color="tab:blue", label="xuất phát")
    ax.add_patch(plt.Circle(goal, goal_radius, color="tab:green", alpha=0.5, label="đích"))
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    if title:
        ax.set_title(title, fontsize=9)
    return ax
