import numpy as np

from .core import Box, Discrete, Env

_DISCRETE_FORCES = np.array(
    [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=np.float32
)


class PointNav(Env):
    def __init__(
        self,
        max_steps=200,
        dt=0.1,
        drag=0.1,
        goal_radius=0.1,
        shaping_scale=10.0,
        step_penalty=0.01,
        goal_reward=10.0,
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
        high = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 2.0], dtype=np.float32)
        self.observation_space = Box(-high, high, shape=(6,))

    def _reset(self):
        self.pos = self.np_random.uniform(-0.9, 0.9, size=2).astype(np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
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

    def step(self, action):
        assert self.action_space.contains(action), f"invalid action: {action}"
        force = _DISCRETE_FORCES[action]
        d_old = self._dist()

        self.vel = (1.0 - self.drag) * self.vel + force * self.dt
        self.pos = self.pos + self.vel * self.dt
        hit = np.abs(self.pos) > 1.0  # trục nào chạm tường
        self.pos = np.clip(self.pos, -1.0, 1.0)
        self.vel[hit] = 0.0
        self.t += 1

        d_new = self._dist()
        terminated = d_new < self.goal_radius
        truncated = (not terminated) and self.t >= self.max_steps

        reward = self.shaping_scale * (d_old - d_new) - self.step_penalty
        if terminated:
            reward += self.goal_reward

        info = {"is_success": terminated, "distance": d_new}
        return self._obs(), float(reward), bool(terminated), bool(truncated), info


def plot_trajectory(positions, goal, ax=None, goal_radius=0.1, title=None):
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
