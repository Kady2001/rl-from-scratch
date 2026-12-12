"""
Nền tảng chung cho mọi environment.

Một environment RL thực chất chỉ là một lớp có 2 hàm:
    reset(seed)  -> obs, info
    step(action) -> obs, reward, terminated, truncated, info

Chữ ký hàm giữ giống Gymnasium để sau này có thể đối chiếu với các env chuẩn,
nhưng toàn bộ code ở đây tự viết, không phụ thuộc thư viện nào ngoài NumPy.
"""

import numpy as np


class Discrete:
    """Không gian rời rạc {0, 1, ..., n-1}. Ví dụ: 5 hướng đẩy lực."""

    def __init__(self, n, rng=None):
        self.n = int(n)
        self.shape = ()
        self.rng = rng if rng is not None else np.random.default_rng()

    def sample(self):
        # Chọn 1 phần tử ngẫu nhiên đều: dùng cho random agent và ε-greedy
        return int(self.rng.integers(self.n))

    def contains(self, x):
        return isinstance(x, (int, np.integer)) and 0 <= x < self.n

    def __repr__(self):
        return f"Discrete({self.n})"


class Box:
    """
    Không gian liên tục, mỗi chiều nằm trong [low, high].
    Ví dụ observation 6 chiều, hoặc lực đẩy liên tục trong [-1, 1]^2.
    Các thuật toán action liên tục (DDPG, SAC) đọc low/high để co giãn đầu ra của mạng.
    """

    def __init__(self, low, high, shape, rng=None):
        self.shape = tuple(shape)
        self.low = np.broadcast_to(np.asarray(low, dtype=np.float32), self.shape).copy()
        self.high = np.broadcast_to(np.asarray(high, dtype=np.float32), self.shape).copy()
        self.rng = rng if rng is not None else np.random.default_rng()

    def sample(self):
        return self.rng.uniform(self.low, self.high).astype(np.float32)

    def contains(self, x):
        x = np.asarray(x)
        return x.shape == self.shape and bool(np.all(x >= self.low) and np.all(x <= self.high))

    def __repr__(self):
        return f"Box(shape={self.shape})"


class Env:
    """
    Lớp cơ sở. Lớp con phải định nghĩa:
        self.observation_space, self.action_space
        _reset()      -> obs              (khởi tạo trạng thái, dùng self.np_random)
        step(action)  -> obs, reward, terminated, truncated, info

    Phân biệt QUAN TRỌNG:
        terminated = True : episode kết thúc THẬT (tới đích, rơi bẫy).
                            Trạng thái sau không còn tương lai -> V(s') = 0.
        truncated  = True : bị CẮT vì hết giờ. Trạng thái sau vẫn còn giá trị,
                            target vẫn phải bootstrap r + γ·V(s').
    Gộp 2 cờ này làm một là lỗi kinh điển khiến DQN/TD3/SAC học sai.
    """

    observation_space = None
    action_space = None

    def __init__(self):
        self.np_random = np.random.default_rng()

    def reset(self, seed=None):
        # Có seed -> tạo lại bộ sinh số ngẫu nhiên -> cùng seed cho cùng chuỗi episode.
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
            # Cho action_space dùng bộ sinh riêng, tách khỏi env, để sample() cũng tái lập được
            self.action_space.rng = np.random.default_rng(seed + 1)
        obs = self._reset()
        return obs, {}

    def _reset(self):
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError
