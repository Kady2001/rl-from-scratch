import numpy as np


class Discrete:
    def __init__(self, n, rng=None):
        self.n = int(n)
        self.shape = ()
        self.rng = rng if rng is not None else np.random.default_rng()

    def sample(self):
        return int(self.rng.integers(self.n))

    def contains(self, x):
        return isinstance(x, (int, np.integer)) and 0 <= x < self.n

    def __repr__(self):
        return f"Discrete({self.n})"


class Box:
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
    observation_space = None
    action_space = None

    def __init__(self):
        self.np_random = np.random.default_rng()

    def reset(self, seed=None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
            self.action_space.rng = np.random.default_rng(seed + 1)
        obs = self._reset()
        return obs, {}

    def _reset(self):
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError
