import numpy as np

ARROWS = ["↑", "↓", "←", "→"]
DELTAS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
PERPENDICULAR = [(2, 3), (2, 3), (0, 1), (0, 1)]

DEFAULT_LAYOUT = [
    "...+",
    ".#.-",
    "S...",
]


class GridWorld:
    def __init__(self, layout=None, noise=0.2, gamma=0.9, living_reward=0.0, exit_reward=None):
        self.layout = layout or DEFAULT_LAYOUT
        self.noise = noise
        self.gamma = gamma
        self.living_reward = living_reward
        self.exit_reward = exit_reward or {"+": 1.0, "-": -1.0}
        self.height = len(self.layout)
        self.width = len(self.layout[0])

        self.cells = [(r, c) for r in range(self.height) for c in range(self.width) if self.layout[r][c] != "#"]
        self.index = {cell: s for s, cell in enumerate(self.cells)}
        self.done = len(self.cells)
        self.nS = len(self.cells) + 1
        self.nA = len(DELTAS)
        self.start = next(s for s in range(self.done) if self.char(s) == "S")
        self.P, self.R = self._build_model()

    def char(self, s):
        r, c = self.cells[s]
        return self.layout[r][c]

    def is_exit(self, s):
        return s < self.done and self.char(s) in self.exit_reward

    def _move(self, s, a):
        r, c = self.cells[s]
        dr, dc = DELTAS[a]
        return self.index.get((r + dr, c + dc), s)

    def _build_model(self):
        P = np.zeros((self.nS, self.nA, self.nS))
        R = np.zeros((self.nS, self.nA))
        for s in range(self.done):
            if self.is_exit(s):
                P[s, :, self.done] = 1.0
                R[s, :] = self.exit_reward[self.char(s)]
                continue
            for a in range(self.nA):
                outcomes = [(a, 1.0 - self.noise)] + [(b, self.noise / 2) for b in PERPENDICULAR[a]]
                for b, prob in outcomes:
                    P[s, a, self._move(s, b)] += prob
                R[s, a] = self.living_reward
        P[self.done, :, self.done] = 1.0
        return P, R

    def render_values(self, V, title):
        print(title)
        for r in range(self.height):
            row = [f"{'#####':>8}" if ch == "#" else f"{V[self.index[(r, c)]]:8.3f}" for c, ch in enumerate(self.layout[r])]
            print("".join(row))

    def render_policy(self, pi, title):
        print(title)
        for r in range(self.height):
            row = []
            for c, ch in enumerate(self.layout[r]):
                if ch == "#":
                    row.append("#####")
                elif ch in self.exit_reward:
                    row.append(f"{ch:^5}")
                else:
                    row.append(f"{ARROWS[pi[self.index[(r, c)]]]:^5}")
            print("".join(row))
