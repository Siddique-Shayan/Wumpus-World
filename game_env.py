import numpy as np
from enum import IntEnum
import random

class Cell(IntEnum):
    EMPTY = 0
    WALL = 1
    PIT = 2
    WUMPUS = 3
    GOLD = 4
    AGENT = 5

class WumpusEnv:
    def __init__(self, size=6, n_pits=3, seed=None):
        self.size = size
        self.n_pits = n_pits
        self.rng = random.Random(seed)
        self.action_space = 4  # up, down, left, right
        self.reset()

    def reset(self):
        s = np.zeros((self.size, self.size), dtype=int)
        # place agent at (0,0)
        self.agent_pos = (0, 0)
        s[:, :] = Cell.EMPTY
        s[self.agent_pos] = Cell.AGENT
        # place gold
        self.gold_pos = self._place_random(exclude=[self.agent_pos])
        s[self.gold_pos] = Cell.GOLD
        # place wumpus
        self.wumpus_pos = self._place_random(exclude=[self.agent_pos, self.gold_pos])
        s[self.wumpus_pos] = Cell.WUMPUS
        # place pits
        self.pits = []
        for _ in range(self.n_pits):
            p = self._place_random(exclude=[self.agent_pos, self.gold_pos, self.wumpus_pos] + self.pits)
            self.pits.append(p)
            s[p] = Cell.PIT
        # place some random walls
        self.walls = []
        n_walls = int(self.size * 1.2)
        for _ in range(n_walls):
            w = self._place_random(exclude=[self.agent_pos, self.gold_pos, self.wumpus_pos] + self.pits + self.walls)
            self.walls.append(w)
            s[w] = Cell.WALL

        self.grid = s
        self.done = False
        self.steps = 0
        return self._get_state()

    def _place_random(self, exclude=None):
        if exclude is None:
            exclude = []
        while True:
            r = (self.rng.randrange(0, self.size), self.rng.randrange(0, self.size))
            if r not in exclude:
                return r

    def _get_state(self):
        return self.agent_pos[0] * self.size + self.agent_pos[1]

    def step(self, action):
        if self.done:
            return self._get_state(), 0, True, {}
        self.steps += 1
        r, c = self.agent_pos
        if action == 0:  # up
            nr, nc = max(r - 1, 0), c
        elif action == 1:  # down
            nr, nc = min(r + 1, self.size - 1), c
        elif action == 2:  # left
            nr, nc = r, max(c - 1, 0)
        elif action == 3:  # right
            nr, nc = r, min(c + 1, self.size - 1)
        else:
            nr, nc = r, c

        # check wall
        if (nr, nc) in self.walls:
            reward = -5
            nr, nc = r, c  # no movement
        else:
            reward = -1  # small step penalty

        self.agent_pos = (nr, nc)

        # terminal conditions
        if self.agent_pos == self.gold_pos:
            reward = 10
            self.done = True
        elif self.agent_pos == self.wumpus_pos:
            reward = -10
            self.done = True
        elif self.agent_pos in self.pits:
            reward = -10
            self.done = True

        # optional limit
        if self.steps > self.size * self.size * 4:
            self.done = True

        return self._get_state(), reward, self.done, {}

    def render_grid(self):
        g = np.copy(self.grid)
        # reset any agent cell marker
        g[g == Cell.AGENT] = Cell.EMPTY
        g[self.gold_pos] = Cell.GOLD
        g[self.wumpus_pos] = Cell.WUMPUS
        for p in self.pits:
            g[p] = Cell.PIT
        for w in self.walls:
            g[w] = Cell.WALL
        g[self.agent_pos] = Cell.AGENT
        return g

    def get_pos_from_state(self, s):
        return (s // self.size, s % self.size)

    def set_agent_pos(self, pos_tuple):
        self.agent_pos = pos_tuple

    def change_layout(self):
        # regenerate entire layout, keeping seed randomness
        self.reset()
