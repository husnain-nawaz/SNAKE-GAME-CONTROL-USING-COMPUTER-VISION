"""Grid rules for the December 2026 Snake implementation."""

import random
from enum import Enum


class Heading(Enum):
    EAST = (1, 0)
    SOUTH = (0, 1)
    WEST = (-1, 0)
    NORTH = (0, -1)


class Board:
    columns = 32
    rows = 24
    interval = 0.19

    def __init__(self, rng=None):
        self.rng = rng if rng is not None else random.Random()
        self.best = 0
        self.reset()
        self.state = "ready"

    def reset(self):
        self.heading = Heading.EAST
        self.pending = None
        self.body = [(7, 9), (6, 9), (5, 9)]
        self.score = 0
        self.target = self.place_target()
        self.elapsed = 0.0
        self.state = "playing"

    def place_target(self):
        occupied = set(self.body)
        available = [(x, y) for y in range(self.rows) for x in range(self.columns)
                     if (x, y) not in occupied]
        return self.rng.choice(available) if available else None

    def request_turn(self, heading):
        if self.state != "playing" or self.pending is not None or heading == self.heading:
            return False
        old_x, old_y = self.heading.value
        if heading.value == (-old_x, -old_y):
            return False
        self.pending = heading
        return True

    def pause(self):
        if self.state == "playing":
            self.state = "paused"
        elif self.state == "paused":
            self.state = "playing"

    def advance(self, seconds):
        if self.state != "playing":
            return
        self.elapsed += min(seconds, self.interval)
        if self.elapsed < self.interval:
            return
        self.elapsed -= self.interval
        if self.pending is not None:
            self.heading, self.pending = self.pending, None

        x, y = self.body[0]
        dx, dy = self.heading.value
        next_cell = (x + dx, y + dy)
        growing = next_cell == self.target
        staying_cells = self.body if growing else self.body[:-1]
        if not (0 <= next_cell[0] < self.columns and 0 <= next_cell[1] < self.rows) or next_cell in staying_cells:
            self.state = "lost"
            return

        self.body = [next_cell] + staying_cells
        if growing:
            self.score += 10
            self.best = max(self.best, self.score)
            self.target = self.place_target()
            if self.target is None:
                self.state = "won"
