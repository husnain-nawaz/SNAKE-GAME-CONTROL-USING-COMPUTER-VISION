"""Deterministic Snake rules and the internal input event interface."""

from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from random import Random

from .signals import Gesture

Cell = tuple[int, int]


class Action(Enum):
    TURN = "turn"
    PLAY = "play"
    PAUSE = "pause"
    RESTART = "restart"
    DIFFICULTY = "difficulty"


class State(str, Enum):
    READY = "Ready"
    PLAYING = "Playing"
    PAUSED = "Paused"
    OVER = "Game over"
    WON = "Board cleared"


@dataclass(frozen=True)
class GameEvent:
    action: Action
    gesture: Gesture = Gesture.NEUTRAL


DIRECTIONS = {Gesture.UP: (0, -1), Gesture.DOWN: (0, 1),
              Gesture.LEFT: (-1, 0), Gesture.RIGHT: (1, 0)}
DIFFICULTIES = {"Relaxed": 250, "Standard": 165, "Fast": 105}


class Game:
    """Maintain board state entirely independently of camera and rendering."""

    def __init__(self, preset: str = "Standard", seed: int | None = None,
                 best: int = 0, columns: int = 28, rows: int = 20) -> None:
        if columns < 6 or rows < 2 or preset not in DIFFICULTIES:
            raise ValueError("Use a known difficulty and a board of at least 6 by 2.")
        self.columns, self.rows = columns, rows
        self.preset = preset
        self.random = Random(seed)
        self.best = max(0, best)
        self._reset(State.READY)

    def _reset(self, state: State) -> None:
        x, y = max(2, self.columns // 4), self.rows // 2
        self.body = deque((x - offset, y) for offset in range(3))
        self.direction = DIRECTIONS[Gesture.RIGHT]
        self.pending: Cell | None = None
        self.score = 0
        self.elapsed_ms = 0
        self.state = state
        self.food = self._find_food()

    def dispatch(self, event: GameEvent) -> bool:
        """Apply one input. Accept at most one perpendicular turn per board tick."""
        action = event.action
        if action == Action.TURN:
            move = DIRECTIONS.get(event.gesture)
            dx, dy = self.direction
            if (self.state != State.PLAYING or self.pending is not None or
                    move is None or move in (self.direction, (-dx, -dy))):
                return False
            self.pending = move
        elif action == Action.RESTART:
            self._reset(State.PLAYING)
        elif action == Action.PLAY and self.state in (State.READY, State.OVER, State.WON):
            self._reset(State.PLAYING)
        elif action in (Action.PAUSE, Action.PLAY) and self.state == State.PAUSED:
            self.state = State.PLAYING
        elif action == Action.PAUSE and self.state == State.PLAYING:
            self.state = State.PAUSED
            self.pending = None
        elif action == Action.DIFFICULTY:
            names = tuple(DIFFICULTIES)
            self.preset = names[(names.index(self.preset) + 1) % len(names)]
        else:
            return False
        return True

    def _find_food(self) -> Cell | None:
        occupied = set(self.body)
        free = [(x, y) for y in range(self.rows) for x in range(self.columns)
                if (x, y) not in occupied]
        return self.random.choice(free) if free else None

    def advance(self, elapsed_ms: int) -> None:
        """Consume integer fixed-step time at the currently selected difficulty."""
        if self.state != State.PLAYING:
            return
        self.elapsed_ms += max(0, elapsed_ms)
        interval = DIFFICULTIES[self.preset]
        while self.state == State.PLAYING and self.elapsed_ms >= interval:
            self.elapsed_ms -= interval
            self.step()

    def step(self) -> None:
        """Advance one cell, including the tail-vacating collision rule."""
        if self.state != State.PLAYING:
            return
        if self.pending is not None:
            self.direction = self.pending
            self.pending = None
        x, y = self.body[0]
        dx, dy = self.direction
        head = (x + dx, y + dy)
        eating = head == self.food
        if (not (0 <= head[0] < self.columns and 0 <= head[1] < self.rows) or
                (head in self.body and (eating or head != self.body[-1]))):
            self.state = State.OVER
            return
        self.body.appendleft(head)
        if not eating:
            self.body.pop()
            return
        self.score += 10
        self.best = max(self.best, self.score)
        self.food = self._find_food()
        if self.food is None:
            self.state = State.WON


def read_high_score(path: Path) -> int:
    try:
        return max(0, int(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return 0


def save_high_score(path: Path, score: int) -> None:
    """Replace the saved score atomically after the new value is written."""
    from tempfile import NamedTemporaryFile

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(f"{max(score, read_high_score(path))}\n")
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
