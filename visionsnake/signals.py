"""Value types on the vision and game boundaries."""

from dataclasses import dataclass
from enum import Enum

Point = tuple[float, float]
Bounds = tuple[float, float, float, float]


class Gesture(str, Enum):
    NEUTRAL = "neutral"
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"
    PAUSE = "pause"


class Tracking(str, Enum):
    UNCALIBRATED = "uncalibrated"
    LOST = "lost"
    ACQUIRING = "acquiring"
    TRACKED = "tracked"
    ERROR = "error"


@dataclass(frozen=True)
class Observation:
    status: Tracking
    position: Point | None = None
    confidence: float = 0
    bounds: Bounds | None = None
    landmarks: tuple[tuple[float, float, float], ...] = ()
    hand: str = ""
    pinch: bool = False

    @property
    def tracked(self) -> bool:
        return self.status == Tracking.TRACKED and self.position is not None
