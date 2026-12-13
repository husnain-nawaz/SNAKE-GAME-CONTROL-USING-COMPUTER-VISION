"""Shared defaults and immutable settings for capture and experiments."""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class Mode(str, Enum):
    BASELINE = "A"
    COLOR_RAW = "B"
    COLOR = "C"
    HAND = "D"

    @property
    def label(self) -> str:
        return {
            Mode.BASELINE: "Fixed HSV baseline",
            Mode.COLOR_RAW: "Adaptive color / raw",
            Mode.COLOR: "Adaptive color",
            Mode.HAND: "Markerless hand",
        }[self]


@dataclass(frozen=True)
class Settings:
    mode: Mode = Mode.COLOR
    sensitivity: float = 1.0
    handedness: str = "any"
    pause_gesture: bool = False
    model: Path = Path("models/hand_landmarker.task")
    camera_index: int = 0
    camera_backend: str = "auto"
    width: int = 640
    height: int = 480
    max_fps: int = 30
    min_confidence: float = 0.55

    def __post_init__(self) -> None:
        if not 0.5 <= self.sensitivity <= 2.0:
            raise ValueError("Sensitivity must be between 0.5 and 2.0.")
        if not 0 <= self.min_confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1.")
        if self.handedness not in ("any", "left", "right"):
            raise ValueError("Handedness must be any, left, or right.")
        if self.camera_backend not in ("auto", "dshow", "msmf"):
            raise ValueError("Camera backend must be auto, dshow, or msmf.")
        if self.camera_index < 0 or min(self.width, self.height) < 64 or self.max_fps < 1:
            raise ValueError("Use a nonnegative camera index, dimensions >= 64, and FPS >= 1.")
