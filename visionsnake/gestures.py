"""Adaptive direction decisions with neutral rearming and pinch-to-pause."""

from math import hypot

from .motion import KalmanMotion, MotionWindow, RawMotion
from .signals import Gesture, Observation, Point


def direction(displacement: Point, velocity: Point, minimum: float,
              speed: float, ratio: float = 1.45) -> Gesture:
    """Classify the dominant axis only when its speed agrees with displacement."""
    dx, dy = displacement
    vx, vy = velocity
    magnitude = max(abs(dx), abs(dy))
    if magnitude < minimum or magnitude < ratio * min(abs(dx), abs(dy)):
        return Gesture.NEUTRAL
    if abs(dx) >= abs(dy) and abs(vx) >= speed and dx * vx > 0:
        return Gesture.RIGHT if dx > 0 else Gesture.LEFT
    if abs(dy) > abs(dx) and abs(vy) >= speed and dy * vy > 0:
        return Gesture.DOWN if dy > 0 else Gesture.UP
    return Gesture.NEUTRAL


class GestureRecognizer:
    """Debounce gestures and reject ambiguous/low-confidence motion."""

    def __init__(self, sensitivity: float = 1.0, minimum_confidence: float = 0.55,
                 filtered: bool = True, pause: bool = False) -> None:
        self.sensitivity = sensitivity
        self.minimum_confidence = minimum_confidence
        self.estimator = KalmanMotion() if filtered else RawMotion()
        self.pause = pause
        self.window = MotionWindow()
        self.last_event = -float("inf")
        self.noise = 0.0
        self.reset()

    def reset(self) -> None:
        self.estimator.reset()
        self.window.clear()
        self.last_time: float | None = None
        self.armed = True
        self.neutral_since: float | None = None
        self.candidate = Gesture.NEUTRAL
        self.candidate_since = 0.0
        self.pinch_since: float | None = None
        self.pinch_fired = False

    def update(self, observation: Observation, at: float) -> Gesture:
        if not observation.tracked or observation.confidence < self.minimum_confidence:
            self.reset()
            return Gesture.NEUTRAL
        if self.last_time is not None and at <= self.last_time:
            return Gesture.NEUTRAL
        if self.last_time is not None and at - self.last_time > 0.28:
            self.reset()
        dt = max(0.0, at - self.last_time) if self.last_time is not None else 0.0
        self.last_time = at
        motion = self.estimator.update(observation.position, at, observation.confidence)
        if motion is None:
            return Gesture.NEUTRAL

        if self.pause and observation.pinch:
            self.window.clear()
            self.candidate = Gesture.NEUTRAL
            self.armed = False
            self.neutral_since = None
            if self.pinch_since is None:
                self.pinch_since = at
            if not self.pinch_fired and at - self.pinch_since >= 0.72 and at - self.last_event >= 0.25:
                self.pinch_fired = True
                self.last_event = at
                return Gesture.PAUSE
            return Gesture.NEUTRAL
        self.pinch_since = None
        self.pinch_fired = False

        delta = self.window.displacement(at, motion.position)
        speed = hypot(*motion.velocity)
        offset = hypot(*delta)
        if speed < 0.14 and offset < 0.035:
            alpha = min(0.20, dt / 0.7)
            self.noise += alpha * (min(0.025, offset) - self.noise)
        uncertainty = 1.0 + 0.55 * (1.0 - observation.confidence)
        threshold = (0.065 + 2.0 * self.noise) * uncertainty / self.sensitivity
        decision = direction(delta, motion.velocity, threshold, 0.23 / self.sensitivity)
        if not self.armed:
            if offset < threshold * 0.58 and speed < 0.20 / self.sensitivity:
                if self.neutral_since is None:
                    self.neutral_since = at
                if at - self.neutral_since >= 0.10:
                    self.armed = True
                    self.window.clear()
            else:
                self.neutral_since = None
            return Gesture.NEUTRAL

        if decision != self.candidate:
            self.candidate = decision
            self.candidate_since = at
        if (decision != Gesture.NEUTRAL and at - self.candidate_since >= 0.055 and
                at - self.last_event >= 0.25):
            self.armed = False
            self.neutral_since = None
            self.last_event = at
            return decision
        return Gesture.NEUTRAL
