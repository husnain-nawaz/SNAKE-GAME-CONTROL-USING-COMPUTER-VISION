"""Compose preprocessing, tracking and gesture estimation into frame results."""

from collections import deque
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from .color import Calibration, ColorTracker
from .config import Mode, Settings
from .gestures import GestureRecognizer
from .hand import HandTracker
from .preprocessing import hsv_image, normalize, prepare
from .signals import Gesture, Observation, Tracking


class FixedHSVBaseline:
    """Adapt the historical single-thread controller for in-process scoring.

    Attribution: Mohit Singh (MIT, see LICENSE). Preserve its fixed thresholds,
    point indexing, horizontal priority, and repeated-key suppression.
    """

    def __init__(self) -> None:
        self.points: deque[tuple[int, int]] = deque(maxlen=20)
        self.frames = 0
        self.last = Gesture.NEUTRAL

    def track(self, image: np.ndarray) -> tuple[Observation, Gesture]:
        hsv = hsv_image(image, kernel=11)
        mask = cv2.inRange(hsv, (29, 86, 6), (64, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, None, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        obs = Observation(Tracking.LOST)
        if contours:
            contour = max(contours, key=cv2.contourArea)
            _, radius = cv2.minEnclosingCircle(contour)
            moments = cv2.moments(contour)
            if radius > 10 and moments["m00"]:
                center = (int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"]))
                self.points.appendleft(center)
                h, w = image.shape[:2]
                x, y, bw, bh = cv2.boundingRect(contour)
                obs = Observation(Tracking.TRACKED, normalize(center, w, h), 1.0,
                                  (x / w, y / h, bw / w, bh / h))
        self.frames += 1
        if self.frames <= 10 or len(self.points) < 10:
            return obs, Gesture.NEUTRAL
        prev, recent = self.points[-10], self.points[1]
        dx, dy = recent[0] - prev[0], recent[1] - prev[1]
        gesture = Gesture.NEUTRAL
        if abs(dx) > 50:
            gesture = Gesture.RIGHT if dx > 0 else Gesture.LEFT
        elif abs(dy) > 50:
            gesture = Gesture.DOWN if dy > 0 else Gesture.UP
        if gesture in (Gesture.NEUTRAL, self.last):
            return obs, Gesture.NEUTRAL
        self.last = gesture
        return obs, gesture


@dataclass(frozen=True)
class Result:
    sequence: int
    captured_at: float
    image: np.ndarray
    observation: Observation
    gesture: Gesture
    processing_ms: float
    fps: float
    calibration: Calibration | None
    light_offset: float
    notice: str = ""
    source_size: tuple[int, int] = (0, 0)


class Pipeline:
    """Synchronous vision core shared by the worker and synthetic tests."""

    def __init__(self, settings: Settings, calibration: Calibration | None = None) -> None:
        self.settings = settings
        self.calibration = calibration
        self.baseline = FixedHSVBaseline() if settings.mode == Mode.BASELINE else None
        self.tracker = None
        if settings.mode == Mode.HAND:
            self.tracker = HandTracker(settings.model, settings.handedness, settings.min_confidence,
                                       mirrored=True)
        elif self.baseline is None:
            self.tracker = ColorTracker(calibration, settings.min_confidence)
        self.recognizer = GestureRecognizer(
            settings.sensitivity, settings.min_confidence, filtered=settings.mode != Mode.COLOR_RAW,
            pause=settings.mode == Mode.HAND and settings.pause_gesture)
        self.timings: deque[float] = deque(maxlen=60)
        self.width = 600 if self.baseline else settings.width

    def process(self, frame: np.ndarray, at: float, sequence: int, notice: str = "") -> Result:
        start = perf_counter()
        image = prepare(frame, self.width)
        if self.baseline:
            observation, gesture = self.baseline.track(image)
        else:
            assert self.tracker is not None
            observation = self.tracker.track(image, at)
            gesture = self.recognizer.update(observation, at)
        processing_ms = (perf_counter() - start) * 1000
        self.timings.append(at)
        span = at - self.timings[0]
        fps = (len(self.timings) - 1) / span if span > 0 else 0.0
        offset = self.tracker.light_offset if isinstance(self.tracker, ColorTracker) else 0.0
        height, width = frame.shape[:2]
        return Result(sequence, at, image, observation, gesture, processing_ms, fps,
                      self.calibration, offset, notice, (width, height))

    def close(self) -> None:
        if self.tracker is not None:
            self.tracker.close()
