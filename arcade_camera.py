"""Webcam input for Snake Arcade, using the legacy project's green-marker method."""

from collections import deque
import sys
from threading import Event, Thread
from time import monotonic
from typing import NamedTuple, Optional, Tuple

import cv2
import numpy as np


class Observation(NamedTuple):
    time: float
    rgb: np.ndarray
    center: Optional[Tuple[float, float]]
    bounds: Optional[Tuple[float, float, float, float]]


def track_marker(frame, timestamp):
    height, width = frame.shape[:2]
    preview = cv2.resize(cv2.flip(frame, 1), (320, max(1, round(height * 320 / width))))
    hsv = cv2.cvtColor(cv2.GaussianBlur(preview, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (29, 86, 6), (75, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, None, iterations=2)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
    if not contours:
        return Observation(timestamp, rgb, None, None)

    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    moments = cv2.moments(contour)
    height, width = mask.shape
    if not (70 <= area <= width * height * 0.35) or not moments["m00"]:
        return Observation(timestamp, rgb, None, None)

    center = (moments["m10"] / moments["m00"] / width,
              moments["m01"] / moments["m00"] / height)
    x, y, box_width, box_height = cv2.boundingRect(contour)
    bounds = (x / width, y / height, box_width / width, box_height / height)
    return Observation(timestamp, rgb, center, bounds)


class MarkerMotion:
    def __init__(self):
        self.points = deque(maxlen=40)

    def update(self, center, timestamp):
        if center is None:
            self.points.clear()
            return None
        while self.points and timestamp - self.points[0][0] > 0.45:
            self.points.popleft()
        self.points.append((timestamp, center))
        previous = self.points[0][1]
        dx, dy = center[0] - previous[0], center[1] - previous[1]
        if max(abs(dx), abs(dy)) < 0.13:
            return None

        self.points.clear()
        self.points.append((timestamp, center))
        if abs(dx) >= abs(dy):
            return (1 if dx > 0 else -1, 0)
        return (0, 1 if dy > 0 else -1)


class Camera:
    def __init__(self, index=0):
        self.index = index
        self.latest = None
        self.failure = None
        self.enabled = False
        self._started_at = 0
        self._worker = None
        self._stop = Event()

    @property
    def busy(self):
        return self._worker is not None and self._worker.is_alive()

    def start(self):
        if self.busy:
            return
        self.enabled = True
        self._started_at = monotonic()
        self.latest = None
        self.failure = None
        self._stop.clear()
        self._worker = Thread(target=self._read, daemon=True)
        self._worker.start()

    def stop(self):
        self.enabled = False
        self._stop.set()

    def close(self):
        self.stop()
        if self._worker is not None:
            self._worker.join(timeout=1.5)

    def state(self, now):
        if not self.enabled:
            return "stopping" if self.busy else "off"
        if self.failure:
            return "unavailable"
        if self.latest is not None and now - self.latest.time < 2:
            return "live"
        if now - self._started_at > 5:
            return "waiting"
        return "starting"

    def _read(self):
        backend = cv2.CAP_MSMF if sys.platform == "win32" else cv2.CAP_ANY
        capture = None
        try:
            capture = cv2.VideoCapture(backend + self.index)
            if not capture.isOpened():
                self.failure = "Camera couldn't open. Close other camera apps and try again."
                return
            misses = 0
            while not self._stop.is_set():
                ok, frame = capture.read()
                if ok and frame is not None:
                    self.latest = track_marker(frame, monotonic())
                    misses = 0
                else:
                    misses += 1
                    if misses >= 20:
                        self.failure = "The camera stopped sending frames."
                        return
                self._stop.wait(1 / 30)
        except cv2.error:
            self.failure = "OpenCV couldn't read the camera."
        finally:
            if capture is not None:
                capture.release()
