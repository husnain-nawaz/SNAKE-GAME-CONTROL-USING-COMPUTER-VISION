"""Camera capture, contour detection and frame-to-frame motion tracking."""

from collections import deque
import sys
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic
from typing import NamedTuple, Optional, Tuple

import cv2
import imutils
import numpy as np

from game import Heading


FRAME_SIDE = 600
HSV_MIN = (29, 86, 6)
HSV_MAX = (64, 255, 255)
LOOKBACK = 10
MOVE_THRESHOLD = 50


class Marker(NamedTuple):
    centroid: Tuple[int, int]
    circle_center: Tuple[int, int]
    radius: int


class Frame(NamedTuple):
    bgr: np.ndarray
    marker: Optional[Marker]
    trail: Tuple[Tuple[int, int], ...]
    heading: Optional[Heading]
    timestamp: float


def prepare_frame(source):
    mirrored = cv2.flip(source, 1)
    rows, cols = mirrored.shape[:2]
    if cols >= rows:
        fitted = imutils.resize(mirrored, width=FRAME_SIDE)
    else:
        fitted = imutils.resize(mirrored, height=FRAME_SIDE)
    rows, cols = fitted.shape[:2]
    top = (FRAME_SIDE - rows) // 2
    left = (FRAME_SIDE - cols) // 2
    return cv2.copyMakeBorder(fitted, top, FRAME_SIDE - rows - top,
                              left, FRAME_SIDE - cols - left, cv2.BORDER_CONSTANT)


def find_marker(image):
    smooth = cv2.GaussianBlur(image, (11, 11), 0)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    selected = cv2.inRange(hsv, HSV_MIN, HSV_MAX)
    clean = cv2.dilate(cv2.erode(selected, None, iterations=2), None, iterations=2)
    contours = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    (x, y), radius = cv2.minEnclosingCircle(contour)
    mass = cv2.moments(contour)
    if radius <= 10 or mass["m00"] <= 0:
        return None
    centroid = (round(mass["m10"] / mass["m00"]), round(mass["m01"] / mass["m00"]))
    return Marker(centroid, (round(x), round(y)), round(radius))


class Tracker:
    def __init__(self):
        self.positions = deque(maxlen=20)
        self.last_heading = None

    def process(self, source, timestamp):
        picture = prepare_frame(source)
        marker = find_marker(picture)
        if marker is None:
            self.positions.clear()
        else:
            self.positions.append(marker.centroid)

        heading = self.direction()
        command = heading if heading != self.last_heading else None
        self.last_heading = heading
        return Frame(picture, marker, tuple(self.positions), heading, timestamp), command

    def direction(self):
        if len(self.positions) <= LOOKBACK:
            return None
        old_x, old_y = self.positions[-1 - LOOKBACK]
        x, y = self.positions[-1]
        dx, dy = x - old_x, y - old_y
        if max(abs(dx), abs(dy)) <= MOVE_THRESHOLD:
            return None
        if abs(dx) >= abs(dy):
            return Heading.EAST if dx > 0 else Heading.WEST
        return Heading.SOUTH if dy > 0 else Heading.NORTH


class Webcam:
    def __init__(self, device=0):
        self.device = device
        self.latest = None
        self.error = None
        self.commands = Queue(maxsize=4)
        self._active = False
        self._opened_at = 0.0
        self._stop = Event()
        self._thread = None

    def enable(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self.latest = self.error = None
        self.take_commands()
        self._active = True
        self._opened_at = monotonic()
        self._stop.clear()
        self._thread = Thread(target=self._capture, name="marker-camera", daemon=True)
        self._thread.start()

    def disable(self):
        self._active = False
        self._stop.set()

    def close(self):
        self.disable()
        if self._thread is not None:
            self._thread.join(timeout=1.5)

    def state(self, now):
        if not self._active:
            if self._thread is not None and self._thread.is_alive():
                return "Stopping"
            return "Off"
        if self.error:
            return "Unavailable"
        current = self.latest
        if current is not None and now - current.timestamp < 2:
            return "Live"
        return "Waiting" if now - self._opened_at > 5 else "Opening"

    def take_commands(self):
        result = []
        while True:
            try:
                result.append(self.commands.get_nowait())
            except Empty:
                return result

    def publish(self, heading, timestamp):
        try:
            self.commands.put_nowait((heading, timestamp))
        except Full:
            # Skip input while the game loop has a backlog.
            pass

    def _capture(self):
        backend = cv2.CAP_MSMF if sys.platform == "win32" else cv2.CAP_ANY
        capture = None
        tracker = Tracker()
        failed = 0
        try:
            capture = cv2.VideoCapture(backend + self.device)
            if not capture.isOpened():
                self.error = "The webcam could not open."
                return
            while not self._stop.is_set():
                ok, bgr = capture.read()
                if not ok or bgr is None:
                    failed += 1
                    if failed == 16:
                        self.error = "The webcam stopped sending frames."
                        return
                    self._stop.wait(0.06)
                    continue
                failed = 0
                timestamp = monotonic()
                self.latest, heading = tracker.process(bgr, timestamp)
                if heading is not None:
                    self.publish(heading, timestamp)
                self._stop.wait(1 / 30)
        except cv2.error:
            self.error = "OpenCV could not read the webcam."
        finally:
            if capture is not None:
                capture.release()
