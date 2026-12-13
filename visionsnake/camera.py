"""Nonblocking OpenCV capture and a newest-frame vision worker."""

from collections import deque
from dataclasses import dataclass
from threading import Event, Lock, Thread
from time import monotonic
from typing import Callable, Protocol

import cv2
import numpy as np

from .color import Calibration, calibrate
from .config import Mode, Settings
from .pipeline import Pipeline, Result
from .signals import Bounds, Gesture


class Capture(Protocol):
    def isOpened(self) -> bool: ...
    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def release(self) -> None: ...


def open_camera(settings: Settings) -> Capture:
    """Open and configure a device. Drivers can negotiate different sizes."""
    backends = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}
    capture = cv2.VideoCapture(settings.camera_index, backends[settings.camera_backend])
    if capture.isOpened():
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, settings.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.height)
        capture.set(cv2.CAP_PROP_FPS, settings.max_fps)
    return capture


class SyntheticCapture:
    """Animated high-contrast marker for the camera-free practice mode."""

    def __init__(self, settings: Settings) -> None:
        self.size = (settings.height, settings.width, 3)
        self.started = monotonic()

    def isOpened(self) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        h, w, _ = self.size
        frame = np.full(self.size, (26, 26, 26), np.uint8)
        # Move once in each cardinal direction, separated by neutral holds.
        route = ((0.50, 0.50), (0.72, 0.50), (0.72, 0.27), (0.50, 0.27), (0.50, 0.50))
        phase = (monotonic() - self.started) % 6 / 1.5
        index = int(phase)
        blend = min(1.0, max(0.0, (phase - index - 0.47) * 4))
        x, y = ((1 - blend) * a + blend * b for a, b in zip(route[index], route[index + 1]))
        cv2.circle(frame, (round((1 - x) * w), round(y * h)), max(10, min(w, h) // 12),
                   (34, 228, 43), -1)
        return True, frame

    def release(self) -> None:
        """The synthetic source owns no hardware."""


@dataclass(frozen=True)
class Snapshot:
    state: str
    latest: Result | None
    commands: tuple[tuple[Gesture, float], ...]
    failure: str


class CameraWorker:
    """Own capture and tracking on one worker with bounded UI delivery."""

    def __init__(self, settings: Settings, source: Callable[[Settings], Capture] = open_camera,
                 on_result: Callable[[Result], None] | None = None) -> None:
        self.settings = settings
        self.source = source
        self.on_result = on_result
        self._lock = Lock()
        self._stop = Event()
        self._thread: Thread | None = None
        self._revision = 0
        self._sequence = 0
        self._result: Result | None = None
        self._failure = ""
        self._state = "Off"
        self._calibration: Calibration | None = None
        self._request: tuple[np.ndarray, Bounds, int] | None = None
        self._gestures: deque[tuple[Gesture, float]] = deque(maxlen=8)

    def start(self) -> bool:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return False
            self._failure = ""
            self._state = "Opening"
            self._result = None
            self._gestures.clear()
            self._stop.clear()
            self._thread = Thread(target=self._run, name="VisionSnake camera", daemon=True)
            self._thread.start()
            return True

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            self._result = None
            self._gestures.clear()
            self._request = None
            self._state = "Stopping" if self._thread and self._thread.is_alive() else "Off"

    def close(self) -> None:
        self.stop()
        if self._thread:
            self._thread.join(timeout=1.0)

    def configure(self, settings: Settings) -> None:
        """Switch tracking settings without reopening the camera."""
        with self._lock:
            self.settings = settings
            self._revision += 1
            self._result = None
            self._gestures.clear()
            self._request = None
            if self._state in ("Live", "Vision error"):
                self._state = "Configuring"
            self._failure = ""

    def set_roi(self, image: np.ndarray, region: Bounds) -> None:
        with self._lock:
            self._request = image, region, self._revision
            self._gestures.clear()

    def snapshot(self) -> Snapshot:
        with self._lock:
            snapshot = Snapshot(self._state, self._result, tuple(self._gestures), self._failure)
            self._gestures.clear()
            return snapshot

    def _run(self) -> None:
        capture = None
        pipeline = None
        active_revision = -1
        problem = ""
        notice = ""
        misses = 0
        try:
            capture = self.source(self.settings)
            if not capture.isOpened():
                raise OSError("Could not open camera. Check permissions, device index, or other camera apps.")
            while not self._stop.is_set():
                cycle = monotonic()
                with self._lock:
                    settings, revision = self.settings, self._revision
                    request, self._request = self._request, None
                rebuild = revision != active_revision
                color = settings.mode in (Mode.COLOR, Mode.COLOR_RAW)
                if rebuild:
                    notice = ""
                if color and request and request[2] == revision:
                    try:
                        self._calibration = calibrate(*request[:2])
                        rebuild = True
                        notice = "Color calibration saved for this session."
                    except (ValueError, cv2.error) as error:
                        notice = str(error)
                if rebuild:
                    if pipeline is not None:
                        pipeline.close()
                        pipeline = None
                    active_revision = revision
                    problem = ""
                    try:
                        pipeline = Pipeline(settings, self._calibration if color else None)
                    except (OSError, RuntimeError, ValueError, ImportError, AttributeError, cv2.error) as error:
                        problem = str(error)
                ok, frame = capture.read()
                at = monotonic()
                if not ok or frame is None or not frame.size:
                    misses += 1
                    if misses >= 8:
                        raise OSError("Camera stopped delivering frames. Reconnect it and retry.")
                else:
                    misses = 0
                    self._sequence += 1
                    result = pipeline.process(frame, at, self._sequence, notice) if pipeline else None
                    if result is None:
                        with self._lock:
                            if self._revision == revision and not self._stop.is_set():
                                self._state, self._failure = "Vision error", problem
                    else:
                        # A game poll can skip preview frames. Its event queue and CSV
                        # callback receive each processed command independently.
                        with self._lock:
                            publish = self._revision == revision and not self._stop.is_set()
                            if publish:
                                self._result, self._state, self._failure = result, "Live", ""
                                if result.gesture != Gesture.NEUTRAL:
                                    self._gestures.append((result.gesture, at))
                        if publish and self.on_result:
                            self.on_result(result)
                self._stop.wait(max(0.0, 1 / settings.max_fps - (monotonic() - cycle)))
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            with self._lock:
                if not self._stop.is_set():
                    self._state, self._failure = "Unavailable", str(error)
                    self._result = None
                    self._gestures.clear()
        finally:
            try:
                if pipeline is not None:
                    pipeline.close()
            finally:
                try:
                    if capture is not None:
                        capture.release()
                finally:
                    with self._lock:
                        if self._stop.is_set():
                            self._state = "Off"
