"""CSV event streams and session provenance for vision experiments."""

import csv
import json
import platform
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4

from . import __version__
from .config import Mode, Settings
from .pipeline import Result

SCHEMA = 1
FRAME_FIELDS = ("session_id", "timestamp_utc", "elapsed_s", "sequence", "trial_id", "expected_gesture",
                "detected_gesture", "mode", "confidence", "processing_ms", "fps", "tracking_status",
                "calibration", "light_offset", "source", "lighting", "distance_cm", "background",
                "hand", "width", "height", "capture_width", "capture_height")
TRIAL_FIELDS = ("session_id", "trial_id", "kind", "expected_gesture", "start_s", "end_s",
                "reveal_s", "completion", "calibration")


@dataclass(frozen=True)
class Conditions:
    participant: str
    lighting: str
    distance_cm: float
    background: str
    notes: str = ""


@dataclass(frozen=True)
class Trial:
    identifier: int
    kind: str
    expected: str
    start: float
    end: float
    reveal: float | None = None
    complete: bool = True
    calibration: str = ""


def installed_versions() -> dict[str, str]:
    versions = {"visionsnake": __version__, "python": platform.python_version()}
    for package in ("numpy", "opencv-contrib-python", "pygame", "mediapipe", "matplotlib"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "unavailable"
    return versions


class Recorder:
    """Record one fixed-configuration experimental session without video."""

    def __init__(self, root: Path, settings: Settings, conditions: Conditions, source: str,
                 protocol: dict, *, origin: float | None = None) -> None:
        self.id = str(uuid4())
        self.directory = root / self.id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.origin = monotonic() if origin is None else origin
        self.wall = datetime.now(timezone.utc)
        self.settings = settings
        self.conditions = conditions
        self.source = source
        self._lock = Lock()
        self._active: Trial | None = None
        self._closed = False
        model_hash = ""
        if settings.mode == Mode.HAND and settings.model.is_file():
            model_hash = sha256(settings.model.read_bytes()).hexdigest()
        settings_data = asdict(settings)
        settings_data["model"] = settings.model.name
        manifest = {"schema": SCHEMA, "session_id": self.id, "started_utc": self.wall.isoformat(),
                    "source": source, "settings": settings_data, "conditions": asdict(conditions),
                    "protocol": protocol, "model_sha256": model_hash, "versions": installed_versions(),
                    "platform": platform.platform()}
        (self.directory / "session.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self._frames = (self.directory / "frames.csv").open("w", newline="", encoding="utf-8")
        self._trials = (self.directory / "trials.csv").open("w", newline="", encoding="utf-8")
        self._frame_writer = csv.DictWriter(self._frames, FRAME_FIELDS)
        self._trial_writer = csv.DictWriter(self._trials, TRIAL_FIELDS)
        self._frame_writer.writeheader()
        self._trial_writer.writeheader()

    def begin_trial(self, trial: Trial) -> None:
        with self._lock:
            self._active = trial

    def end_trial(self, trial: Trial) -> None:
        with self._lock:
            self._active = None
            self._trial_writer.writerow(dict(
                session_id=self.id, trial_id=trial.identifier, kind=trial.kind,
                expected_gesture=trial.expected, start_s=trial.start - self.origin,
                end_s=trial.end - self.origin,
                reveal_s="" if trial.reveal is None else trial.reveal - self.origin,
                completion="complete" if trial.complete else "interrupted",
                calibration=trial.calibration))
            self._frames.flush()
            self._trials.flush()

    def record_frame(self, result: Result) -> None:
        elapsed = result.captured_at - self.origin
        height, width = result.image.shape[:2]
        condition = self.conditions
        with self._lock:
            if self._closed:
                return
            active = self._active
            if active and not active.start <= result.captured_at < active.end:
                active = None
            self._frame_writer.writerow(dict(
                session_id=self.id, timestamp_utc=(self.wall + timedelta(seconds=elapsed)).isoformat(),
                elapsed_s=elapsed, sequence=result.sequence,
                trial_id=active.identifier if active else "",
                expected_gesture=active.expected if active else "",
                detected_gesture=result.gesture.value, mode=self.settings.mode.value,
                confidence=result.observation.confidence, processing_ms=result.processing_ms,
                fps=result.fps, tracking_status=result.observation.status.value,
                calibration=calibration_json(result), light_offset=result.light_offset,
                source=self.source, lighting=condition.lighting, distance_cm=condition.distance_cm,
                background=condition.background, hand=result.observation.hand, width=width, height=height,
                capture_width=result.source_size[0], capture_height=result.source_size[1]))

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._frames.close()
            self._trials.close()


def calibration_json(result: Result | None) -> str:
    return json.dumps(result.calibration.as_dict(), sort_keys=True) if result and result.calibration else ""
