"""MediaPipe Tasks adapter for normalized landmarks and palm motion."""

from __future__ import annotations

from math import hypot, isfinite
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .signals import Observation, Point, Tracking

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarkerResult

# Each chain starts at the wrist or a connected palm joint.
HAND_CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12),
               (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (0, 17))


class HandTracker:
    """Track either hand, maintaining spatial continuity when both are present."""

    def __init__(self, model: Path, side: str, confidence: float, *, mirrored: bool = False) -> None:
        if not model.is_file():
            raise OSError(f"Hand model missing. See README or use --model ({model.name}).")
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as error:
            raise OSError("MediaPipe Tasks is required. Install requirements.txt.") from error
        self.mp = mp
        self.detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=confidence,
            min_hand_presence_confidence=confidence,
            min_tracking_confidence=confidence,
        ))
        self.side, self.min_confidence = side, confidence
        self.mirrored = mirrored
        self.previous: Point | None = None
        self.last_time_ms = -1

    def track(self, bgr: np.ndarray, timestamp: float) -> Observation:
        self.last_time_ms = max(self.last_time_ms + 1, int(timestamp * 1000))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = self.detector.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), self.last_time_ms)
        observation = landmark_observation(result, self.side, self.min_confidence,
                                           self.previous, rgb.shape[1] / rgb.shape[0],
                                           mirrored=self.mirrored)
        self.previous = observation.position
        return observation

    def close(self) -> None:
        self.detector.close()


def landmark_observation(result: HandLandmarkerResult, side: str, minimum: float,
                         previous: Point | None, aspect: float, *, mirrored: bool = False) -> Observation:
    """Translate native landmarks. The reported score is handedness confidence."""
    candidates = []
    for landmarks, categories in zip(result.hand_landmarks, result.handedness):
        if len(landmarks) != 21 or not categories:
            continue
        category = categories[0]
        label = category.category_name.lower()
        if mirrored:
            # MediaPipe Tasks reports opposite handedness on reflected input.
            label = {"left": "right", "right": "left"}.get(label, label)
        score = float(category.score)
        if not isfinite(score) or score < minimum or side not in ("any", label):
            continue
        points = tuple((float(p.x), float(p.y), float(p.z)) for p in landmarks)
        if not all(isfinite(v) for point in points for v in point):
            continue
        palm = (0, 5, 9, 13, 17)
        x, y = (sum(points[i][axis] for i in palm) / len(palm) for axis in (0, 1))
        if not 0 <= x <= 1 or not 0 <= y <= 1:
            continue
        index, pinky = points[5], points[17]
        thumb, tip = points[4], points[8]
        span = hypot((index[0] - pinky[0]) * aspect, index[1] - pinky[1])
        separation = hypot((thumb[0] - tip[0]) * aspect, thumb[1] - tip[1])
        distance = hypot(x - previous[0], y - previous[1]) if previous else 0
        candidates.append((score - 2 * distance, distance, Observation(
            Tracking.TRACKED, (x, y), score, landmarks=points, hand=label,
            pinch=span > 0.01 and separation < 0.27 * span)))
    if not candidates:
        return Observation(Tracking.LOST)
    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    _, distance, chosen = candidates[0]
    if previous is not None and distance > 0.27:
        return Observation(Tracking.LOST)
    return chosen
