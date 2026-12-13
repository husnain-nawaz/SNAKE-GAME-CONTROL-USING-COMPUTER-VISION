"""Robust HSV calibration and confidence-gated contour tracking."""

from dataclasses import asdict, dataclass, replace
from math import exp, hypot, pi

import cv2
import numpy as np

from .preprocessing import crop, hsv_image, normalize
from .signals import Bounds, Observation, Point, Tracking


def hue_delta(hue: np.ndarray, center: float) -> np.ndarray:
    """Return signed shortest offsets on OpenCV's 180-bin hue circle."""
    return (hue.astype(float) - center + 90) % 180 - 90


@dataclass(frozen=True)
class Calibration:
    hue: float
    hue_radius: float
    sat_min: float
    sat_max: float
    value_min: float
    value_max: float
    value_reference: float
    roi: Bounds | None = None

    def as_dict(self) -> dict[str, float | Bounds | None]:
        return asdict(self)

    def mask(self, hsv: np.ndarray, light_offset: float = 0) -> np.ndarray:
        # Two inRange calls are enough when the inclusive hue interval wraps.
        low_h, high_h = round(self.hue - self.hue_radius), round(self.hue + self.hue_radius)
        low_sv = (round(self.sat_min), max(18, round(self.value_min + light_offset)))
        high_sv = (round(self.sat_max), min(255, round(self.value_max + light_offset)))
        if low_h >= 0 and high_h < 180:
            return cv2.inRange(hsv, (low_h, *low_sv), (high_h, *high_sv))
        lower_half = cv2.inRange(hsv, (0, *low_sv), (high_h % 180, *high_sv))
        upper_half = cv2.inRange(hsv, (low_h % 180, *low_sv), (179, *high_sv))
        return cv2.bitwise_or(lower_half, upper_half)


def calculate_thresholds(pixels: np.ndarray) -> Calibration:
    """Estimate a dominant hue, then fit robust percentiles to coherent pixels."""
    values = pixels.reshape(-1, 3)
    selected = values[(values[:, 1] >= 45) & (values[:, 2] >= 28)]
    if len(selected) < max(40, 0.45 * len(values)):
        raise ValueError("Use a brighter, saturated patch inside the object.")
    hist = np.bincount(selected[:, 0], minlength=180)
    density = sum(np.roll(hist, offset) for offset in range(-9, 10))
    seed = int(np.argmax(density))
    inliers = selected[np.abs(hue_delta(selected[:, 0], seed)) <= 15]
    if len(inliers) < max(40, 0.55 * len(values)):
        raise ValueError("The patch contains mixed colors. Drag inside a single color.")
    offsets = hue_delta(inliers[:, 0], seed)
    center = float((seed + np.median(offsets)) % 180)
    hue_radius = float(np.clip(np.quantile(np.abs(hue_delta(inliers[:, 0], center)), 0.9) + 5, 7, 20))
    sat_low, sat_high = np.quantile(inliers[:, 1], (0.1, 0.9))
    val_low, val_high = np.quantile(inliers[:, 2], (0.1, 0.9))
    return Calibration(center, hue_radius, max(35, float(sat_low) - 85),
                       min(255, float(sat_high) + 65), max(18, float(val_low) - 105),
                       min(255, float(val_high) + 95), float(np.median(inliers[:, 2])))


def calibrate(bgr: np.ndarray, bounds: Bounds) -> Calibration:
    """Calibrate from the selected region on the mirrored preview."""
    thresholds = calculate_thresholds(cv2.cvtColor(crop(bgr, bounds), cv2.COLOR_BGR2HSV))
    return replace(thresholds, roi=bounds)


@dataclass(frozen=True)
class Candidate:
    position: Point
    bounds: Bounds
    area: float
    confidence: float
    contour: np.ndarray


class ColorTracker:
    """Associate by color, area, shape, and recent position; reacquire on loss."""

    def __init__(self, calibration: Calibration | None, min_confidence: float = 0.55) -> None:
        self.calibration = calibration
        self.min_confidence = min_confidence
        self.position: Point | None = None
        self.area: float | None = None
        self.provisional: Candidate | None = None
        self.last_seen: float | None = None
        self.light_offset = 0.0

    def _candidate(self, contour: np.ndarray, hsv: np.ndarray, last: Point | None,
                   timestamp: float) -> Candidate | None:
        height, width = hsv.shape[:2]
        area = cv2.contourArea(contour)
        fraction = area / (width * height)
        if not 0.00045 <= fraction <= 0.28:
            return None
        x, y, w, h = cv2.boundingRect(contour)
        moments = cv2.moments(contour)
        hull = cv2.contourArea(cv2.convexHull(contour))
        perimeter = cv2.arcLength(contour, True)
        if not moments["m00"] or not hull or not perimeter:
            return None
        solidity = area / hull
        extent = area / (w * h)
        compactness = min(1.0, 4 * pi * area / perimeter ** 2)
        if solidity < 0.60 or extent < 0.24 or compactness < 0.17:
            return None
        position = normalize((moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]), width, height)
        gap = timestamp - self.last_seen if self.last_seen is not None else 0
        distance = hypot(position[0] - last[0], position[1] - last[1]) if last else 0.0
        radius = min(0.40, 0.095 + 2.2 * max(0, gap))
        if last is not None and distance > radius:
            return None
        continuity = exp(-0.5 * (distance / radius) ** 2)
        consistency = min(area, self.area) / max(area, self.area) if self.area else 1.0
        shape = (solidity + extent + compactness) / 3
        score = 0.25 + 0.30 * shape + 0.30 * continuity + 0.15 * consistency
        bounds = (x / width, y / height, w / width, h / height)
        return Candidate(position, bounds, area, score, contour)

    def track(self, bgr: np.ndarray, timestamp: float) -> Observation:
        model = self.calibration
        if model is None:
            return Observation(Tracking.UNCALIBRATED)
        hsv = hsv_image(bgr)
        mask = cv2.morphologyEx(model.mask(hsv, self.light_offset), cv2.MORPH_OPEN, None)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        recent = self.last_seen is not None and timestamp - self.last_seen < 0.32
        last = self.position if recent else None
        if not recent:
            self.area = None
        candidates = [item for contour in contours
                      if (item := self._candidate(contour, hsv, last, timestamp)) is not None]
        candidates.sort(key=lambda item: item.confidence, reverse=True)
        if (not candidates or candidates[0].confidence < self.min_confidence or
                (len(candidates) > 1 and candidates[0].confidence - candidates[1].confidence < 0.035)):
            self.provisional = None
            return Observation(Tracking.LOST)
        chosen = candidates[0]
        if last is None:
            previous = self.provisional
            self.provisional = chosen
            if previous is None or hypot(chosen.position[0] - previous.position[0],
                                         chosen.position[1] - previous.position[1]) > 0.15:
                return Observation(Tracking.ACQUIRING, confidence=chosen.confidence, bounds=chosen.bounds)
        self.position = chosen.position
        self.area = chosen.area
        self.last_seen = timestamp
        self.provisional = None
        # Update only the illumination term, anchored to the original calibration.
        if chosen.confidence > 0.82:
            x, y, w, h = cv2.boundingRect(chosen.contour)
            blob = np.zeros((h, w), np.uint8)
            cv2.drawContours(blob, [chosen.contour - (x, y)], -1, 255, cv2.FILLED)
            inside = (blob != 0) & (mask[y:y + h, x:x + w] != 0)
            samples = hsv[y:y + h, x:x + w, 2][inside]
            if len(samples):
                target = float(np.clip(np.median(samples) - model.value_reference,
                                       -50, 50))
                self.light_offset += 0.08 * (target - self.light_offset)
        return Observation(Tracking.TRACKED, chosen.position, chosen.confidence, chosen.bounds)

    def close(self) -> None:
        """Color tracking owns no external resource."""
