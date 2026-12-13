"""Coordinate transforms and shared camera image preparation."""

import cv2
import numpy as np

from .signals import Bounds, Point


def normalize(point: Point, width: int, height: int) -> Point:
    """Express image coordinates as fractions of the width and height."""
    if min(width, height) <= 0:
        raise ValueError("Image dimensions must be positive.")
    return point[0] / width, point[1] / height


def prepare(frame: np.ndarray, width: int | None = None) -> np.ndarray:
    """Mirror a BGR frame and optionally resize it while keeping its aspect ratio."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError("Expected a nonempty three-channel BGR image.")
    image = cv2.flip(frame, 1)
    h, w = image.shape[:2]
    if width is not None and width != w:
        interpolation = cv2.INTER_AREA if width < w else cv2.INTER_LINEAR
        image = cv2.resize(image, (width, max(1, round(h * width / w))), interpolation=interpolation)
    return image


def hsv_image(bgr: np.ndarray, kernel: int = 5) -> np.ndarray:
    return cv2.cvtColor(cv2.GaussianBlur(bgr, (kernel, kernel), 0), cv2.COLOR_BGR2HSV)


def crop(image: np.ndarray, bounds: Bounds) -> np.ndarray:
    """Crop normalized XYWH coordinates, clamped to the frame."""
    h, w = image.shape[:2]
    x, y, width, height = bounds
    x0, y0 = max(0, round(x * w)), max(0, round(y * h))
    x1, y1 = min(w, round((x + width) * w)), min(h, round((y + height) * h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise ValueError("Select a patch at least 8 by 8 camera pixels.")
    return image[y0:y1, x0:x1]
