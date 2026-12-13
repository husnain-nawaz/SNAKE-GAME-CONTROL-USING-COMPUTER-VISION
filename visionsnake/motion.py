"""Timestamp-aware position and velocity estimates."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .signals import Point


@dataclass(frozen=True)
class Motion:
    position: Point
    velocity: Point


class KalmanMotion:
    """Constant velocity in normalized coordinates with white acceleration noise."""

    def __init__(self, measurement_noise: float = 0.009, acceleration: float = 2.5) -> None:
        self.measurement_noise = measurement_noise
        self.acceleration = acceleration
        self.state: np.ndarray | None = None
        self.covariance = np.eye(4)
        self.at: float | None = None

    def reset(self) -> None:
        self.state = None
        self.at = None

    def update(self, point: Point | None, timestamp: float, confidence: float = 1.0) -> Motion | None:
        if self.at is not None and timestamp <= self.at:
            return self.estimate()
        if self.at is None or timestamp - self.at > 0.35:
            self.reset()
            if point is None:
                return None
            self.state = np.array([*point, 0, 0], dtype=float)
            self.covariance = np.diag([self.measurement_noise ** 2] * 2 + [1.0] * 2)
        else:
            dt = timestamp - self.at
            transition = np.eye(4)
            transition[:2, 2:] = np.eye(2) * dt
            noise_mapping = np.vstack((np.eye(2) * dt ** 2 / 2, np.eye(2) * dt))
            self.state = transition @ self.state
            self.covariance = (transition @ self.covariance @ transition.T +
                               self.acceleration ** 2 * noise_mapping @ noise_mapping.T)
            if point is not None:
                noise = np.eye(2) * (self.measurement_noise ** 2 / max(0.1, confidence))
                predicted_measurement = self.covariance[:2, :2] + noise
                gain = np.linalg.solve(predicted_measurement, self.covariance[:2, :]).T
                self.state += gain @ (np.asarray(point) - self.state[:2])
                joseph = np.eye(4)
                joseph[:, :2] -= gain
                self.covariance = joseph @ self.covariance @ joseph.T + gain @ noise @ gain.T
        self.at = timestamp
        return self.estimate()

    def estimate(self) -> Motion | None:
        if self.state is None:
            return None
        x, y, vx, vy = map(float, self.state)
        return Motion((x, y), (vx, vy))


class RawMotion:
    """Unfiltered center and two-sample velocity for the B ablation."""

    def __init__(self) -> None:
        self.last: tuple[Point, float] | None = None

    def reset(self) -> None:
        self.last = None

    def update(self, point: Point | None, timestamp: float, confidence: float = 1.0) -> Motion | None:
        if point is None:
            self.reset()
            return None
        velocity = (0.0, 0.0)
        if self.last is not None:
            previous, at = self.last
            dt = timestamp - at
            if dt <= 0:
                return None
            if dt <= 0.35:
                velocity = ((point[0] - previous[0]) / dt, (point[1] - previous[1]) / dt)
        self.last = point, timestamp
        return Motion(point, velocity)


class MotionWindow:
    """Compare positions across a recent time window."""

    def __init__(self, seconds: float = 0.22) -> None:
        self.seconds = seconds
        self.points: deque[tuple[float, Point]] = deque()

    def clear(self) -> None:
        self.points.clear()

    def displacement(self, timestamp: float, point: Point) -> Point:
        while self.points and timestamp - self.points[0][0] > self.seconds:
            self.points.popleft()
        self.points.append((timestamp, point))
        origin = self.points[0][1]
        return point[0] - origin[0], point[1] - origin[1]
