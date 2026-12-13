from collections import Counter
from os import environ
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from visionsnake.color import ColorTracker, calibrate, calculate_thresholds
from visionsnake.config import Mode, Settings
from visionsnake.gestures import GestureRecognizer, direction
from visionsnake.hand import HandTracker, landmark_observation
from visionsnake.motion import KalmanMotion, RawMotion
from visionsnake.pipeline import Pipeline
from visionsnake.preprocessing import crop, normalize, prepare
from visionsnake.signals import Gesture, Observation, Tracking


def marker(x=120, y=110, hue=0, value=210, width=320, height=240, radius=18):
    hsv = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.circle(hsv, (x, y), radius, (hue, 235, value), -1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def test_normalization_and_mirroring():
    assert normalize((80, 60), 320, 240) == (0.25, 0.25)
    assert normalize((160, 120), 640, 480) == (0.25, 0.25)
    with pytest.raises(ValueError):
        normalize((0, 0), 0, 100)
    image = np.zeros((20, 40, 3), dtype=np.uint8)
    image[:, 0] = 255
    assert prepare(image, 80).shape == (40, 80, 3)
    assert prepare(image)[0, -1].tolist() == [255, 255, 255]
    assert crop(image, (0.25, 0.25, 0.5, 0.5)).shape == (10, 20, 3)
    with pytest.raises(ValueError):
        crop(image, (0.2, 0.2, 0.02, 0.02))


def test_calibration_wraps_red_and_rejects_outliers():
    pixels = np.array([(178, 225, 200)] * 55 + [(1, 228, 201)] * 55 +
                      [(70, 245, 255)] * 12 + [(0, 0, 12)] * 20, dtype=np.uint8)
    model = calculate_thresholds(pixels)
    hsv = np.array([[(179, 230, 210), (0, 230, 210), (65, 230, 210), (1, 2, 210)]], dtype=np.uint8)
    assert model.hue > 170 or model.hue < 10
    assert model.mask(hsv).tolist() == [[255, 255, 0, 0]]
    blue = np.tile(np.array([112, 190, 160], np.uint8), (100, 1))
    assert calculate_thresholds(blue).mask(np.array([[(112, 180, 160)]], np.uint8))[0, 0] == 255
    with pytest.raises(ValueError, match="saturated"):
        calculate_thresholds(np.zeros((80, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="mixed"):
        calculate_thresholds(np.array([(28, 210, 200), (75, 220, 210)] * 60, np.uint8))


def test_recovery_brightness_and_temporal_disambiguation():
    sample = marker()
    model = calibrate(sample, (0.35, 0.4, 0.05, 0.08))
    tracker = ColorTracker(model)
    assert tracker.track(sample, 1).status == Tracking.ACQUIRING
    assert tracker.track(sample, 1.04).tracked
    for i in range(15):
        assert tracker.track(marker(121 + i, value=205 - i * 4), 1.08 + i * .04).tracked
    assert abs(tracker.light_offset) > 0.1
    assert tracker.track(np.zeros_like(sample), 1.72).status == Tracking.LOST
    assert tracker.track(marker(260, 150), 2.40).status == Tracking.ACQUIRING
    assert tracker.track(marker(263, 150), 2.44).tracked

    ambiguous = sample.copy()
    cv2.circle(ambiguous, (235, 110), 18, tuple(map(int, sample[110, 120])), -1)
    assert ColorTracker(model).track(ambiguous, 1).status == Tracking.LOST


def test_timestamp_aware_raw_and_kalman_behavior():
    raw, filtered = RawMotion(), KalmanMotion()
    assert raw.update((0.1, 0.3), 1).velocity == (0.0, 0.0)
    assert raw.update((0.2, 0.3), 1.2).velocity == pytest.approx((0.5, 0))
    assert raw.update((0.4, 0.3), 1.2) is None
    assert raw.update(None, 1.3) is None
    assert raw.update((0.7, 0.3), 1.4).velocity == (0, 0)
    raw.reset()

    at = 0.0
    raw_error, filtered_error = [], []
    for i in range(60):
        at += 0.019 if i % 2 else 0.044
        truth = 0.2 + 0.28 * at
        position = (truth + (0.012 if i % 2 else -0.012), 0.45)
        raw_error.append(abs(raw.update(position, at).position[0] - truth))
        filtered_error.append(abs(filtered.update(position, at).position[0] - truth))
    assert sum(filtered_error[10:]) < sum(raw_error[10:]) / 2
    assert filtered.estimate().velocity[0] == pytest.approx(0.28, abs=0.12)
    current = filtered.estimate()
    assert filtered.update(None, at + 0.04).position[0] > current.position[0]
    assert filtered.update(None, at + 0.7) is None
    assert filtered.update((0.8, 0.2), at + 1).velocity == (0, 0)


@pytest.mark.parametrize("delta, velocity, gesture", [
    ((0.12, 0.01), (0.6, 0.1), Gesture.RIGHT),
    ((-0.12, 0.01), (-0.6, 0.1), Gesture.LEFT),
    ((0.01, -0.12), (0.1, -0.6), Gesture.UP),
    ((0.01, 0.12), (0.1, 0.6), Gesture.DOWN),
    ((0.08, 0.08), (0.4, 0.4), Gesture.NEUTRAL),
    ((0.03, 0), (0.9, 0), Gesture.NEUTRAL),
    ((0.13, 0), (-0.9, 0), Gesture.NEUTRAL),
])
def test_direction_rejects_dead_zone_diagonals_and_conflicting_velocity(delta, velocity, gesture):
    assert direction(delta, velocity, 0.065, 0.23) == gesture


def test_pinch_is_debounced_and_low_confidence_rejected():
    recognizer = GestureRecognizer(pause=True)
    pinched = Observation(Tracking.TRACKED, (0.4, 0.4), 0.95, pinch=True)
    results = [recognizer.update(pinched, i / 30) for i in range(60)]
    assert Counter(results)[Gesture.PAUSE] == 1
    low_confidence = [recognizer.update(Observation(Tracking.TRACKED, (i / 35, 0.4), 0.1),
                                       2 + i / 30) for i in range(30)]
    assert set(low_confidence) == {Gesture.NEUTRAL}


@pytest.mark.parametrize("mode", [Mode.COLOR_RAW, Mode.COLOR])
def test_synthetic_color_pipeline_rearms_without_false_loss_command(mode):
    settings = Settings(mode=mode, width=320, height=240)
    model = calibrate(marker(), (0.35, 0.4, 0.05, 0.08))
    pipeline = Pipeline(settings, model)
    sequence = [120] * 16 + [120 - 4 * i for i in range(1, 16)] + [60] * 24
    sequence += [60 + 4 * i for i in range(1, 16)] + [120] * 18 + [None] * 14 + [80] * 18
    out = []
    for i, x in enumerate(sequence):
        image = marker(x=x) if x is not None else np.zeros((240, 320, 3), np.uint8)
        result = pipeline.process(image, i / 30, i)
        if result.gesture != Gesture.NEUTRAL:
            out.append(result.gesture)
    assert out == [Gesture.RIGHT, Gesture.LEFT]
    assert result.observation.tracked
    assert result.fps == pytest.approx(30)
    assert result.processing_ms >= 0


def test_fixed_hsv_baseline_matches_historical_synthetic_sequence():
    baseline = Pipeline(Settings(mode=Mode.BASELINE))
    frames = [marker(x=599 - (250 + 8 * i), y=215, hue=60, value=255, width=600, height=450)
              for i in range(24)]
    events = [(i, result.gesture) for i, frame in enumerate(frames, 1)
              if (result := baseline.process(frame, i / 30, i)).gesture != Gesture.NEUTRAL]
    assert events == [(18, Gesture.RIGHT)]


def test_hand_handedness_filter_normalization_and_pinch():
    def hand(x):
        points = [SimpleNamespace(x=x, y=0.4, z=-0.01) for _ in range(21)]
        points[5] = SimpleNamespace(x=x - 0.04, y=0.4, z=0)
        points[17] = SimpleNamespace(x=x + 0.04, y=0.4, z=0)
        return points

    sample = SimpleNamespace(hand_landmarks=[hand(0.25), hand(0.65)],
                             handedness=[[SimpleNamespace(category_name="Left", score=0.81)],
                                         [SimpleNamespace(category_name="Right", score=0.95)]])
    left = landmark_observation(sample, "left", 0.55, None, 4 / 3)
    assert left.hand == "left" and left.pinch and len(left.landmarks) == 21
    assert left.position == pytest.approx((0.25, 0.4))
    assert landmark_observation(sample, "any", 0.55, (0.25, 0.4), 4 / 3).hand == "left"
    assert landmark_observation(sample, "right", 0.55, None, 4 / 3).hand == "right"
    assert landmark_observation(sample, "left", 0.9, None, 4 / 3).status == Tracking.LOST
    mirrored = landmark_observation(sample, "right", 0.55, None, 4 / 3, mirrored=True)
    assert mirrored.hand == "right"
    assert mirrored.position == pytest.approx((0.25, 0.4))


def test_real_mediapipe_model_accepts_a_synthetic_blank_frame():
    path = Path("models/hand_landmarker.task")
    if not path.is_file():
        pytest.skip("Download the published model to enable this native smoke test")
    tracker = HandTracker(path, "any", 0.55)
    try:
        assert tracker.track(np.zeros((192, 256, 3), np.uint8), 1).status == Tracking.LOST
        assert tracker.track(np.zeros((192, 256, 3), np.uint8), 1).status == Tracking.LOST
    finally:
        tracker.close()


def test_native_hand_replay_when_official_test_photo_is_available():
    fixture = environ.get("VISIONSNAKE_HAND_TEST_IMAGE")
    path = Path("models/hand_landmarker.task")
    if not fixture or not path.is_file():
        pytest.skip("Requires the downloaded model and optional MediaPipe test photo")
    photo = cv2.imread(fixture)
    assert photo is not None
    canvas = cv2.resize(photo, (256, 256))
    pipeline = Pipeline(Settings(mode=Mode.HAND, handedness="right", model=path))
    commands = []
    try:
        for i in range(45):
            margin = 20 + 8 * min(15, max(0, i - 10))
            frame = cv2.copyMakeBorder(canvas, 40, 40, 150 - margin, margin + 35, cv2.BORDER_CONSTANT)
            result = pipeline.process(frame, 1 + i / 30, i)
            assert result.observation.tracked
            assert result.observation.hand == "right"
            assert len(result.observation.landmarks) == 21
            if result.gesture != Gesture.NEUTRAL:
                commands.append(result.gesture)
    finally:
        pipeline.close()
    assert commands == [Gesture.RIGHT]
