from time import monotonic, sleep

import cv2
import numpy as np
import pygame as pg

from visionsnake.__main__ import make_settings, parse
from visionsnake.camera import CameraWorker, SyntheticCapture
from visionsnake.config import Mode, Settings
from visionsnake.game import State
from visionsnake.pipeline import Pipeline
from visionsnake.signals import Tracking
from visionsnake.ui import Dashboard


class BrokenCamera:
    def __init__(self, available=True):
        self.available = available
        self.released = False

    def isOpened(self):
        return self.available

    def read(self):
        return False, None

    def release(self):
        self.released = True


def wait_until(check, timeout=3.0):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        result = check()
        if result:
            return result
        sleep(0.01)
    raise AssertionError("Timed out waiting for the camera worker")


def test_camera_start_and_read_failure_release_capture():
    for available in (False, True):
        source = BrokenCamera(available)
        worker = CameraWorker(Settings(max_fps=120), source=lambda _: source)
        try:
            assert worker.start()
            wait_until(lambda: worker.snapshot().state == "Unavailable")
            assert worker.snapshot().failure
            wait_until(lambda: source.released)
            assert worker.snapshot().latest is None
        finally:
            worker.close()


def test_missing_hand_model_keeps_camera_switchable(tmp_path):
    settings = Settings(mode=Mode.HAND, model=tmp_path / "absent.task", width=320, height=240)
    worker = CameraWorker(settings, source=SyntheticCapture)
    try:
        worker.start()
        wait_until(lambda: worker.snapshot().state == "Vision error")
        assert "model missing" in worker.snapshot().failure
        worker.configure(Settings(width=320, height=240))
        wait_until(lambda: worker.snapshot().state == "Live")
        assert worker.snapshot().latest.observation.status == Tracking.UNCALIBRATED
    finally:
        worker.close()


def test_camera_worker_calibrates_exact_mirrored_selection():
    def until_result(worker, status):
        result = worker.snapshot().latest
        return result if result and result.observation.status == status else None

    worker = CameraWorker(Settings(max_fps=60, width=320, height=240), source=SyntheticCapture)
    try:
        worker.start()
        frame = wait_until(lambda: until_result(worker, Tracking.UNCALIBRATED))
        worker.set_roi(frame.image, (0.48, 0.47, 0.04, 0.06))
        tracked = wait_until(lambda: until_result(worker, Tracking.TRACKED))
        assert tracked.calibration is not None
        assert tracked.sequence > frame.sequence
        hsv = cv2.cvtColor(frame.image, cv2.COLOR_BGR2HSV)
        assert np.count_nonzero(tracked.calibration.mask(hsv)) > 0
    finally:
        worker.close()


def test_play_baseline_tracks_the_synthetic_marker_without_calibration():
    _, args = parse(["play", "--mode", "A", "--demo"])
    settings = make_settings(args)
    source = SyntheticCapture(settings)
    pipeline = Pipeline(settings)
    try:
        ok, frame = source.read()
        assert ok
        result = pipeline.process(frame, monotonic(), 1)
        assert settings.mode == Mode.BASELINE
        assert result.observation.tracked
        assert result.calibration is None
    finally:
        pipeline.close()


def test_offscreen_dashboard_keyboard_pause_and_render(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    worker = CameraWorker(Settings(), source=SyntheticCapture)
    dashboard = Dashboard(worker, tmp_path / "score.txt", seed=41)
    try:
        dashboard.draw(monotonic())
        pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_RETURN))
        pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_UP))
        assert dashboard.events()
        dashboard.update(165, monotonic())
        assert dashboard.game.state == State.PLAYING
        assert dashboard.game.direction == (0, -1)
        pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_SPACE))
        pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_t))
        assert dashboard.events() and dashboard.game.state == State.PAUSED
        assert dashboard.theme == 1
        pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_0))
        pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_PLUS))
        assert dashboard.events()
        assert worker.settings.mode == Mode.BASELINE
        assert worker.settings.sensitivity == 1.0
        dashboard.draw(monotonic())
        pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_1))
        assert dashboard.events()
        assert worker.settings.mode == Mode.COLOR
    finally:
        worker.close()
        pg.quit()
