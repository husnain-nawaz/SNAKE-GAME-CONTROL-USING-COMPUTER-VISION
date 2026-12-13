import csv
import json

import numpy as np
import pytest

from visionsnake.analysis import Counts, analyze
from visionsnake.config import Mode, Settings
from visionsnake.pipeline import Result
from visionsnake.recording import Conditions, Recorder, Trial
from visionsnake.signals import Gesture, Observation, Tracking
from visionsnake.trials import LABELS, TrialController, TrialPlan


def fake_result(sequence, at, gesture=Gesture.NEUTRAL):
    return Result(sequence, at, np.zeros((12, 20, 3), np.uint8), Observation(
        Tracking.TRACKED, (0.5, 0.5), 0.8), gesture, 5.0 + sequence, 20, None, 0)


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_trials_balanced_seeded_and_capture_prompts(tmp_path):
    plan = TrialPlan(2, 1, 42)
    assert plan.prompts() == TrialPlan(2, 1, 42).prompts()
    assert all(plan.prompts().count(("gesture", label)) == 2 for label in LABELS)
    recorder = Recorder(tmp_path, Settings(), Conditions("p01", "dim", 70.0, "cluttered"),
                        "synthetic", {}, origin=10)
    controller = TrialController(plan, recorder)
    try:
        controller.start(10)
        controller.advance(12)
        assert controller.phase == "cue"
        controller.presented(12.1, "{}")
        assert controller.phase == "active"
        controller.interrupt(12.6)
    finally:
        recorder.close()
    trial, = rows(recorder.directory / "trials.csv")
    assert float(trial["start_s"]) == pytest.approx(2.1)
    assert trial["completion"] == "interrupted"


def test_csv_provenance_and_analysis_of_explicit_synthetic_fixture(tmp_path):
    recorder = Recorder(tmp_path / "runs", Settings(mode=Mode.COLOR_RAW),
                        Conditions("p01", "normal", 60.0, "plain"), "synthetic", {}, origin=100)
    try:
        for identifier, gesture in enumerate((Gesture.UP, Gesture.NEUTRAL, Gesture.LEFT), 1):
            start = 100 + 2 * identifier
            expected = ("up", "neutral", "down")[identifier - 1]
            trial = Trial(identifier, "gesture", expected, start, start + 1)
            recorder.begin_trial(trial)
            for i in range(10):
                recorder.record_frame(fake_result(10 * identifier + i, start + 0.05 + i * 0.1,
                                                  gesture if i == 4 else Gesture.NEUTRAL))
            recorder.end_trial(trial)
    finally:
        recorder.close()
    manifest = json.loads((recorder.directory / "session.json").read_text())
    assert manifest["settings"]["mode"] == "B"
    assert manifest["source"] == "synthetic"
    frames = rows(recorder.directory / "frames.csv")
    assert frames[4]["expected_gesture"] == frames[4]["detected_gesture"] == "up"
    assert frames[4]["session_id"] == manifest["session_id"]
    assert frames[4]["lighting"] == "normal" and frames[4]["timestamp_utc"].endswith("+00:00")
    assert float(frames[4]["confidence"]) == 0.8
    assert set(path.suffix for path in recorder.directory.iterdir()) == {".json", ".csv"}
    with pytest.raises(ValueError, match="No completed"):
        analyze(tmp_path / "runs", tmp_path / "report")
    totals = analyze(tmp_path / "runs", tmp_path / "report", allow_synthetic=True)
    overall = totals["synthetic", "B", "overall", "", "", ""]
    assert overall.summary()["accuracy"] == pytest.approx(2 / 3)
    assert overall.summary()["processed_fps"] == pytest.approx(10)
    assert overall.false == overall.missed == 1
    assert overall.confusion["down", "left"] == 1
    assert not list((tmp_path / "report").glob("*.png"))


def test_first_response_extras_and_recovery_censoring():
    counts = Counts()
    gesture_trial = {"kind": "gesture", "expected_gesture": "up", "completion": "complete",
                     "start_s": "0", "end_s": "1"}
    makes = ["neutral", "left", "up", "up", "neutral", "neutral"]
    frames = [dict(elapsed_s=0.05 + i * 0.17, processing_ms=10, detected_gesture=gesture)
              for i, gesture in enumerate(makes)]
    counts.add_trial(gesture_trial, frames)
    assert counts.confusion["up", "left"] == 1
    assert counts.false == 2 and counts.missed == 0
    assert counts.summary()["latency_p95_ms"] == 10

    trial = {"kind": "recovery", "expected_gesture": "neutral", "completion": "complete",
             "start_s": 0, "end_s": 1, "reveal_s": "0.5"}
    frames = [dict(elapsed_s=round(0.05 + i * 0.1, 2), tracking_status="tracked" if i < 2 or i > 6 else "lost")
              for i in range(10)]
    counts.add_trial(trial, frames)
    assert counts.recovery == [250]
    for obs in frames[6:]:
        obs["tracking_status"] = "lost"
    counts.add_trial(trial, frames)
    assert counts.recovered == counts.unrecovered == 1
    trial["reveal_s"] = ""
    counts.add_trial(trial, frames)
    assert counts.invalid_recovery == 1


def test_incomplete_camera_coverage_not_counted_as_a_recognition_error():
    counts = Counts()
    trial = {"kind": "gesture", "completion": "complete", "start_s": "0", "end_s": "1"}
    counts.add_trial(trial, [{"elapsed_s": 0.1}, {"elapsed_s": 0.2}, {"elapsed_s": 0.3}])
    assert counts.invalid_gestures == 1
    assert counts.summary()["accuracy"] == ""
