"""Counterbalanced-capable, seeded prompt scheduling for live collection."""

from dataclasses import dataclass, replace
from random import Random

from .recording import Recorder, Trial
from .signals import Gesture

LABELS = ("up", "down", "left", "right", "neutral")


@dataclass(frozen=True)
class TrialPlan:
    repeats: int = 5
    recovery_trials: int = 3
    seed: int = 2026
    preparation_s: float = 1.5
    window_s: float = 1.6
    recovery_window_s: float = 5.0

    def __post_init__(self) -> None:
        if self.repeats < 1 or not 0 <= self.recovery_trials:
            raise ValueError("Use at least one repetition and a nonnegative recovery count.")
        if not all(0.5 <= value <= 30 for value in
                   (self.preparation_s, self.window_s, self.recovery_window_s)):
            raise ValueError("Trial durations must be between 0.5 and 30 seconds.")

    def prompts(self) -> list[tuple[str, str]]:
        schedule = [("gesture", label) for label in LABELS for _ in range(self.repeats)]
        if self.recovery_trials:
            schedule.extend([("recovery", Gesture.NEUTRAL.value)] * self.recovery_trials)
        Random(self.seed).shuffle(schedule)
        return schedule


class TrialController:
    """Turn timed, displayed prompts into explicitly labeled observation windows."""

    def __init__(self, plan: TrialPlan, recorder: Recorder) -> None:
        self.plan = plan
        self.recorder = recorder
        self.prompts = plan.prompts()
        self.index = 0
        self.phase = "ready"
        self.deadline = float("inf")
        self.current: Trial | None = None

    def start(self, now: float) -> None:
        if self.phase == "ready":
            self.phase = "prepare"
            self.deadline = now + self.plan.preparation_s

    def advance(self, now: float) -> None:
        if now < self.deadline:
            return
        if self.phase == "prepare":
            self.phase = "cue"
            self.deadline = float("inf")
        elif self.phase == "active" and self.current:
            self.recorder.end_trial(self.current)
            self.current = None
            self.index += 1
            self.phase = "done" if self.index == len(self.prompts) else "prepare"
            self.deadline = now + self.plan.preparation_s

    def presented(self, now: float, calibration: str) -> None:
        """Mark cue onset immediately after the dashboard presents the frame."""
        if self.phase != "cue":
            return
        kind, label = self.prompts[self.index]
        length = self.plan.recovery_window_s if kind == "recovery" else self.plan.window_s
        self.current = Trial(self.index + 1, kind, label, now, now + length, calibration=calibration)
        self.deadline = self.current.end
        self.phase = "active"
        self.recorder.begin_trial(self.current)

    def mark_reveal(self, now: float) -> None:
        trial = self.current
        if trial and trial.kind == "recovery" and trial.reveal is None and trial.start <= now < trial.end:
            self.current = replace(trial, reveal=now)

    def interrupt(self, now: float) -> None:
        if self.current:
            self.recorder.end_trial(replace(self.current, end=min(now, self.current.end),
                                            complete=now >= self.current.end))
            self.current = None

    def message(self) -> tuple[str, str]:
        if self.phase == "ready":
            return "Ready to collect", "Track your target, then press Enter."
        if self.phase == "done":
            return "Session complete", "Press Esc to close and export the session."
        kind, label = self.prompts[self.index]
        if self.phase == "prepare":
            return "Get ready", "Center the target and hold it still."
        if kind == "recovery":
            if self.current and self.current.reveal is not None:
                return "Target revealed", "Keep it visible and still until the next prompt."
            return "Hide, then reveal", "Press F8 as soon as the target is visible again."
        if label == Gesture.NEUTRAL.value:
            return "Hold still", "Keep the target visible and stationary."
        return f"Move {label}", "Make one movement in the direction shown."
