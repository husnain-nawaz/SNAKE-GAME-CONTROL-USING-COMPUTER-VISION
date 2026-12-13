"""Summarize actual labeled observations and generate experimental figures."""

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import chain, pairwise
from pathlib import Path
from statistics import mean

import numpy as np

from .config import Mode
from .recording import SCHEMA
from .trials import LABELS

PREDICTIONS = (*LABELS, "pause")
NEUTRAL = "neutral"


@dataclass
class Counts:
    confusion: dict = field(default_factory=lambda: {(a, b): 0 for a in LABELS for b in PREDICTIONS})
    latency: list[float] = field(default_factory=list)
    recovery: list[float] = field(default_factory=list)
    false: int = 0
    missed: int = 0
    invalid_gestures: int = 0
    invalid_recovery: int = 0
    unrecovered: int = 0
    recovered: int = 0
    intervals: int = 0
    elapsed: float = 0.0
    neutral_seconds: float = 0.0
    false_neutral: int = 0

    def add_trial(self, trial: dict, rows: list[dict]) -> None:
        start, end = float(trial["start_s"]), float(trial["end_s"])
        times = [float(frame["elapsed_s"]) for frame in rows]
        coverage = times[-1] - times[0] if len(times) > 1 else 0
        has_gap = any(b - a > 0.45 for a, b in pairwise(times))
        if trial["completion"] != "complete" or len(times) < 3 or coverage < 0.70 * (end - start) or has_gap:
            if trial["kind"] == "gesture":
                self.invalid_gestures += 1
            else:
                self.invalid_recovery += 1
            return
        if trial["kind"] == "recovery":
            self._recovery(trial, rows, times)
            return
        expected = trial["expected_gesture"]
        events = [frame["detected_gesture"] for frame in rows if frame["detected_gesture"] != NEUTRAL]
        first = events[0] if events else NEUTRAL
        self.confusion[expected, first] += 1
        matched = expected != NEUTRAL and expected in events
        self.missed += int(expected != NEUTRAL and not matched)
        self.false += len(events) - int(matched)
        if expected == NEUTRAL:
            self.neutral_seconds += end - start
            self.false_neutral += len(events)
        self.latency.extend(float(frame["processing_ms"]) for frame in rows)
        self.intervals += len(times) - 1
        self.elapsed += coverage

    def _recovery(self, trial: dict, rows: list[dict], times: list[float]) -> None:
        reveal = float(trial["reveal_s"]) if trial["reveal_s"] else None
        if reveal is None or not times[0] < reveal < times[-1]:
            self.invalid_recovery += 1
            return
        before = [frame["tracking_status"] for frame, at in zip(rows, times) if at < reveal]
        if before[0] != "tracked" or before[-1] not in ("lost", "acquiring") or "lost" not in before:
            self.invalid_recovery += 1
            return
        for frame, at in zip(rows, times):
            if at >= reveal and frame["tracking_status"] == "tracked":
                self.recovery.append((at - reveal) * 1000)
                self.recovered += 1
                return
        self.unrecovered += 1

    def by_label(self, label: str) -> tuple[int, float, float, float]:
        tp = self.confusion[label, label]
        support = sum(self.confusion[label, detected] for detected in PREDICTIONS)
        predicted = sum(self.confusion[expected, label] for expected in LABELS)
        precision, recall = tp / predicted if predicted else 0, tp / support if support else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        return support, precision, recall, f1

    def summary(self) -> dict:
        valid = sum(self.confusion.values())
        stats = [self.by_label(label) for label in LABELS]
        return dict(
            trials=valid, invalid_gestures=self.invalid_gestures,
            accuracy=sum(self.confusion[label, label] for label in LABELS) / valid if valid else "",
            macro_precision=mean(row[1] for row in stats) if valid else "",
            macro_recall=mean(row[2] for row in stats) if valid else "",
            macro_f1=mean(row[3] for row in stats) if valid else "",
            false_events=self.false, missed_gestures=self.missed, neutral_false_events=self.false_neutral,
            neutral_seconds=self.neutral_seconds,
            false_per_neutral_minute=60 * self.false_neutral / self.neutral_seconds if self.neutral_seconds else "",
            latency_mean_ms=mean(self.latency) if self.latency else "",
            latency_p95_ms=float(np.percentile(self.latency, 95)) if self.latency else "",
            processed_fps=self.intervals / self.elapsed if self.elapsed else "",
            recovery_mean_ms=mean(self.recovery) if self.recovery else "",
            recovery_p95_ms=float(np.percentile(self.recovery, 95)) if self.recovery else "",
            recovered=self.recovered, unrecovered=self.unrecovered, invalid_recovery=self.invalid_recovery)


def read_session(directory: Path) -> tuple[dict, list[dict], list[dict]]:
    manifest = json.loads((directory / "session.json").read_text(encoding="utf-8"))
    if manifest["schema"] != SCHEMA:
        raise ValueError(f"Unsupported schema in {directory}")
    with (directory / "frames.csv").open(newline="", encoding="utf-8") as frames:
        rows = list(csv.DictReader(frames))
    with (directory / "trials.csv").open(newline="", encoding="utf-8") as trials:
        windows = list(csv.DictReader(trials))
    session_id = manifest["session_id"]
    if any(row["session_id"] != session_id for row in chain(rows, windows)):
        raise ValueError(f"Session IDs do not match in {directory}")
    if any(row["source"] != manifest["source"] or row["mode"] != manifest["settings"]["mode"]
           for row in rows):
        raise ValueError(f"Frame provenance does not match in {directory}")
    sequence = [int(row["sequence"]) for row in rows]
    if any(a >= b for a, b in zip(sequence, sequence[1:])):
        raise ValueError(f"Frame sequence is duplicated or out of order in {directory}")
    return manifest, rows, windows


def write_table(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze(root: Path, output: Path, *, allow_synthetic: bool = False, plots: bool = True) -> dict:
    """Pool by mode and conditions. Synthetic fixtures never generate plots."""
    groups: dict[tuple, Counts] = defaultdict(Counts)
    sessions = set()
    directories = [root] if (root / "session.json").exists() else sorted(p.parent for p in root.glob("*/session.json"))
    for directory in directories:
        manifest, frames, trials = read_session(directory)
        source = manifest["source"]
        if source != "webcam" and (source != "synthetic" or not allow_synthetic):
            continue
        session = manifest["session_id"]
        if session in sessions:
            raise ValueError(f"Repeated session ID {session}")
        sessions.add(session)
        mode = Mode(manifest["settings"]["mode"]).value
        condition = manifest["conditions"]
        label = (condition["lighting"], condition["distance_cm"], condition["background"])
        # The ledger is authoritative if vision completed a frame after a cue closed.
        cursor = 0
        for trial in sorted(trials, key=lambda row: float(row["start_s"])):
            start, end = float(trial["start_s"]), float(trial["end_s"])
            while cursor < len(frames) and float(frames[cursor]["elapsed_s"]) < start:
                cursor += 1
            start_index = cursor
            while cursor < len(frames) and float(frames[cursor]["elapsed_s"]) < end:
                cursor += 1
            window = frames[start_index:cursor]
            for scope, labels in (("overall", ("", "", "")), ("condition", label)):
                groups[(source, mode, scope, *labels)].add_trial(trial, window)
    if not groups:
        raise ValueError("No completed or interrupted trial windows were found for the selected source.")
    output.mkdir(parents=True, exist_ok=True)
    metrics, confusion, classes = [], [], []
    keys = ["source", "mode", "scope", "lighting", "distance_cm", "background"]
    for group, counts in sorted(groups.items()):
        dimensions = dict(zip(keys, group))
        metrics.append({**dimensions, **counts.summary()})
        for (actual, detected), count in counts.confusion.items():
            confusion.append(dict(**dimensions, expected=actual, predicted=detected, count=count))
        for label in LABELS:
            support, precision, recall, f1 = counts.by_label(label)
            classes.append(dict(**dimensions, label=label, support=support, precision=precision,
                                recall=recall, f1=f1))
    write_table(output / "metrics.csv", list(metrics[0]), metrics)
    write_table(output / "confusion.csv", list(confusion[0]), confusion)
    write_table(output / "per_class.csv", list(classes[0]), classes)
    actual = {group[1]: counts for group, counts in groups.items()
              if group[0] == "webcam" and group[2] == "overall" and sum(counts.confusion.values())}
    if plots and actual:
        plot_comparison(actual, output)
    return groups


def plot_comparison(groups: dict[str, Counts], output: Path) -> None:
    """Write standalone publication-readable PNGs for real labeled observations."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    names = sorted(groups)
    records = [groups[mode].summary() for mode in names]
    figure = Figure(figsize=(11, 6), layout="constrained")
    FigureCanvasAgg(figure)
    for axes, title, series, scale in zip(
            figure.subplots(2, 2).flat,
            ("First-command accuracy (%)", "Macro F1 (%)", "Processing latency, p95 (ms)", "Processed frames / s"),
            ("accuracy", "macro_f1", "latency_p95_ms", "processed_fps"), (100, 100, 1, 1)):
        axes.bar(names, [float(row[series]) * scale for row in records], color="#156a98")
        axes.set_title(title)
        axes.set_xlabel("Configuration")
        axes.grid(axis="y", alpha=0.2)
        if scale == 100:
            axes.set_ylim(0, 100)
    figure.suptitle("VisionSnake webcam trials | pooled across conditions")
    figure.savefig(output / "comparison.png", dpi=160)

    figure = Figure(figsize=(4.2 * len(names), 4.4), layout="constrained")
    FigureCanvasAgg(figure)
    for mode, axes in zip(names, figure.subplots(1, len(names), squeeze=False)[0]):
        matrix = [[groups[mode].confusion[label, predicted] for predicted in PREDICTIONS] for label in LABELS]
        axes.imshow(matrix, cmap="Blues")
        peak = max(max(row) for row in matrix)
        for y, row in enumerate(matrix):
            for x, count in enumerate(row):
                axes.text(x, y, str(count), ha="center", va="center",
                          color="white" if count > peak / 2 else "black")
        axes.set_xticks(range(len(PREDICTIONS)), PREDICTIONS, rotation=40)
        axes.set_yticks(range(len(LABELS)), LABELS)
        axes.set(title=f"Mode {mode}", xlabel="First detected command", ylabel="Expected gesture")
    figure.savefig(output / "confusion.png", dpi=160)
