"""Replay synthetic marker motion through the existing controllers without a GUI."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import runpy
import sys
import threading
import time
import types
from unittest.mock import patch

import cv2
import numpy as np


CONTROLLERS = {
    "single": "game-control-using-object-tracking.py",
    "threaded": "game-control-using-object-tracking-multithreaded.py",
}


def marker_frames(centers):
    for center in centers:
        frame = np.zeros((450, 600, 3), dtype=np.uint8)
        if center is not None:
            x, y = center
            # The existing controller mirrors the incoming frame.
            cv2.circle(frame, (599 - x, y), 18, (0, 255, 0), -1)
        yield frame


def replay(script, centers):
    frames = iter(marker_frames(centers))
    events = []
    worker = []
    frame_number = 1

    class ReplayCapture:
        def read(self):
            return True, next(frames)

        def release(self):
            pass

    class ScheduledReader:
        def __init__(self, target, args):
            worker.append(target.__self__)

        def start(self):
            pass

    def wait_key(_delay):
        nonlocal frame_number
        if frame_number == len(centers):
            return ord("q")
        frame_number += 1
        if worker:
            capture = worker[0]
            capture.ret, capture.frame = capture.stream.read()
        return -1

    keys = types.ModuleType("pyautogui")
    keys.size = lambda: (600, 450)
    keys.click = lambda *_: None
    keys.press = lambda key: events.append((frame_number, key))

    with ExitStack() as stack:
        stack.enter_context(patch.dict(sys.modules, {"pyautogui": keys}))
        stack.enter_context(patch.object(cv2, "VideoCapture", lambda _: ReplayCapture()))
        stack.enter_context(patch.object(cv2, "imshow", lambda *_: None))
        stack.enter_context(patch.object(cv2, "waitKey", wait_key))
        stack.enter_context(patch.object(cv2, "destroyAllWindows", lambda: None))
        stack.enter_context(patch.object(time, "sleep", lambda _: None))
        stack.enter_context(patch.object(threading, "Thread", ScheduledReader))
        try:
            runpy.run_path(str(script))
        except IndexError as error:
            if str(error) != "deque index out of range":
                raise
            return "IndexError on frame {}".format(frame_number)

    return ", ".join("{} on frame {}".format(key, frame) for frame, key in events) or "no key"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--variant", choices=("local", "upstream"), default="local")
    args = parser.parse_args()
    print("Python {} | OpenCV {} | NumPy {}".format(
        sys.version.split()[0], cv2.__version__, np.__version__
    ))

    cases = []
    for direction, (dx, dy) in (("right", (8, 0)), ("left", (-8, 0)),
                                ("up", (0, -8)), ("down", (0, 8))):
        centers = [(250 + dx * i, 215 + dy * i) for i in range(24)]
        cases.append((direction, centers, "{} on frame 18".format(direction)))
    cases.append(("stationary", [(250, 215)] * 24, "no key"))

    for controller, name in CONTROLLERS.items():
        script = args.source / name
        for label, centers, expected in cases:
            actual = replay(script, centers)
            assert actual == expected, (controller, label, expected, actual)
            print("{} | {} | {}".format(controller, label, actual))

        sparse = [None] * 12 + [(210, 215), (290, 215)]
        expected = "no key" if controller == "threaded" and args.variant == "local" else "IndexError on frame 14"
        actual = replay(script, sparse)
        assert actual == expected, (controller, "sparse detections", expected, actual)
        print("{} | sparse detections | {}".format(controller, actual))


if __name__ == "__main__":
    main()
