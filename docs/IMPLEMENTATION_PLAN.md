# Repository assessment and implementation plan

Prepared before implementation for the 2026 VisionSnake research extension.

## Assessment

| Existing file | Role and limitations |
| --- | --- |
| `object-detection.py` | Fixed green HSV mask, morphology, largest contour and trail. Assumes a valid camera frame and a nonzero contour moment. |
| `object-tracking-direction-detection.py` | Adds deque-based direction estimation. Delays decisions by frame count and can index a sparse deque after loss. Uses a 100-pixel threshold. |
| `game-control-using-object-tracking.py` | Changes the threshold to 50 pixels and sends focus-dependent PyAutoGUI keys. A missing target leaves old history and may leave a stale direction. |
| `game-control-using-object-tracking-multithreaded.py` | Reads frames in another thread and guards the deque index. Has no capture sequence, can sample the same frame repeatedly, and stops the reader without joining or explicitly releasing capture. |
| `SnakeGame.py` | Keyboard-driven Pygame Snake derived from SnakeFun. Game state and rendering share one loop. Food placement can overlap the snake. |
| `settingsSnakeFun.py` | Legacy audio, grid, keys and speed settings. Initializes Pygame and loads assets on import. |
| `arcade_camera.py` | Later fixed-green tracker with capture worker, normalized center coordinates, and a 450 ms displacement window. Still uses a fixed green range and has no calibration, confidence, or landmark mode. |
| `SnakeArcade.py` | Later integrated dashboard with direct gesture input and keyboard fallback. The game class lives in the UI module and there is no experimental workflow. |

The Windows batch launcher assumes the adjacent Python 3.6 installation. The dependency file pins 2018 releases and includes `imutils` for resizing and PyAutoGUI for key injection. The new package uses OpenCV directly, dispatches internal events, and keeps the historical scripts and MIT notice intact. Local ignored `FYP-Follow-Up` Python files contain a separate marker-only game, a fixed-HSV tracker, and a Windows/PyAutoGUI bridge. `Thesis/verify_controller.py` is a synthetic legacy replay harness. These local materials are outside the new application.

## Implementation phases and checks

1. Create typed observations, fixed-step game events and configuration. Verify seed repeatability, collision rules, scoring, and keyboard-only operation.
2. Build mirrored preprocessing, ROI calibration, adaptive contour tracking, MediaPipe Tasks hand tracking, and a timestamp-aware gesture pipeline. Verify circular hue, moving synthetic targets, missing frames, confidence gating, and recovery before integrating the camera.
3. Integrate an off-thread camera/vision loop with bounded command delivery and a Pygame dashboard for gameplay, calibration and accessibility controls. Verify camera failure and offscreen UI behavior.
4. Add a source-labeled CSV schema, a balanced prompted trial runner, and metrics/plots for A–D. Verify counts and reporting with test fixtures and reserve real observations for physical webcam trials.
5. Document installation, source lineage, formulas, architecture, experimental protocol, actual verification and manual checks. Maintain forward-only history wherever the original checkout is available.
