# VisionSnake technical implementation report

## Research objective and design

VisionSnake investigates whether a low-cost camera can provide responsive, robust and accessible discrete controls for Snake. The comparisons measure how calibrated color, temporal motion estimation and hand landmarks affect command recognition and processing cost. A keyboard fallback, adjustable sensitivity, choice of handedness, pause, and a high-contrast theme are part of the interaction design. The software establishes an instrument and protocol for testing these questions. Accessibility and robustness remain empirical study outcomes.

The lineage and prior work are described in [Attribution](ATTRIBUTION.md) and the file-by-file [repository assessment](IMPLEMENTATION_PLAN.md). The 2024 submission and the 2026 extension are distinct stages. The latest pre-extension repository already provided integrated camera feedback and direct input.

## Baseline methodology

Mode A re-expresses the original single-thread `game-control-using-object-tracking.py` in an importable, side-effect-free adapter. Frames are mirrored and resized to 600 pixels wide. The adapter blurs with an 11 by 11 Gaussian kernel, uses HSV bounds (29, 86, 6) and (64, 255, 255), and applies two erosions and dilations. It retains the centroid of the largest contour when the enclosing radius exceeds 10 pixels. After its historical warm-up, it compares deque entries `[-10]` and `[1]`, uses a strict 50-pixel threshold with horizontal priority, and suppresses repeats of the last emitted key. An extra deque length guard and zero-moment guard prevent crashes under sparse detections. The in-process command replaces OS key injection, so benchmark latency characterizes the controller processing path. The integrated 2026 legacy arcade has different parameters and is outside configuration A. [Historical project source](https://github.com/husnain-nawaz/SNAKE-GAME-CONTROL-USING-COMPUTER-VISION/blob/37e23296c6b559ba6fb79204338e82285ec14730/game-control-using-object-tracking.py)

## Color calibration and tracking

Calibration samples HSV from a user-selected ROI on an exact frozen, mirrored image. Very dark and low-saturation pixels are rejected. A circular histogram locates the densest 19-bin neighborhood on the 180-bin hue axis. Given seed $h_0$, signed offsets use

$$
d(h,h_0) = ((h-h_0+90)\bmod 180)-90.
$$

Hue inliers lie within 15 bins of the seed and must cover at least 55% of the ROI. The center is the circularly wrapped median offset from the seed. The radius uses the 90th percentile of absolute circular deviation plus a margin and is clipped. Saturation and value limits use their 10th and 90th percentiles and fixed tolerance margins. The mask splits a wrapped interval into two legal OpenCV ranges.

A morphological opening removes small speckles. Contour candidates are screened by normalized area, solidity, extent and compactness $4\pi A/P^2$. A heuristic score combines shape, relative area consistency and distance from the last recent center. Its distance gate expands with elapsed time. Near-tied candidates are rejected. After the short association horizon expires, two consistent candidates are required for reacquisition. Commands use measured observations only. High-confidence contours update a bounded exponential brightness offset using the median in-mask value inside the selected contour. The calibrated hue and saturation bounds anchor the model.

## Hand landmarks and motion estimates

MediaPipe Tasks runs Hand Landmarker in VIDEO mode with monotonically increasing millisecond timestamps and configured detection, presence and tracking thresholds. The adapter receives 21 normalized 3D landmarks per hand, selects by handedness preference and spatial continuity, and averages five palm landmarks for a translation center. It corrects the handedness label after mirroring the input while retaining mirrored landmark coordinates for display and steering. Its displayed confidence is the selected hand's **handedness score**, which the API exposes. The color tracker's confidence is a heuristic on a different scale. Values are useful within a mode and are unsuitable for comparing probability calibration between modes. Optional pinch uses the thumb–index separation divided by palm span, measured in aspect-corrected image units. [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)

Position uses normalized image coordinates so motion does not directly scale with the selected capture resolution. The Kalman state is $[x,y,v_x,v_y]^T$. Between measurements, elapsed seconds $\Delta t$ determine the transition and acceleration-noise mapping.

$$
F = \begin{bmatrix} I_2 & \Delta t I_2 \\ 0 & I_2 \end{bmatrix},
\qquad G = \begin{bmatrix} \Delta t^2 I_2 / 2 \\ \Delta t I_2 \end{bmatrix},
\qquad Q = \sigma_a^2 GG^T,
\qquad H = [I_2\;0].
$$

Prediction uses $x^- = Fx$ and $P^- = FPF^T+Q$. Measurement noise scales inversely with bounded observation confidence. The update uses $K=P^-H^T(HP^-H^T+R)^{-1}$ and $x=x^-+K(z-Hx^-)$ with the Joseph covariance form. Mode B uses the original measured center and its timestamped two-sample derivative. B and C share association logic and recognition settings. [Kalman's 1960 paper](https://doi.org/10.1115/1.3662552)

Gesture recognition uses a 220 ms displacement window. Its threshold rises with stationary jitter and uncertainty and falls as sensitivity increases. A command requires sufficient displacement, velocity in the same direction, and a dominant axis. A candidate persists for at least 55 ms before it can fire. A subsequent command requires a neutral hold and a 250 ms minimum interval. A lost or stale observation resets the short-term motion context. Optional hand pinch holds for 720 ms before generating one pause event per hold. The game rejects reverse movement and accepts at most one perpendicular turn per tick.

## Software architecture

| Module | Responsibility |
| --- | --- |
| `config`, `signals` | Immutable settings, normalized observations and gestures |
| `preprocessing`, `color`, `hand` | Image preparation, adaptation and tracker observations |
| `motion`, `gestures`, `pipeline` | Temporal estimation, debouncing, baseline and mode composition |
| `camera` | Camera handle and worker lifecycle, off-thread tracking, newest preview and bounded commands |
| `game` | Fixed-step state machine, typed internal events, scoring |
| `ui` | Pygame display, controls, tracking overlays and collection cues |
| `trials`, `recording`, `analysis` | Prompt schedule, timestamps, CSV observation export, evaluation |

```mermaid
classDiagram
    class Dashboard
    class CameraWorker
    class Pipeline
    class Settings
    class ColorTracker
    class HandTracker
    class FixedHSVBaseline
    class GestureRecognizer
    class KalmanMotion
    class RawMotion
    class Game
    class GameEvent
    class TrialController
    class Recorder
    Dashboard --> CameraWorker
    Dashboard --> Game
    Dashboard --> TrialController
    CameraWorker o-- Pipeline
    Pipeline --> Settings
    Pipeline o-- ColorTracker
    Pipeline o-- HandTracker
    Pipeline o-- FixedHSVBaseline
    Pipeline o-- GestureRecognizer
    GestureRecognizer o-- KalmanMotion
    GestureRecognizer o-- RawMotion
    Game ..> GameEvent
    TrialController --> Recorder
    CameraWorker ..> Recorder
```

```mermaid
flowchart LR
    Source["Webcam or synthetic source"] --> Worker["Camera worker and capture timestamp"]
    Worker --> Prepare["Mirror and resize"]
    Prepare --> Track["Color contours or hand landmarks"]
    ROI["Frozen preview ROI"] --> Track
    Track --> Estimate["Normalized position and velocity"]
    Estimate --> Gesture["Confidence gate and timed decision"]
    Prepare --> Mailbox["Latest preview and bounded command events"]
    Track --> Mailbox
    Gesture --> Mailbox
    Keys["Pygame keyboard and controls"] --> Game["Fixed-step Snake"]
    Mailbox --> Display["Dashboard"]
    Mailbox --> Game
    Game --> Display
    Gesture --> Record["Frame CSV"]
    Cue["Displayed cue and reveal keypress"] --> Trial["Trial CSV"]
    Record --> Evaluate["Metrics, confusion and plots"]
    Trial --> Evaluate
```

The camera worker owns capture and model resources and never calls Pygame. Mode selection discards results from earlier configuration revisions. Previews are overwritten instead of accumulated. The UI drains a bounded command queue and drops stale commands after 250 ms. The deterministic engine consumes elapsed integer milliseconds and typed events. A fixed seed and identical events at tick boundaries give reproducible game state. The game stays playable with the keyboard during camera open, tracking loss and native inference.

## Limitations and verification

- The color method needs a sufficiently saturated target with stable hue and adequate image area. Auto exposure shifts, shadows, glare, and similarly colored clutter can cause rejection or misassociation.
- Both movement modes use normalized image displacement. The same physical movement projects differently with distance. The study records distance and should report those effects. Handedness selection and pinch reliability require real participants and camera validation.
- The markerless backend depends on a fixed pretrained MediaPipe model. Its performance varies with viewpoint, hands, occlusion and the device. The preview contains no face- or hand-based identity recognition.
- Acquisition timestamps are host times after frame delivery. Operating system and camera buffering can affect response. Processing latency excludes buffering, camera exposure and display scanout. Trial and reveal timing are limited by display scheduling and manual annotation.
- The baseline's effective motion window depends on sample rate, target visibility and historical deque indexing. Recovery comparison uses tracking observations and a human-annotated reveal time. The harness reports censored and invalid recoveries separately.
- Accuracy and FPS comparisons are descriptive. Stronger claims require controlled observations, sufficient participants, and analysis that accounts for repeated measurements.

See the [experiment protocol](EXPERIMENT_PROTOCOL.md) for conditions, trial definitions, reporting and source provenance. No participant webcam observations were collected in development. The synthetic checks, legacy replay and native model smoke test are software verification. No research accuracy, latency or robustness figures can be reported from them.

### Recorded development checks

| Check | Observed result |
| --- | --- |
| Windows x64, CPython 3.12.10, pinned development dependencies | `pip check` reported no broken requirements. |
| Pytest with the model and optional official test photo | 32 passed. The native image replay returned 21 landmarks and one Right command under right-hand filtering. |
| Camera-free application launch | The offscreen keyboard and fixed-green demo launches exited successfully after rendering. The dashboard and frozen calibration preview were visually inspected. |
| Prompt-to-report integration | An offscreen synthetic session completed five labeled windows and exported CSV summaries. The sources remained marked synthetic and the run generated no figures. |
| Historical replay with Python 3.6.6 and OpenCV 3.4.3 | Both historical controllers issued one command in each separately replayed cardinal direction and no stationary command. The historical single-thread script reproduced its sparse-detection index error. The instrumented adapter guards the deque. |

### Manual webcam demonstration

1. Select the intended camera and Windows backend. Check mirrored preview, permissions, reconnect, and responsive keyboard controls while switching modes.
2. Calibrate at least two saturated colors, including red if practical. Move in all four directions, stop neutrally, obstruct the target, and check loss and reacquisition in both plain and cluttered scenes.
3. In Mode D, verify both hands, directional swipes, switching hand preference, pinch-release behavior, and loss/return. Confirm that the overlay stays aligned while resizing.
4. Run the full A–D protocol with measured lighting/distance/background conditions and actual users. Check synchronization and recovery annotations before using exported metrics or graphs in a report.
