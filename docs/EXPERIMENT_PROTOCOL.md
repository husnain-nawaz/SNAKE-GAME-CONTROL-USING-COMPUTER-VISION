# VisionSnake experimental protocol

Compare first-command recognition, event errors, runtime and recovery across four configurations.

| ID | Pipeline |
| --- | --- |
| A | Historical fixed green HSV, contour and frame-count displacement rule |
| B | Adaptive color and unfiltered normalized center with two-sample velocity |
| C | Adaptive color and timestamp-aware Kalman filter |
| D | MediaPipe palm landmarks and the same downstream filtered gesture recognizer as C |

B and C keep camera settings, color segmentation, target selection, decision thresholds and cue protocol matched. The position/velocity estimator is the ablation. A and D compare complete pipelines. Use the same green marker across A–C for a fair comparison. Evaluate other marker colors in a separate B/C session and identify the marker in the notes. Use one hand to move the marker and the same hand for D when possible. Pinch is disabled in collection so the common classes are four directions and neutral.

## Collection design

1. Record a pseudonymous participant ID, camera/device settings, handedness, room setup, and, if available, illuminance near the target and how it was measured. Follow your institution's consent and data-handling requirements for participant research.
2. Measure distance from the camera lens to the interaction plane. Predefine levels such as near and far and record the measured centimeters. Define lighting levels and background clutter operationally. A minimal pilot can hold two factors constant while changing the third. A crossed design measures interactions.
3. Keep camera, resolution, requested frame rate, sensitivity, operating system, monitor and experiment instructions fixed for a comparison. Record significant background objects, light source, exposure behavior, object color and approximate size in `--notes`. Run explicit left- and right-hand blocks for accessibility evaluation.
4. Practice with separate runs. Select sample size and number of repeats before analysis. Counterbalance A–D within each participant and condition, for example A–B–D–C, B–C–A–D, C–D–B–A, D–A–C–B across successive participants. Use a fixed seed and the same trial counts across configurations in each block. Document planned exclusions and repeat failed blocks under the same conditions.
5. Run one recorded session per participant, configuration and environment. For B/C, calibrate on the object under the tested condition before starting. Use the same ROI practice in matched sessions. To test illumination changes after calibration, define and label that procedure separately and state when the change occurs.
6. Confirm live tracking and press Enter. During **Get ready**, hold the target still near the center. Move once at the cue in mirrored screen coordinates. Aim for a distinct, approximately horizontal or vertical move across 15–25% of the visible frame and then stop. For a neutral cue, remain still. Return to center at the next preparation cue. Do not steer with the keyboard during a trial.
7. For recovery, remain visible briefly at cue onset, fully hide the object or hand until the tracker reports loss, then reveal it. An observer presses **F8** when it is physically visible again. Hold it still through the rest of the window. A human keypress is an approximation of the physical reveal boundary. Use the same observer/procedure for all configurations.
8. Let the session finish and press Esc. An early exit saves finished trials plus any interrupted active trial. Review logs for incomplete trials, device failures, deviations, and recovery trials with no usable annotation. Repeat the block if the collection was interrupted. Keep the original logs for auditing.

Example command in an activated Windows environment. Run the same command with `--mode A`, `B`, `C` and `D` in the chosen order.

```powershell
python -m visionsnake collect --mode C --participant p01 --lighting normal --distance-cm 60 --background plain --seed 2026 --repeats 5 --recovery-trials 3 --notes "camera model and setup"
python -m visionsnake analyze runs --output reports
```

## Observation files and privacy

Each session directory is named by a UUID and contains `session.json`, `frames.csv` and `trials.csv`.

- `session.json` records schema, UTC start, source, experimental settings, condition labels, prompt seed/timing, versions, platform, and the model SHA-256 when relevant.
- `frames.csv` records timestamps, capture sequence, available trial labels, emitted event or neutral, mode, confidence, tracking status, processing latency, rolling FPS, calibration, light offset, actual capture and processed dimensions, and environmental labels. Nothing from the webcam is written as a picture, raw landmark recording or video.
- `trials.csv` records expected gestures, timed cue windows, annotated reveals, completion status and a calibration snapshot when available. Camera and cues share the host monotonic clock. The ledger can recover authoritative labels for responses whose processing overlapped the closing boundary. UTC timestamps map the monotonic clock to wall time at session start.
- `metrics.csv`, `confusion.csv`, `per_class.csv` and, with real trial data, PNG figures are written by analysis. Overall rows pool trials and condition rows group lighting, distance and background jointly. Analyze separately by participant as needed, for example passing one session directory to the analysis command, or join on the session manifest to perform a participant-level analysis.
- The CLI collection command takes actual camera input. Tests label fixtures `synthetic`. Default analysis skips them. With `--allow-synthetic` their CSV rows retain the source label, and their observations are excluded from every plot.

VisionSnake writes only derived observations. MediaPipe performs hand inference locally and its SDK can send performance and usage metrics. Record network conditions consistently for a comparison and include the SDK's metrics behavior in participant information. [MediaPipe Tasks privacy notice](https://github.com/google-ai-edge/mediapipe#privacy-notice)

## Metric definitions

| Metric | Operational definition |
| --- | --- |
| Accuracy and confusion | One prediction per gesture/neutral cue. The first emitted command in the active window is the prediction, or neutral when there is no command. A visible failure within a window with sufficient camera coverage counts under this rule. |
| Precision, recall, F1 | Per expected class, from the first-command confusion matrix. Pooled macro scores average the five expected classes. Undefined per-class ratios use zero, so check support before interpreting sparse conditions. |
| False events | Commands in excess of one matching command per directional window, plus every command in a neutral cue. A wrong command preceding a later correct command is both a false event and a wrong first prediction. The neutral false events per minute rate uses total labeled neutral window time. |
| Missed gestures | Directional trials without any matching command in their active window. |
| Invalid trial | Interrupted, fewer than three processed frames, below 70% time-span coverage, or an internal frame gap above 450 ms. Invalid trials are counted separately. |
| Latency | Host monotonic duration of mirroring/resizing, tracking and gesture processing for valid gesture windows. Mean and p95 are pooled across those frames. Capture, scheduling, CSV writing and display scanout lie outside the measurement. |
| FPS | Sum of observed inter-frame intervals divided by the sum of their durations in valid gesture windows. The dashboard separately reports render FPS. |
| Recovery | Delay from F8 to the first subsequent frame marked tracked after a trial that began tracked, recorded loss, and had a lost or acquiring frame immediately before the reveal. Unrecovered trials within the observed window are reported separately, so compare recovery counts alongside recovered-only mean and p95. |

Report per-mode sample counts and condition labels with derived figures. Avoid treating repeated trials from one participant as independent people. Any inferential tests or confidence intervals should account for participant and block. Complete a study with actual participants and conditions before interpreting performance differences.
