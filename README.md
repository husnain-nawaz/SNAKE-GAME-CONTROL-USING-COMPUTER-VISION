# VisionSnake — Adaptive Computer Vision Gaming System

VisionSnake is a 2026 Python research extension of a 2024 undergraduate webcam-controlled Snake project. It supports a calibrated colored marker, markerless hand landmarks, and keyboard play. Its benchmark compares the historical fixed-HSV method with two adaptive-color configurations and a MediaPipe hand configuration.

## Run on Windows

Install [64-bit Python 3.12](https://www.python.org/downloads/windows/) and open PowerShell in this directory. For a fresh checkout:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m visionsnake play
```

Use `python -m visionsnake play` in an activated environment. In the development workspace prepared for this extension, the portable Python executable is `.\.venv\python.exe`.

| Launch option | Use |
| --- | --- |
| `play` | Start in adaptive-color mode with the webcam on |
| `play --mode A` | Play with the historical fixed-green tracking rule in the current dashboard |
| `play --keyboard` | Start with the camera off |
| `play --demo` | Use a synthetic moving marker, without a camera |
| `play --mode D --hand left` | Start with the left hand selected |
| `play --camera-index 1 --backend dshow` | Select an alternate Windows device/backend |

### Set up markerless hand tracking

The official [Google Hand Landmarker model](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) is a separate download. Run these commands from the project directory once.

```powershell
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -UseBasicParsing -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "models/hand_landmarker.task"
(Get-FileHash -Algorithm SHA256 "models/hand_landmarker.task").Hash
```

The Float16 v1 file should give `FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1`. Use `--model path\to\hand_landmarker.task` for a different location.

### Play and calibrate

1. In color mode, hold a saturated, mostly solid object in view and press **K** or click **Calibrate color**. Drag a small box fully inside its surface in the frozen preview. To sample using the keyboard, center the object before pressing **K**, then press **Enter** to use the center rectangle.
2. In hand mode, show an open palm and use **H** to cycle either, left and right hand selection. Use one hand at a time for consistent tracking. Use **P** to enable the optional pause gesture. Hold a thumb–index pinch for about three-quarters of a second, then release, to pause or resume.
3. Press **Enter** to play. Steer with the arrows, WASD, or a short cardinal movement followed by a still hold. Increase sensitivity with **+** for smaller movements or lower it with **−** if incidental motion is recognized.

| Key | Action |
| --- | --- |
| Enter | Play or resume |
| Space / R / F | Pause or resume / restart / cycle difficulty |
| 0 / 1 / 2 | Fixed green baseline / adaptive color / markerless hand |
| C / K | Toggle or retry camera / calibrate color |
| H / P | Cycle hand selection / enable or disable pinch pause |
| T / Esc | Switch to high contrast / cancel calibration or quit |

The dashboard shows tracking state, latest gesture, confidence, vision FPS, render FPS and processing latency. Color calibration applies for the current application session. The local high score is saved in `.visionsnake/high_score.txt`.

Mode A uses a green object and fixed HSV limits. It uses the current dashboard and game engine, with keyboard fallback. The game's 2026 launcher shares the same credited baseline implementation as the benchmark. Add `--demo` to test it with a synthetic green marker.

## Benchmark and test

Follow the [experiment protocol](docs/EXPERIMENT_PROTOCOL.md) for comparable conditions and cue timing. The collector writes one session directory containing a manifest and CSV files of frame-level and trial-level observations.

```powershell
python -m visionsnake collect --mode C --participant p01 --lighting normal --distance-cm 60 --background plain
python -m visionsnake analyze runs --output reports
```

Install `requirements-dev.txt` in the same environment and run `python -m pytest -q`. A camera is unnecessary. The native MediaPipe smoke test runs when the model file is present. To also replay a published hand test photo, download the fixture and set the environment variable before running pytest.

```powershell
$env:VISIONSNAKE_HAND_TEST_IMAGE = Join-Path $env:TEMP "visionsnake-mediapipe-test-thumb_up.jpg"
Invoke-WebRequest -UseBasicParsing -Uri "https://storage.googleapis.com/mediapipe-assets/thumb_up.jpg" -OutFile $env:VISIONSNAKE_HAND_TEST_IMAGE
python -m pytest -q
```

Real webcam trials are still required to report gesture accuracy, latency, recovery or robustness under different conditions.

## Troubleshooting

- For an unavailable camera, close other camera applications, enable Windows camera access for desktop apps, and press **C** to retry. Try `--camera-index 1`, or switch OpenCV backend between `auto`, `dshow` and `msmf`.
- For color loss on a usable camera, improve illumination, remove similarly colored clutter, and recalibrate on an interior patch. A black, gray or white target is unsuitable for hue tracking.
- For MediaPipe loading errors, confirm the model location and checksum. Run `python -m pip check` in the Python 3.12 environment. Install the Microsoft Visual C++ x64 runtime if native DLL imports fail. OpenCV wheels share the `cv2` namespace. The pinned setup uses only `opencv-contrib-python`.
- If Matplotlib reports that its user cache is unwritable, set `$env:MPLCONFIGDIR = "$PWD\.visionsnake\mpl-cache"` in PowerShell.
- If the bundled legacy launcher is used, it targets the historical Snake Arcade environment. Its dependency pins are available via `git show 37e2329:requirements.txt`. The new application is launched through `python -m visionsnake`.

See the [implementation plan and legacy audit](docs/IMPLEMENTATION_PLAN.md), [technical report](docs/TECHNICAL_REPORT.md), and [attribution, contribution history and AI disclosure](docs/ATTRIBUTION.md). The original [MIT notice](LICENSE) remains with the historical implementation.
