# Attribution and project lineage

| Period | Work | Attribution and evidence |
| --- | --- | --- |
| 2015 | Webcam ball tracking using HSV, morphology and largest contours | Adrian Rosebrock, [Ball Tracking with OpenCV](https://pyimagesearch.com/2015/09/14/ball-tracking-with-opencv/). Mohit Singh's project credits this tutorial as inspiration. |
| 2018 | Gesture-controlled Snake with a green marker, directional deque, simulated key presses, and SnakeFun game | Mohit Singh, [Gesture-Controlled-Snake-Game](https://github.com/msindev/Gesture-Controlled-Snake-Game) and [SnakeFun](https://github.com/msindev/SnakeFun). See the original copyright and permission notice in [LICENSE](../LICENSE). |
| 2024 | Undergraduate webcam-controlled Snake project and adaptation | The year refers to the original submission as described by the project owner. The present public Git repository documents a 2026 publication. The baseline describes the historical controller behavior available in that repository. |
| December 2026, before VisionSnake | Public release and AI-assisted Snake Arcade integration | The previously published README credits AI assistance for Snake Arcade, including its integrated preview and direct controls. Original public commits [ed7dbee](https://github.com/husnain-nawaz/SNAKE-GAME-CONTROL-USING-COMPUTER-VISION/commit/ed7dbee80de7ce71a8b76ee5bdeabdd5ce28c21e) and [37e2329](https://github.com/husnain-nawaz/SNAKE-GAME-CONTROL-USING-COMPUTER-VISION/commit/37e23296c6b559ba6fb79204338e82285ec14730) retain their December 10, 2026 author dates. |
| December 2026, VisionSnake 1.0 | Modular adaptive vision research extension | Project owner supplied the research brief, historical context and deliverables. OpenAI Codex assisted with assessment, architecture, implementation, tests, and documentation. Any eventual experimental observations and their interpretation should identify their actual collectors and authors. |

## Inherited and newly implemented functionality

| Area | Inherited or historical | VisionSnake extension |
| --- | --- | --- |
| Game concept | Grid Snake with food, obstacles through walls/body, and points | Separately testable deterministic game state, seeded food placement, a one-turn-per-tick event interface, difficulty presets and persistent high scores |
| User interface | Legacy Pygame Snake and later Snake Arcade with integrated preview, keyboard, camera toggle and direct input | Resizable dashboard built in the new package, ROI calibration, confidence and performance feedback, moving and hand overlays, high-contrast palette and timed experiment cues |
| Camera and input | Fixed green marker, historic simulated key presses, and later camera worker and direct arcade input | Worker-owned capture, model and inference, bounded command delivery, capture failure/retry, interchangeable trackers, and a synthetic practice source |
| Vision and motions | Legacy fixed-HSV segmentation, contours and a pixel displacement rule | A faithful instrumented baseline adapter, circular hue estimation and bounded illumination adaptation, association/reacquisition logic, landmark adapter, timestamp-aware estimates, and confidence-gated gestures |
| Evaluation | Historical manual demonstration and an existing synthetic replay harness in the local thesis folder | Seeded labeled sessions with neutral and occlusion trials, versioned CSV observations and analysis, provenance safeguards, and camera-free pytest coverage |

The historical Python files, audio assets, and the MIT copyright notice remain available. The baseline adapter in `visionsnake/pipeline.py` credits Mohit Singh and ports the original single-thread logic, preserving its observable rule under valid inputs. No historical audio or artwork is used by VisionSnake. The source and original asset terms of individual historical audio files were not independently established.

HSV segmentation, morphological filtering, contour geometry and Kalman filtering are established techniques. The hand landmarks use Google's pre-trained model. The research contribution is the application-specific calibration, tracking and interaction design, the controlled comparison of configurations, and the reproducible measurement infrastructure.

## Dependencies and research sources

| Source | Use and licensing |
| --- | --- |
| [OpenCV and its Apache 2.0 license](https://github.com/opencv/opencv/blob/4.12.0/LICENSE) | Capture, HSV processing, geometry and morphology. The Python wheel includes its own packaging and third-party notices. See [OpenCV on Wheels licensing](https://pypi.org/project/opencv-contrib-python/4.12.0.88/#licensing). |
| [Google MediaPipe, Apache 2.0](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE) | Tasks runtime and Hand Landmarker API. The official Float16 v1 model is downloaded separately from Google. See the [model documentation](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker). |
| [Pygame, LGPL](https://github.com/pygame/pygame/blob/main/docs/LGPL.txt) | Desktop rendering and input. |
| [NumPy, BSD 3-Clause](https://github.com/numpy/numpy/blob/v2.2.6/LICENSE.txt) | Array operations and filter linear algebra. |
| [Matplotlib license](https://matplotlib.org/stable/project/license.html) | Plot exports. |
| [pytest, MIT](https://github.com/pytest-dev/pytest/blob/main/LICENSE) | Automated verification. |
| R. E. Kalman (1960), *A New Approach to Linear Filtering and Prediction Problems* | Established recursive filtering method, implemented here for a two-dimensional constant-velocity model. [DOI 10.1115/1.3662552](https://doi.org/10.1115/1.3662552). |
| [MediaPipe Hand Landmarker test suite](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/test/vision/hand_landmarker_test.py) | The optional translated-image verification uses Google's published `thumb_up.jpg` test fixture and its reference Right label. The fixture is downloaded at test time when requested. |

## Contribution and versions

Treat `visionsnake/` as the current implementation. If a benchmark change affects timing, cue labels, scoring or calibration, document it and preserve interpretability of earlier sessions. Run pytest before submitting a change. Include measurement provenance alongside any reported results and leave experiment data and model files outside Git. Keep 2024 submission material, initial public publication, and later VisionSnake work labeled by their respective dates.
