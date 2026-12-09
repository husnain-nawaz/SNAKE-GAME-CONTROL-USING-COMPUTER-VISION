# Snake Game Control Using Computer Vision

Marker Snake is a webcam-controlled Snake game based on the 2024 final-year project specification. A green marker drives four-direction movement, and the game also supports keyboard controls.

## Run Marker Snake

From the repository root in a Windows Python 3.6 environment, install the pinned dependencies and start the game.

```powershell
python -m pip install -r FYP-Follow-Up/requirements.txt
python FYP-Follow-Up/main.py
```

Click the game window and press **Enter** to start. Move a green object in front of the webcam to steer, or use the arrow keys or WASD. Press **Space** to pause, **C** to toggle the camera, or **Esc** to exit. Pass `--keyboard` to start with the camera off.

## Project files

- [Marker Snake](FYP-Follow-Up/) implements the report's HSV and contour pipeline, 20-point tracking history, and PyAutoGUI steering. The Pygame game and OpenCV camera preview open in separate windows.
- [Snake Arcade](SnakeArcade.py) is the variant with the game and webcam preview in one window.
- [Technical review](Thesis/Webcam-Controlled-Snake-Project-Report.pdf) documents the historical prototype and its synthetic replay checks.

## Source and dates

The historical implementation is based on Mohit Singh's [Gesture-Controlled-Snake-Game](https://github.com/msindev/Gesture-Controlled-Snake-Game). Its [MIT licence notice](LICENSE) is included. Marker Snake is an AI-assisted December 2026 follow-up to the 2024 FYP specification. The [implementation guide](FYP-Follow-Up/ABOUT.txt) maps the new code to the report sections and records the verification results.
