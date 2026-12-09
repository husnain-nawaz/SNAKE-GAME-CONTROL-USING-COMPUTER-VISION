# Snake Game Control Using Computer Vision

Snake Arcade is a webcam-controlled Snake game. Move a green object in front of the webcam to steer, or use the keyboard.

## Run Snake Arcade

From the repository root in a Windows Python 3.6 environment, install the pinned dependencies and start the game.

```powershell
python -m pip install -r requirements.txt
python SnakeArcade.py
```

Click **Start game** or press **Enter**. Use the arrow keys or WASD for keyboard steering. Press **Space** to pause, **C** to toggle the camera, or **Esc** to exit.

## Project files

- [Snake Arcade](SnakeArcade.py) puts the game and live webcam preview in one window.
- [Camera tracking](arcade_camera.py) detects the green marker and maps its movement to game directions.
- [SnakeGame.py](SnakeGame.py) contains the earlier keyboard-controlled game.

## Source and dates

The historical implementation is based on Mohit Singh's [Gesture-Controlled-Snake-Game](https://github.com/msindev/Gesture-Controlled-Snake-Game). Its [MIT licence notice](LICENSE) is included. The Snake Arcade interface and integrated camera controls were developed with AI assistance in December 2026.
