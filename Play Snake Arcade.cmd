@echo off
setlocal
set "SNAKE_PYTHON=%~dp0..\python366\pythonw.exe"
set "PYTHONPATH=%~dp0myvenv\Lib\site-packages"
set "SDL_VIDEO_CENTERED=1"
if not exist "%SNAKE_PYTHON%" (
    echo Python 3.6.6 was not found at "%SNAKE_PYTHON%".
    pause
    exit /b 1
)
start "" /d "%~dp0." "%SNAKE_PYTHON%" -B "%~dp0SnakeArcade.py"
