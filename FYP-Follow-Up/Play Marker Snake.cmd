@echo off
setlocal
set "MARKER_PYTHON=%~dp0..\..\python366\pythonw.exe"
set "PYTHONPATH=%~dp0..\myvenv\Lib\site-packages"
set "SDL_VIDEO_CENTERED=1"
if not exist "%MARKER_PYTHON%" (
    echo Python 3.6.6 was not found at "%MARKER_PYTHON%".
    pause
    exit /b 1
)
start "" /d "%~dp0." "%MARKER_PYTHON%" -B "%~dp0main.py" %*
