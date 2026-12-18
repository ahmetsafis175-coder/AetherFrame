@echo off
REM AETHERFRAME phase-1 demo (Windows). Needs Python 3.10+ in PATH.
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv
  call .venv\Scripts\activate.bat
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate.bat
)
python -m aetherframe demo out\demo_30fps.mp4
python -m aetherframe interp out\demo_30fps.mp4 out\demo_60fps.mp4 --factor 2
echo.
echo Done. Open out\demo_30fps.mp4 and out\demo_60fps.mp4 and compare.
pause
