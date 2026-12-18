@echo off
REM Real-time viewer. Edit the line below: window:<part of the game's window title>
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python -m aetherframe live --source window:YourGameTitle --mode overlay --factor 2
pause
