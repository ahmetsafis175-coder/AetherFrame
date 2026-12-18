@echo off
rem Measures quality and speed of the engine on this GPU. Please send aetherframe_selftest.txt back.
rem (The installed app does the same with its "Test my graphics card" button.)
setlocal
set EXE=build\Release\AETHERFRAME.exe
if not exist %EXE% set EXE=build-mingw\AETHERFRAME.exe
if not exist %EXE% set EXE=AETHERFRAME.exe
if not exist %EXE% (
  echo AETHERFRAME.exe not found - run build.bat first, or put this file next to AETHERFRAME.exe.
  exit /b 1
)
rem a GUI-subsystem exe does not make cmd wait, so use start /wait /b (same console, and the batch waits for it)
start "" /b /wait %EXE% --list
start "" /b /wait %EXE% --selftest
type aetherframe_selftest.txt 2>nul
pause
