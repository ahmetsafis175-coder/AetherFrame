@echo off
rem DEVELOPERS ONLY. Ordinary users do not need this: the installer is built automatically on GitHub (see PUBLISH_AR.md).
rem Needs CMake and either Visual Studio 2019/2022 (C++ workload) or MinGW-w64. Output: one self-contained AETHERFRAME.exe.
setlocal
where cmake >nul 2>nul
if errorlevel 1 (
  echo CMake was not found. Install it from https://cmake.org/download/ and run this file again.
  exit /b 1
)
where cl >nul 2>nul
if not errorlevel 1 goto msvc
where g++ >nul 2>nul
if not errorlevel 1 goto mingw
echo No C++ compiler found. Open "x64 Native Tools Command Prompt for VS" (Visual Studio with the C++ workload) or install MinGW-w64.
exit /b 1

:msvc
echo Building with Visual Studio...
cmake -S . -B build -A x64 -DAE_BUILD_CPU_TOOLS=OFF || exit /b 1
cmake --build build --config Release || exit /b 1
echo.
echo Done: build\Release\AETHERFRAME.exe
goto end

:mingw
echo Building with MinGW...
cmake -S . -B build-mingw -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DAE_BUILD_CPU_TOOLS=OFF || exit /b 1
cmake --build build-mingw || exit /b 1
echo.
echo Done: build-mingw\AETHERFRAME.exe

:end
endlocal
