@echo off
REM Build script for Ball Detector on Windows
REM Requires: CMake, Visual Studio (or MinGW), OpenCV installed

set PROJECT_DIR=%~dp0
cd /d "%PROJECT_DIR%"

echo Building Ball Detector...
echo Project directory: %PROJECT_DIR%

REM Check for CMake
cmake --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: CMake not found in PATH
    echo Please install CMake from https://cmake.org/download/
    pause
    exit /b 1
)

REM Create build directory
if not exist build mkdir build
cd build

REM Configure with CMake
echo Configuring with CMake...
cmake .. -G "Visual Studio 17 2022" -A x64
if %errorlevel% neq 0 (
    echo Trying with MinGW...
    cmake .. -G "MinGW Makefiles"
    if %errorlevel% neq 0 (
        echo Error: CMake configuration failed
        echo Make sure OpenCV is installed and findable by CMake
        echo Set OpenCV_DIR environment variable if needed
        pause
        exit /b 1
    )
)

REM Build
echo Building...
cmake --build . --config Release
if %errorlevel% neq 0 (
    echo Build failed
    pause
    exit /b 1
)

echo.
echo Build successful!
echo Executable: %PROJECT_DIR%build\Release\ball_detector.exe
echo.
echo To run:
echo   cd %PROJECT_DIR%build\Release
echo   ball_detector.exe
echo.
echo Or run with custom video:
echo   ball_detector.exe "path/to/video.mp4"
echo.

pause