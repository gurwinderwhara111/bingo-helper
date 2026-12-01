@echo off
cd /d "%~dp0"
title Bingo Helper - 1..75 board mode
setlocal

rem ---- 1..75 called-number board mode (uses the 5x5 card reader for numbers) ----
set "CAL="
if exist "strip_calib.json" set "CAL=--strip-calib strip_calib.json"

echo Starting Bingo Helper in 1..75 board mode...
echo   %CD%
if defined CAL echo   calibration: strip_calib.json
echo.

python app.py --strip %CAL% %*
if errorlevel 1 (
    echo.
    echo app.py exited with an error - see the message above.
)
echo.
echo Exited. Press any key to close.
pause >nul
