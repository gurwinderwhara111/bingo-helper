@echo off
cd /d "%~dp0"
title Bingo Helper - ball OCR mode
setlocal

rem ---- old ball-based mode (unchanged behaviour) ----
echo Starting Bingo Helper in ball OCR mode...
echo   %CD%
echo.

python app.py %*
if errorlevel 1 (
    echo.
    echo app.py exited with an error - see the message above.
)
echo.
echo Exited. Press any key to close.
pause >nul
