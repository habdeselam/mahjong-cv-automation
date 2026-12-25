@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

where python >nul 2>&1
if %errorlevel%==0 (
    python "%~dp0main.py"
) else (
    py "%~dp0main.py"
)

if errorlevel 1 (
    echo.
    echo [ERROR] 3D Mahjong CV Live HUD exited with an error.
    pause
)
