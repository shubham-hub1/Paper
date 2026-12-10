@echo off
REM Double-click to open the VSteg desktop app.
cd /d "%~dp0"
python -m vsteg gui
if errorlevel 1 (
  echo.
  echo VSteg could not start. Run INSTALL.bat first, and make sure Python and ffmpeg are installed.
  pause
)
