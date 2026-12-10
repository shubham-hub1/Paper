@echo off
REM Installs the Python packages VSteg needs (run once).
cd /d "%~dp0"
python -m pip install -r requirements.txt
echo.
where ffmpeg 1>NUL 2>NUL
if errorlevel 1 echo WARNING: ffmpeg was not found. Install the "full" build from gyan.dev and add its bin folder to PATH.
echo.
echo Done. Double-click VSteg.bat to start.
pause
