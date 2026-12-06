@echo off
cd /d "%~dp0"
set VIDEO_DIR=C:\Users\GANGARI DHRUVAVEER\Downloads\Hospital_AIML_Dataset_Lite-20261204T044934Z-1-001\Hospital_AIML_Dataset_Lite\RGB_Videos

echo ============================================================
echo   HOSPITAL WARD MONITOR - LIVE ONNX INFERENCE DEMO
echo ============================================================
echo   1. 07_hospital_exploration.mp4  (Full Ward Exploration)
echo   2. 01_doorway_clear.mp4         (Doorway Clear)
echo   3. 02_doorway_blocked.mp4       (Doorway Blocked)
echo   4. 03_bed_occupied.mp4          (Bed Occupied)
echo ============================================================
set /p CHOICE="Enter choice (1-4, default 1): "

if "%CHOICE%"=="2" (
    set VID=01_doorway_clear.mp4
) else if "%CHOICE%"=="3" (
    set VID=02_doorway_blocked.mp4
) else if "%CHOICE%"=="4" (
    set VID=03_bed_occupied.mp4
) else (
    set VID=07_hospital_exploration.mp4
)

echo Running live inference on %VID% and saving to evidence\live_%VID% ...
python scripts\hospital\ward_patrol.py --video "%VIDEO_DIR%\%VID%" --output "evidence\live_%VID%"
pause
