@echo off
cd /d "%~dp0"
echo Starting Hospital Ward Monitor HITL Studio on http://localhost:8001 ...
start http://localhost:8001
python -m uvicorn web_ui.server:app --port 8001 --app-dir .
pause
