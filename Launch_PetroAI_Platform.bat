@echo off
title PetroAI Studio - Automated Multi-Well Reservoir Characterization Platform
echo ========================================================================
echo   Starting PetroAI Studio on http://127.0.0.1:8050 ...
echo ========================================================================
cd /d "%~dp0"
start "" "http://127.0.0.1:8050"
python app.py --host 127.0.0.1 --port 8050
pause
