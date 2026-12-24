@echo off
cd /d "D:\my coding project\quotex bot"
:loop
python tools\run_live.py
echo [launcher] bot exited; restarting in 5 seconds...
timeout /t 5 /nobreak >nul
goto loop
