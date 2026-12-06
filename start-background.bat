@echo off
cd /d "%~dp0"
start "" pythonw.exe "%~dp0proxy.py"
echo Proxy started in background on http://127.0.0.1:8787
