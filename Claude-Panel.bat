@echo off
setlocal
cd /d "%~dp0"

powershell -NoProfile -Command "try { Invoke-RestMethod -Uri 'http://127.0.0.1:8787/health' -TimeoutSec 1 | Out-Null; exit 0 } catch { exit 1 }"
if %errorlevel% neq 0 (
    start "" pythonw.exe "%~dp0proxy.py"
    powershell -NoProfile -Command "for ($i=0; $i -lt 25; $i++) { try { Invoke-RestMethod -Uri 'http://127.0.0.1:8787/health' -TimeoutSec 1 | Out-Null; break } catch { Start-Sleep -Milliseconds 200 } }"
)

start "" "http://127.0.0.1:8787"
endlocal
