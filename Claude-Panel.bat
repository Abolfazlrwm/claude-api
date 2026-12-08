@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

powershell -NoProfile -Command "try { Invoke-RestMethod -Uri 'http://127.0.0.1:8787/health' -TimeoutSec 1 | Out-Null; exit 0 } catch { exit 1 }"
if %errorlevel% neq 0 (
    call :find_python
    if not defined PYW (
        echo.
        echo [ERROR] Python 3 was not found on this computer.
        echo Please install Python 3 from https://www.python.org/downloads/
        echo and check "Add python.exe to PATH" during installation.
        echo.
        pause
        exit /b 1
    )

    start "" "!PYW!" "%~dp0proxy.py"
    powershell -NoProfile -Command "for ($i=0; $i -lt 25; $i++) { try { Invoke-RestMethod -Uri 'http://127.0.0.1:8787/health' -TimeoutSec 1 | Out-Null; break } catch { Start-Sleep -Milliseconds 200 } }"
)

start "" "http://127.0.0.1:8787"
endlocal
exit /b 0

:find_python
set "PYW="

REM 1. Official Windows Python Launcher in PATH or default locations (works even without Python in PATH)
where pyw >nul 2>&1
if %errorlevel% equ 0 (
    pyw -c "import sys" >nul 2>&1
    if !errorlevel! equ 0 (
        set "PYW=pyw"
        exit /b 0
    )
)
for %%P in ("%LocalAppData%\Programs\Python\Launcher\pyw.exe" "%SystemRoot%\pyw.exe") do (
    if exist "%%~P" (
        "%%~P" -c "import sys" >nul 2>&1
        if !errorlevel! equ 0 (
            set "PYW=%%~P"
            exit /b 0
        )
    )
)

REM 2. pythonw.exe in PATH (supports standard & Microsoft Store installs; rejects unlinked Store stubs)
for /f "delims=" %%I in ('where pythonw 2^>nul') do (
    if not defined PYW (
        "%%I" -c "import sys" >nul 2>&1
        if !errorlevel! equ 0 set "PYW=%%I"
    )
)
if defined PYW exit /b 0

REM 3. Common Windows Python installation folders
for /d %%D in ("%LocalAppData%\Programs\Python\Python*" "%ProgramFiles%\Python*" "C:\Python*") do (
    if exist "%%~D\pythonw.exe" set "PYW=%%~D\pythonw.exe"
)
if defined PYW exit /b 0

for %%P in ("%UserProfile%\anaconda3\pythonw.exe" "%UserProfile%\miniconda3\pythonw.exe") do (
    if exist "%%~P" set "PYW=%%~P"
)
if defined PYW exit /b 0

REM 4. Fallback to python.exe in PATH
for /f "delims=" %%I in ('where python 2^>nul') do (
    if not defined PYW (
        "%%I" -c "import sys" >nul 2>&1
        if !errorlevel! equ 0 set "PYW=%%I"
    )
)
exit /b 0
