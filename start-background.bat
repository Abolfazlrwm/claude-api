@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "PYW="
where pyw >nul 2>&1
if %errorlevel% equ 0 (
    pyw -c "import sys" >nul 2>&1
    if !errorlevel! equ 0 set "PYW=pyw"
)
if not defined PYW (
    for %%P in ("%LocalAppData%\Programs\Python\Launcher\pyw.exe" "%SystemRoot%\pyw.exe") do (
        if exist "%%~P" (
            "%%~P" -c "import sys" >nul 2>&1
            if !errorlevel! equ 0 if not defined PYW set "PYW=%%~P"
        )
    )
)
if not defined PYW (
    for /f "delims=" %%I in ('where pythonw 2^>nul') do (
        if not defined PYW (
            "%%I" -c "import sys" >nul 2>&1
            if !errorlevel! equ 0 set "PYW=%%I"
        )
    )
)
if not defined PYW (
    for /d %%D in ("%LocalAppData%\Programs\Python\Python*" "%ProgramFiles%\Python*" "C:\Python*") do (
        if exist "%%~D\pythonw.exe" set "PYW=%%~D\pythonw.exe"
    )
)
if not defined PYW (
    for /f "delims=" %%I in ('where python 2^>nul') do (
        if not defined PYW (
            "%%I" -c "import sys" >nul 2>&1
            if !errorlevel! equ 0 set "PYW=%%I"
        )
    )
)

if not defined PYW (
    echo [ERROR] Python 3 was not found. Install it from https://www.python.org/downloads/
    pause
    exit /b 1
)

start "" "!PYW!" "%~dp0proxy.py"
echo Proxy started in background on http://127.0.0.1:8787 (using !PYW!)
endlocal
