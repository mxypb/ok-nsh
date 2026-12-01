@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

:: PynputInteraction requires Administrator privileges to send game input
net session >nul 2>&1
if not "%ERRORLEVEL%"=="0" (
    if "%~1"=="" (
        powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    ) else (
        powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%~f0' -ArgumentList '%*' -Verb RunAs"
    )
    exit /b %ERRORLEVEL%
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_app.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ok-nsh] Launch failed with exit code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
