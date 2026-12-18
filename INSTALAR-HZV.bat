@echo off
setlocal
set "HZV_ROOT=%~dp0"
set "PS_ARGS="
if /I "%~1"=="--headless" set "PS_ARGS=-Headless"
echo ================================================================
echo   HZV Studio v1.1 Installer
echo   Co-Creator and Orchestrator: Miguel Elias Flores (Apache-2.0)
echo ================================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%HZV_ROOT%scripts\install_hzv.ps1" %PS_ARGS%
set "RC=%ERRORLEVEL%"
if /I not "%~1"=="--headless" (
    echo.
    pause
)
exit /b %RC%
