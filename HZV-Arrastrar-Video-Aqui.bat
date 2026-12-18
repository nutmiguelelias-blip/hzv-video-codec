@echo off
setlocal
set "HZV_ROOT=%~dp0"
set "PYC=D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217\.venv\Scripts\python.exe"
if not exist "%PYC%" set "PYC=python"

if "%~1"=="" (
    echo ================================================================
    echo   HZV v2.0 Video Drag-and-Drop Launcher
    echo   Co-Creator and Orchestrator: Miguel Elias Flores (Apache-2.0)
    echo ================================================================
    echo Arrastra un archivo .mp4/.mov/.mkv/.avi/.webm o .hzv aqui.
    echo   - Video normal -^> Reconstruye a *_HZV_Restaurado.mp4 (auto GPU/CPU)
    echo   - Archivo .hzv -^> Verifica CRC-32 y extrae MP4 + WAV (auto GPU/CPU)
    echo.
    pause
    exit /b 1
)

if /I "%~x1"==".hzv" (
    echo [HZV v2.0] Decodificando y verificando CRC-32: "%~1"
    "%PYC%" -B "%HZV_ROOT%src\hzv_engine.py" decode "%~1" --out-mp4 "%~dpn1_Decodificado.mp4" --out-wav "%~dpn1_Audio.wav" --device auto
) else (
    echo [HZV v2.0] Restaurando video (profile balanced, device auto): "%~1"
    "%PYC%" -B "%HZV_ROOT%src\hzv_engine.py" reconstruct "%~1" "%~dpn1_HZV_Restaurado.mp4" --profile balanced --device auto
)
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" (
    echo [HZV v2.0] Error durante el proceso. Codigo: %RC%
) else (
    echo [HZV v2.0] Proceso completado con exito.
)
pause
exit /b %RC%
