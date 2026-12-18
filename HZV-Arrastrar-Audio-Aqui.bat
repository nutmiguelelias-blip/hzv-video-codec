@echo off
setlocal
set "HZV_ROOT=%~dp0"
set "PYC=D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217\.venv\Scripts\python.exe"
if not exist "%PYC%" set "PYC=python"

if "%~1"=="" (
    echo ================================================================
    echo   HZV v2.0 Audio Universal (.HZA / HZA2) Drag-and-Drop Launcher
    echo   Co-Creator and Orchestrator: Miguel Elias Flores (Apache-2.0)
    echo ================================================================
    echo Arrastra un archivo de audio sobre este archivo .bat:
    echo   - .hza / .hz2 -^> Verifica CRC-32 y extrae .wav bit-exacto
    echo   - .wav / .flac / .mp3 / .aac / .m4a / .ogg / .opus / .aiff
    echo       Opciones: [1] Comprimir lossless a .hza (default)
    echo                 [2] Restaurar audio (perfil instagram) a .wav
    echo.
    pause
    exit /b 1
)

set "EXT=%~x1"
if /I "%EXT%"==".hza" goto DECODE_AUDIO
if /I "%EXT%"==".hz2" goto DECODE_AUDIO

echo ================================================================
echo   Archivo: "%~nx1"
echo   [1] Comprimir LOSSLESS bit-exacto a "%~n1.hza" (HZA2)
echo   [2] Restaurar audio (perfil instagram) a "%~n1_Restaurado.wav"
echo ================================================================
choice /C 12 /N /T 15 /D 1 /M "Elige opcion [1/2] (auto 1 en 15s): "
if errorlevel 2 goto RESTORE_AUDIO

echo [HZV Audio] Comprimiendo lossless a HZA2: "%~dpn1.hza"
"%PYC%" -B "%HZV_ROOT%src\hzv_engine.py" audio encode "%~1" -o "%~dpn1.hza"
goto FINISH

:RESTORE_AUDIO
echo [HZV Audio] Restaurando audio (perfil instagram): "%~dpn1_Restaurado.wav"
"%PYC%" -B "%HZV_ROOT%src\hzv_engine.py" audio restore "%~1" -o "%~dpn1_Restaurado.wav" --profile instagram
goto FINISH

:DECODE_AUDIO
echo [HZV Audio] Verificando CRC-32: "%~1"
"%PYC%" -B "%HZV_ROOT%src\hzv_engine.py" audio verify "%~1"
if not "%ERRORLEVEL%"=="0" goto FINISH
echo [HZV Audio] Extrayendo WAV bit-exacto: "%~dpn1_Decodificado.wav"
"%PYC%" -B "%HZV_ROOT%src\hzv_engine.py" audio decode "%~1" -o "%~dpn1_Decodificado.wav"

:FINISH
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" (
    echo [HZV Audio] Error durante el proceso. Codigo: %RC%
) else (
    echo [HZV Audio] Proceso completado con exito.
)
pause
exit /b %RC%
