@echo off
setlocal EnableExtensions DisableDelayedExpansion
title HZV - Colab desde Windows
pushd "%~dp0" || exit /b 1
set "HZV_STATUS=1"
set "HZV_VERIFY="
if /I "%~1"=="--check" set "HZV_VERIFY=--check"
echo.
echo  HZV   /   Google Colab desde Windows
echo  La cuenta se elige en Google. Este inicio no reserva una GPU.
echo.
if not exist "herramientas\uv.exe" goto incomplete
if not exist "herramientas\iniciar.py" goto incomplete
if not exist "herramientas\google-colab-mcp\uv.lock" goto incomplete
if not exist "HZV\CONTINUAR.md" goto incomplete
if not defined LOCALAPPDATA goto failed
echo  [1/3] Verificando la herramienta de instalacion...
powershell.exe -NoLogo -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $file=[IO.File]::OpenRead('herramientas\uv.exe'); $sha=[Security.Cryptography.SHA256]::Create(); try { $actual=[BitConverter]::ToString($sha.ComputeHash($file)).Replace('-',''); if ($actual -ne '6f6a56ca3972fb9cee588969bb47ae8578c8a19e484eb3cb6bea3aeaca8f4646') {exit 1} } finally { $sha.Dispose(); $file.Dispose() }"
if errorlevel 1 goto checksum
set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\HZV-Colab\google-b9ab3899\env"
set "UV_PYTHON_INSTALL_DIR=%LOCALAPPDATA%\HZV-Colab\python"
set "UV_CACHE_DIR=%LOCALAPPDATA%\HZV-Colab\cache"
echo  [2/3] Preparando el conector de Google. El primer inicio requiere Internet.
"herramientas\uv.exe" sync --project "herramientas\google-colab-mcp" --frozen --no-dev --no-editable --python 3.13 --managed-python --no-progress
if errorlevel 1 goto failed
echo  [3/3] Comprobando la conexion local con el servidor MCP...
"%UV_PROJECT_ENVIRONMENT%\Scripts\python.exe" -I "herramientas\iniciar.py" %HZV_VERIFY%
if errorlevel 1 goto failed
set "HZV_STATUS=0"
goto done
:incomplete
echo  No se encontro el paquete verificado. Usa Extraer todo antes de abrir INICIAR.cmd.
goto done
:checksum
echo  Windows no pudo comprobar la integridad de uv.exe. No se ejecuto el instalador.
goto done
:failed
echo  No se completo el inicio. Conserva el mensaje anterior para diagnosticarlo.
echo  Alternativa sin instalacion: abre COLAB-DIRECTO.url.
:done
popd
if not defined HZV_VERIFY pause
exit /b %HZV_STATUS%
