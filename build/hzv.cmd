@echo off
setlocal
set "HZV_ROOT=%~dp0.."
set "HZV_PY=D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217\.venv\Scripts\python.exe"
"%HZV_PY%" -B "%HZV_ROOT%\src\hzv_engine.py" %*
exit /b %ERRORLEVEL%
