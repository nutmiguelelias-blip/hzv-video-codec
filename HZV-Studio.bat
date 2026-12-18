@echo off
setlocal
set "HZV_ROOT=%~dp0"
set "PYW=D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217\.venv\Scripts\pythonw.exe"
set "PYC=D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217\.venv\Scripts\python.exe"
if exist "%PYW%" (
    start "" "%PYW%" -B "%HZV_ROOT%src\hzv_gui.py" %*
    exit /b 0
)
if exist "%PYC%" (
    "%PYC%" -B "%HZV_ROOT%src\hzv_gui.py" %*
    exit /b %ERRORLEVEL%
)
python -B "%HZV_ROOT%src\hzv_gui.py" %*
exit /b %ERRORLEVEL%
