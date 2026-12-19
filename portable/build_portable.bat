@echo off
setlocal enabledelayedexpansion

REM Pure 7-bit ASCII build script for portable libhz (Windows PowerShell/CMD)
REM Builds x86_64, i686, aarch64, armv7 via llvm-mingw and wasm32-wasi via Zig.

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "OUT=%ROOT%\build"
if not exist "%OUT%" mkdir "%OUT%"

set "MINGW=D:\Herramientas\llvm-mingw\llvm-mingw-20261117-ucrt-x86_64\bin"
set "ZIG=D:\Herramientas\zig-0.17.1\zig.exe"

set "CFLAGS=-std=c99 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -DHZ_NO_THREADS"
set "SRCS=%ROOT%\src\hz_common.c %ROOT%\cli\hz_main.c"
set "DEFS="

if exist "%ROOT%\include\hza.h" (
  set "HAS_HZA=0"
  for %%F in ("%ROOT%\src\hza_*.c") do (
    set "SRCS=!SRCS! %%F"
    set "HAS_HZA=1"
  )
  if "!HAS_HZA!"=="1" set "DEFS=!DEFS! -DHZ_HAVE_HZA -DHZV_ENABLE_HZA"
)

if exist "%ROOT%\include\hzv.h" (
  set "HAS_HZV=0"
  for %%F in ("%ROOT%\src\hzv_*.c") do (
    set "SRCS=!SRCS! %%F"
    set "HAS_HZV=1"
  )
  if "!HAS_HZV!"=="1" set "DEFS=!DEFS! -DHZ_HAVE_HZV"
)

echo [1/5] Building x86_64-w64-mingw32...
"%MINGW%\x86_64-w64-mingw32-clang.exe" %CFLAGS% %DEFS% -I"%ROOT%\include" %SRCS% -lm -o "%OUT%\hz-x86_64-windows.exe"
if errorlevel 1 exit /b 1

echo [2/5] Building i686-w64-mingw32 (SSE2)...
"%MINGW%\i686-w64-mingw32-clang.exe" %CFLAGS% -msse2 -mfpmath=sse %DEFS% -I"%ROOT%\include" %SRCS% -lm -o "%OUT%\hz-i686-windows.exe"
if errorlevel 1 exit /b 1

echo [3/5] Building aarch64-w64-mingw32...
"%MINGW%\aarch64-w64-mingw32-clang.exe" %CFLAGS% %DEFS% -I"%ROOT%\include" %SRCS% -lm -o "%OUT%\hz-aarch64-windows.exe"
if errorlevel 1 exit /b 1

echo [4/5] Building armv7-w64-mingw32...
"%MINGW%\armv7-w64-mingw32-clang.exe" %CFLAGS% %DEFS% -I"%ROOT%\include" %SRCS% -lm -o "%OUT%\hz-armv7-windows.exe"
if errorlevel 1 exit /b 1

if exist "%ZIG%" (
  echo [5/5] Building wasm32-wasi...
  "%ZIG%" cc -target wasm32-wasi %CFLAGS% %DEFS% -I"%ROOT%\include" %SRCS% -lm -o "%OUT%\hz-wasm32-wasi.wasm"
  if errorlevel 1 exit /b 1
) else (
  echo [5/5] SKIP wasm32-wasi (Zig not found at %ZIG%)
)

echo Build completed in %OUT%
exit /b 0
