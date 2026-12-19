@echo off
setlocal enabledelayedexpansion

REM Pure 7-bit ASCII build script for WebAssembly (wasm32-wasi) via Zig.

set "ROOT=%~dp0.."
set "OUT=%ROOT%\build"
if not exist "%OUT%" mkdir "%OUT%"

set "ZIG=D:\Herramientas\zig-0.17.1\zig.exe"
if not exist "%ZIG%" (
  echo ERROR: Zig not found at %ZIG%
  exit /b 1
)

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

"%ZIG%" cc -target wasm32-wasi %CFLAGS% %DEFS% -I"%ROOT%\include" %SRCS% -lm -o "%OUT%\hz-wasm32-wasi.wasm"
if errorlevel 1 exit /b 1

echo Built %OUT%\hz-wasm32-wasi.wasm
exit /b 0
