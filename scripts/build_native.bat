@echo off
setlocal
set "HZV_ROOT=%~dp0.."
set "CLANG=D:\Herramientas\llvm-mingw\llvm-mingw-20261117-ucrt-x86_64\bin\clang.exe"
set "PYC=D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217\.venv\Scripts\python.exe"
if not exist "%PYC%" set "PYC=python"

if not exist "%CLANG%" (
    echo [ERROR] Clang not found: "%CLANG%"
    exit /b 1
)

pushd "%HZV_ROOT%"
if not exist "build" mkdir "build"

echo [1/2] Building build\hzv_native.dll with Clang C11 AVX2+FMA...
"%CLANG%" -std=c11 -O3 -mavx2 -mfma -ffp-contract=off -shared ^
    src\hzv_native.c ^
    src\hzv_bitpack_med.c ^
    src\hzv_v12_entropy.c ^
    src\hz_audio\hz2_mem.c ^
    src\hz_audio\filtros.c ^
    src\hz_audio\rango.c ^
    src\hz_audio\hilos.c ^
    -Isrc -Isrc\hz_audio ^
    -o build\hzv_native.dll
if errorlevel 1 (
    echo [ERROR] Failed to build build\hzv_native.dll
    popd
    exit /b 1
)

echo [2/2] Building build\hzv_sm75.cubin via src\compile_sm75.py...
"%PYC%" -B src\compile_sm75.py
if errorlevel 1 (
    echo [ERROR] Failed to build build\hzv_sm75.cubin
    popd
    exit /b 1
)

echo [OK] Native binaries built cleanly.
popd
exit /b 0
