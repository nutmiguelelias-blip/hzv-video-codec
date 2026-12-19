#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HZV_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${HZV_ROOT}"

mkdir -p build

CC="${CC:-}"
if [ -z "${CC}" ]; then
    if command -v clang >/dev/null 2>&1; then
        CC="clang"
    elif command -v gcc >/dev/null 2>&1; then
        CC="gcc"
    else
        echo "[ERROR] Neither clang nor gcc found in PATH." >&2
        exit 1
    fi
fi

UNAME_S="$(uname -s)"
UNAME_M="$(uname -m)"

SIMD_FLAGS=""
case "${UNAME_M}" in
    x86_64|amd64)
        SIMD_FLAGS="-mavx2 -mfma"
        ;;
    arm64|aarch64)
        SIMD_FLAGS=""
        ;;
esac

if [ "${UNAME_S}" = "Darwin" ]; then
    OUT_LIB="build/libhzv_native.dylib"
    SIMD_FLAGS="${SIMD_FLAGS} -D_DARWIN_C_SOURCE"
    LINK_FLAGS="-dynamiclib -install_name @rpath/libhzv_native.dylib -lpthread -lm"
else
    OUT_LIB="build/libhzv_native.so"
    LINK_FLAGS="-shared -lpthread -lm"
fi

SOURCES=(
    src/hzv_native.c
    src/hzv_cpu_v20.c
    src/hzv_bitpack_med.c
    src/hzv_v12_entropy.c
    src/hz_audio/hz2_mem.c
    src/hz_audio/filtros.c
    src/hz_audio/rango.c
    src/hz_audio/hilos.c
    src/hz_audio/hza_universal.c
)

echo "[1/1] Building ${OUT_LIB} with ${CC} (${UNAME_S}/${UNAME_M})..."
# shellcheck disable=SC2086
"${CC}" -std=c11 -O3 -fPIC -Wall -Wextra -Wno-unused-const-variable -ffp-contract=off ${SIMD_FLAGS} \
    "${SOURCES[@]}" \
    -Isrc -Isrc/hz_audio \
    ${LINK_FLAGS} \
    -o "${OUT_LIB}"

echo "[OK] Built ${OUT_LIB} cleanly."
