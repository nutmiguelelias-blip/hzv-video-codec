# libhz portable (C99 puro) — HZA2 + HZV

Biblioteca C99 pura y herramienta CLI `hz` para codificar y decodificar
**.hza** (HZA2, audio lossless universal + **.hz2** legacy) y **.hzv**
(HZV v1.1 / v1.2 / v2.0, video), bit-exactas en todas las arquitecturas
soportadas, sin GPU, sin Python, sin ffmpeg, sin SIMD obligatorio y sin
hilos obligatorios (`-DHZ_NO_THREADS`).

- **Licencia:** Apache-2.0
- **Co-Creator & Orchestrator:** Miguel Elías Flores
- **Versión:** `2.0.0-portable`

## Reglas de portabilidad aplicadas

- `-std=c99 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off` (y también `-std=c11` limpio en `x86_64`).
- En `i686` se añade `-msse2 -mfpmath=sse` (sin x87).
- `#pragma STDC FP_CONTRACT OFF` en todos los `.c`.
- Endianness little-endian siempre byte a byte (`hz_rd_*le` / `hz_wr_*le`), sin casts ni accesos desalineados.
- Tipos de ancho fijo `<stdint.h>`, desplazamiento aritmético portable (`hz_asr32` / `hz_asr64`).
- Conversión FP16↔FP32 (`hz_f32_to_f16_rne`, `hz_f16_to_f32`) y redondeo `hz_rint_f32_to_i32` por software con enteros (exactitud verificada con 65,536 FP16 + 4,009,216 FP32).
- CRC-32 IEEE 802.3 (`0xEDB88320`, tabla `static const`, `"123456789"` → `0xCBF43926`).
- Lector/escritor de bits con bounds-check y códigos de error negativos (`HZ_OK=0`..`HZ_ERR_IO=-7`).

## Estructura

```text
portable/
  include/
    hz_portable.h       Base portable (endian, shifts, FP16/rint, CRC-32, bitstream, errores)
    hza.h               API pública de HZ Audio (HZA2, HZ2 legacy, WAV/RF64)
    hzv.h               API pública de HZ Video (HZV, Modo L/V, Y4M, SHA-256)
  src/
    hz_common.c         Implementación base portable + autotest
    hza_*.c             Codec/contenedor HZA2, decoder HZ2 legacy escalar, WAV/RF64
    hzv_*.c             Contenedor HZV, Modo L/V, range coder, Y4M
  cli/
    hz_main.c           CLI `hz` (version, selftest, audio, video)
  android/              CMakeLists.txt (NDK), hz_jni.c, HzNative.java, README.md
  ios/                  toolchain-ios.cmake, README.md
  wasm/                 build_wasm.bat/.sh, run_wasi.mjs (Node 24 node:wasi)
  tests/
    audio/              22 vectores dorados + REFERENCE-AUDIO.json
    video/              13 vectores dorados + REFERENCE-VIDEO.json
    run_matrix.py       Ejecutor de compilación y verificación multi-target
    PORTABLE-MATRIX.json Resultados completos verificados
  CMakeLists.txt, Makefile, build_portable.bat (ASCII), build_portable.sh
```

## Compilación rápida

### Windows (llvm-mingw + Zig)
```bat
portable\build_portable.bat
```
Genera `portable\build\hz-{x86_64,i686,aarch64,armv7}-windows.exe` y `hz-wasm32-wasi.wasm`.

### Linux / macOS
```sh
./portable/build_portable.sh
# o con Make:
make -C portable
# o con CMake:
cmake -S portable -B build-portable && cmake --build build-portable
```

### WebAssembly (Node 24 WASI)
```bat
portable\wasm\build_wasm.bat
node portable\wasm\run_wasi.mjs portable\build\hz-wasm32-wasi.wasm selftest
```

### Android NDK / iOS
Ver `portable/android/README.md` y `portable/ios/README.md`.

## Uso de la CLI `hz`

```text
hz version
hz selftest
hz audio encode <input.wav|-> <output.hza|-> [--block-frames N] [--tags JSON]
hz audio decode <input.hza|input.hz2|-> <output.wav|-> [--raw] [--ss S] [--duration D]
hz audio verify <input.hza|input.hz2|->
hz audio info   <input.hza|input.hz2|->
hz video encode <input.y4m|-> <output.hzv|-> [--mode l20|v20|l11|v12|vhalf] [--quality Q] [--gop N] [--sub-gop N] [--vfr] [--threads N]
hz video decode <input.hzv|-> <output.y4m|-> [--ss S] [--duration D] [--sha256-only]
hz video verify <input.hzv>
hz video info   <input.hzv>
hz video extract-audio <input.hzv> <output.wav> [--track N]
```

### Movimiento de medio píxel

`--mode vhalf` activa el perfil experimental HZVH en la biblioteca C99 para
YUV 4:2:0 de 8 bits. Requiere un decodificador compatible con el modo 128.
El perfil predeterminado sigue siendo `v20`. Ver [diseño y mediciones](../experiments/motion/README.md).

## Matriz verificada (`portable/tests/PORTABLE-MATRIX.json`)

Compilación con `-std=c99 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -DHZ_NO_THREADS`:

| Target | Endian | Compilado | Ejecutado aquí | Audio (dec / enc byte-exact) | Video (dec / seek) | Bit-flips / Fuzz | Tamaño |
|---|---|---|---|---|---|---|---|
| `x86_64-windows` | little | OK (C99 + C11) | Sí (nativo) | 22/22 / 20/20 | 13/13 / 2/2 | 48/48 rej / 0/60 crash | 339,456 B |
| `i686-windows` (`-msse2 -mfpmath=sse`) | little | OK | Sí (WoW64 32-bit) | 22/22 / 20/20 | 13/13 / 2/2 | 48/48 rej / 0/60 crash | 334,336 B |
| `wasm32-wasi` (Zig 0.17.1) | little | OK | Sí (Node 24 WASI) | 22/22 / 20/20 | 13/13 / 2/2 | 48/48 rej / 0/60 crash | 1,878,136 B |
| `aarch64-windows` | little | OK | No (sin HW/QEMU) | — | — | — | 274,944 B |
| `armv7-windows` | little | OK | No (sin HW/QEMU) | — | — | — | 236,032 B |
| `aarch64-linux-musl` | little | OK | No (sin WSL/QEMU) | — | — | — | 2,557,304 B |
| `arm-linux-musleabihf` | little | OK | No (sin WSL/QEMU) | — | — | — | 2,148,652 B |
| `riscv64-linux-musl` | little | OK | No (sin WSL/QEMU) | — | — | — | 3,088,728 B |
| `powerpc64-linux-musl` | **big** | OK | No (sin WSL/QEMU) | — | — | — | 2,730,384 B |
| `s390x-linux-musl` | **big** | OK | No (sin WSL/QEMU) | — | — | — | 2,884,920 B |
| `aarch64-macos` | little | OK (obj `-c`) | No (sin macOS) | — | — | — | 1,099,480 B (`.o`) |
| `x86_64-macos` | little | OK (obj `-c`) | No (sin macOS) | — | — | — | 1,192,712 B (`.o`) |
| `aarch64-linux-android` | little | FALLA (sin NDK) | No (sin NDK) | — | — | — | N/A |

Nota sobre `aarch64-linux-android`: Zig 0.17.1 no incluye los encabezados Bionic (`stdio.h`) del Android NDK en este host. Para Android usar `portable/android/CMakeLists.txt` con Android NDK.

### Criterio duro de video real (1,596 cuadros, 720×1280, streaming sin YUV en disco)

- Archivo: `out/numb_tarot_vida_v12.hzv`
- `yuv_sha256` esperado: `a418f8eb1944be53985595287ddec939487269633a03abf58963c649aaad0d70`
- CLI `hz-x86_64-windows.exe video decode ... - --sha256-only`: **PASS**, `1596` cuadros, **76.29 FPS** (`20.921 s`), SHA-256 **exacto**.
- También verificado por `c-video-neon` en `i686` (`40.20 FPS`) y `wasm32-wasi` Node 24 (`57.88 FPS`) con el mismo SHA-256 exacto.

## Reproducir matriz

```powershell
& "D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217\.venv\Scripts\python.exe" -B portable\tests\run_matrix.py
```
