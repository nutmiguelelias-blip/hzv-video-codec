# Release Notes — HZV Universal Codec `v2.1.0` (`libhz` Portable Pure C99)

**Co-Creator & Orchestrator:** **Miguel Elías Flores**  
**License:** `Apache-2.0` (`Copyright 2026 Miguel Elías Flores`)  
**Release Date:** `2026-12-19`

**HZV `v2.1.0`** adds **`portable/` (`libhz` + unified CLI `hz`)**: a standalone, bit-exact **pure C99** implementation of both **HZ Audio (`HZA2` + legacy `HZ2`)** and **HZ Video (`HZV` v1.1 / v1.2 / v2.0)** with **zero GPU, zero Python, zero FFmpeg, zero mandatory SIMD, and zero mandatory threads** (`-DHZ_NO_THREADS`), designed to run on any desktop, server, phone (Android/iOS), or browser/WASI runtime.

All existing `v2.0.0` files (`src/`, `kernels/`, `tests/`, `out/`) remain completely untouched and 100% compatible.

---

## Highlights & Independently Verified Metrics

Full structured test report: [`portable/tests/PORTABLE-MATRIX.json`](portable/tests/PORTABLE-MATRIX.json) · Guide: [`portable/README-PORTABLE.md`](portable/README-PORTABLE.md)

### 1. Portability Rules Enforced (`-std=c99 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off`)
- **Endianness-independent I/O:** all multi-byte reads/writes performed byte-by-byte (`hz_rd_*le` / `hz_wr_*le`), zero unaligned pointer casts.
- **Software FP16 & Rounding:** deterministic integer-bit `hz_f32_to_f16_rne`, `hz_f16_to_f32`, and `hz_rint_f32_to_i32` verified exhaustively across all `65,536` FP16 values and `4,009,216` FP32 cases.
- **No x87 / No implicit FMA:** `#pragma STDC FP_CONTRACT OFF` in every `.c` unit, `-msse2 -mfpmath=sse` on `i686`, exact warp reduction order preserved for Modo V.
- **Built-in universal I/O:** WAV / `WAVE_FORMAT_EXTENSIBLE` / RF64 (`> 4 GB`) for audio and Y4M (`C420`, `C422`, `C444`, `C420p10`, odd `W×H`) for video, with `-` (`stdin`/`stdout`) streaming support.

### 2. Independently Audited Results
- **Full 1,596-frame real video (`out/numb_tarot_vida_v12.hzv`, `720×1280`, streaming `--sha256-only`):**
  - Exact `yuv_sha256 = a418f8eb1944be53985595287ddec939487269633a03abf58963c649aaad0d70` matching the GPU/CUDA and v2.0 CPU reference!
  - Fresh independent `i686` 32-bit scalar build: `22.1 s` (~`72 FPS`, 1 thread, no GPU); `x86_64` scalar CLI: `76.29 FPS`; `wasm32-wasi` (Node 24): `57.88 FPS`.
- **Golden Video Matrix (`13/13` decode SHA-256 exact + `2/2` `HZVI` seek windows):** covers `Modo L` (`HZLG` v1.1 + `HZL2` v2.0 8/10-bit), `Modo V` (`HZVG` v1.1, `HZV2` v1.2, `HZV3` v2.0 8/10-bit), odd `321×181`, `4:2:2`, `4:4:4`, multi-cut, VFR, and embedded audio extraction (`HZAU`/`HZAT`).
- **Golden Audio Matrix (`22/22` decode SHA-256 exact):** covers `mono / stereo / 5.1 / 7.1` × `PCM16 / PCM24 / PCM32 / FLOAT32` × `16 / 44.1 / 48 / 96 kHz`, silence, multi-block seeking, IEEE-754 float edge cases (`-0.0`, `±Inf`, `NaN` payloads, subnormals), RF64 WAV, and legacy `.hz2` (`2/2` scalar C99 decode exact).
  - **Honest note on `.hza` container bytes:** compressed `HZAB` audio payload blocks are **byte-for-byte identical** to the Python/C11 reference across all tested formats (`PCM16/24/32/FLOAT32`, `1..8` channels), and both decoders produce bit-exact WAVs; the full `.hza` file differs only when the Python CLI adds the optional FFmpeg-derived `source_info` field inside the `HZAM` JSON metadata chunk.
- **Integrity & Fuzzing:** `48/48` 1-bit `CRC-32` tamper flips rejected per executed target (`24/24` audio + `24/24` video), `0` crashes on truncated/random fuzz inputs.

### 3. Multi-Target Build & Execution Matrix (Honest Status)

| Target | Endian | Compiled (`-Werror`) | Executed on Host | Result |
|---|---|:---:|:---:|---|
| `x86_64-windows` (`C99` & `C11`) | LE | Yes | Yes (native) | 100% SHA-256 PASS (`339 KB`) |
| `i686-windows` (32-bit SSE2) | LE | Yes | Yes (native) | 100% SHA-256 PASS (`334 KB`) |
| `wasm32-wasi` (Zig + Node 24) | LE | Yes | Yes (Node WASI) | 100% SHA-256 PASS (`1.88 MB`) |
| `aarch64-windows`, `armv7-windows` | LE | Yes | No (compile-only) | Clean 0-warning build |
| `aarch64-linux-musl`, `arm-linux-musleabihf` | LE | Yes | No (compile-only) | Static ARM binaries ready for Termux/Linux |
| `riscv64-linux-musl` | LE | Yes | No (compile-only) | Clean 0-warning build |
| `powerpc64-linux-musl`, `s390x-linux-musl` | **BE** | Yes | No (compile-only) | Clean 0-warning big-endian builds |
| `aarch64-macos`, `x86_64-macos` | LE | Yes (`-c`) | No (no macOS) | Clean 0-warning object builds |
| Android NDK / iOS Xcode | LE | Needs NDK/Xcode | No | `portable/android/` (CMake + JNI) & `portable/ios/` ready |
