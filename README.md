# HZV Universal Codec (`v2.1.0` — `libhz` Pure C99 + `v2.0.0` Universal Engine)

**[Experimental half-pixel motion](experiments/motion/README.md)** · The portable C99 CLI accepts
`--mode vhalf` for 8-bit 4:2:0 video. This opt-in HZVH format needs the new decoder.
The default is still `v20`.

**Google Colab** · [Connect with Google's CLI and check CPU/CUDA decoding on an A100 or H100](experiments/colab/README.md).

**Reproducible VIDA evaluation:** [Forge + Carta integration and commands](experiments/README.md),
[measured results, including regressions](docs/research/results/RESULTADOS.md),
and [bibliographic research](docs/research/HZV-LEGO-RESEARCH.md).
Encoder experiments are opt-in; the existing bitstream and default coding
decisions are preserved. Portable GCC/CI checks and Y4M frame-rate inheritance
are corrected independently of those flags.

> **[MIT + NO CLAUDE · MITNC-1.0](LICENSE)** — Miguel Elías Flores
>
> Esta licencia cubre únicamente el código y los escritos originales de mi exclusiva titularidad, salvo materiales con licencia propia. Excluye a Anthropic y a las partes definidas en la sección 2, incluido el uso para entrenamiento, evaluación y extracción de datos. Pido que se respete la autoría y se conserven los avisos de atribución.
>
> Se mantienen los permisos anteriores y las condiciones de terceros. Quedan fuera los materiales institucionales, de clientes y confidenciales, los datos personales, los medios y los pesos de modelos. [Licencia y avisos anteriores](LICENSE-Apache-2.0-previous.txt). [Origen de MITNC](https://github.com/the-shop/mitnc).
>
> **English.** This grant covers only original code and writing solely owned by Miguel Elías Flores unless separately licensed. Section 2 excludes Anthropic and related parties as defined there. Previous grants and third-party rights remain intact.


**Universal, patent-free Video + Audio Codec (`portable/` pure-C99 `libhz` + `hz` CLI for PC/ARM/Mobile/WASM + `HZA2` lossless `PCM16/24/32/Float32` `1..64ch` + 8/10-bit HDR & odd-resolution `2D-FWHT_256` video + multi-arch CUDA `sm_75/86/89/90` + bit-exact C11 CPU fallback + POSIX).**

[Earlier releases · Apache-2.0](LICENSE-Apache-2.0-previous.txt)
[![Release: v2.1.0](https://img.shields.io/badge/Release-v2.1.0-green.svg)](RELEASE-NOTES-v2.1.0.md)
[![Pure C99 libhz: Portable](https://img.shields.io/badge/libhz-Pure_C99_%7C_x64%2Fx86%2FARM%2FWASM-blue.svg)](portable/README-PORTABLE.md)
[![CUDA: 4 Arches (14/14, 0 spills)](https://img.shields.io/badge/CUDA-sm__75%2F86%2F89%2F90_%7C_14%2F14_0_spills-76b900.svg)](build/hzv_cuda_multiarch_compile.json)
[![Universal Suite v2.0: 15/15 Passed](https://img.shields.io/badge/Tests_v2.0-15%2F15_Passed-brightgreen.svg)](out/hzv_v20_universal_matrix.json)
[![CI: Linux / macOS ARM64 / Windows](https://img.shields.io/badge/CI-Linux_%7C_macOS_ARM64_%7C_Windows-informational.svg)](.github/workflows/ci.yml)

> **Co-Creator & Orchestrator:** **Miguel Elías Flores**  
> **Earlier releases:** Apache License 2.0 (`Copyright 2026 Miguel Elías Flores`)  
> **Portability:** Standalone Pure C99 (`portable/` `libhz` + `hz` CLI, zero GPU/Python/FFmpeg/SIMD/thread deps) · Windows (`.dll`), Linux (`libhzv_native.so`), macOS ARM64 (`libhzv_native.dylib`) · CUDA `sm_75/86/89/90` + PTX JIT + bit-exact C11/AVX2 CPU (`max_abs_pixel_diff == 0`)

## What's New in `v2.1.0` — `libhz` Portable Pure C99 (see [`RELEASE-NOTES-v2.1.0.md`](RELEASE-NOTES-v2.1.0.md) & [`portable/README-PORTABLE.md`](portable/README-PORTABLE.md))

- **Zero-Dependency Pure C99 (`portable/`):** Compiles cleanly with `-std=c99 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -DHZ_NO_THREADS` (byte-by-byte LE I/O, software FP16/RNE rounding, built-in WAV/RF64 & Y4M I/O, unified `hz` CLI).
- **Bit-Exact Verification Across Architectures:** Decodes the full 1,596-frame real video (`out/numb_tarot_vida_v12.hzv`) to exact `yuv_sha256 = a418f8eb...ad0d70` on `x86_64`, `i686` 32-bit, and `wasm32-wasi` (Node 24), plus `13/13` video vectors, `22/22` audio vectors (identical `HZAB` audio payloads + legacy `.hz2`), `48/48` `CRC-32` tamper flips rejected, and 0-warning cross-compilation for ARM64/ARMv7/RISC-V/PowerPC64/s390x big-endian (`portable/tests/PORTABLE-MATRIX.json`).
- **Mobile & Web Ready:** Android NDK CMake + JNI wrapper (`portable/android/`), iOS toolchain guide (`portable/ios/`), and WebAssembly WASI build/runner (`portable/wasm/`).

## What's New in `v2.0.0` (see [`RELEASE-NOTES-v2.0.0.md`](RELEASE-NOTES-v2.0.0.md))

- **Universal Video (`HZV3` / `HZL2`):** Any resolution (verified `1920x1080`, `720x1280`, `854x480`, `320x180`, **odd `321x181`**), `yuv420p`, `yuv422p`, `yuv444p`, **`yuv420p10le` (10-bit HDR)**, color/HDR metadata (`HZVM`), true VFR (`pts_us`), keyframe seeking (`HZVI` `--ss`/`--duration`), multi-track audio (`0..N` `HZA2`), SRT subtitles (`HZVS`), and streaming pipes (`-`).
- **Bit-Exact `CUDA == CPU` Parity (`--device auto|cuda|cpu`):** `max_abs_pixel_diff == 0` verified across `Modo V` **8-bit**, `Modo V` **10-bit**, and `FiberReconstructor` (`[MEDIDO]`).
- **Multi-Arch CUDA:** **`14/14` kernels, `0` spills** across `sm_75`, `sm_86`, `sm_89`, and `sm_90` + `494,176 B` PTX JIT ([`build/hzv_cuda_multiarch_compile.json`](build/hzv_cuda_multiarch_compile.json)).
- **Universal Lossless Audio (`HZA2` / `.hza`):** `PCM16`, `PCM24`, `PCM32`, and IEEE-754 **`FLOAT32`** (`-0.0f`, `Inf`, `qNaN`, subnormals), `1..64` channels (`mono`..`7.1`..`12ch`), 64-bit streaming (`> 4 GB`), `HZAI` seeking, `HZAM` tags/ReplayGain, universal restoration (`8..96 kHz`, 4 profiles, `0` clipping), and legacy `.hz2` decoding. Beats `FLAC` (`-5.85%` PCM16, `-3.31%` PCM24) and `WavPack` (`-17.99%` PCM16, `-7.29%` PCM24, `-5.12%` PCM32, `-5.96%` Float32) on real stereo music (`44.1 kHz`), with `FLAC`/`WavPack` faster in raw throughput (`[MEDIDO]`, [`out/hza_v20_audio_benchmark.json`](out/hza_v20_audio_benchmark.json)).
- **HZV Studio `v2.0.0` (4 tabs) + Drag-and-Drop Audio/Video:** New device selector (`Auto / GPU CUDA / CPU C11`), new **Tab 4: Audio Universal `.HZA`**, updated `HZV-Arrastrar-Video-Aqui.bat`, and new **`HZV-Arrastrar-Audio-Aqui.bat`** (all `.bat`/`.cmd` verified pure 7-bit ASCII).
- **100% Backward Compatible & Tamper-Proof:** `24/24` `HZL2`, `24/24` `HZV3`, `24/24` `HZA2` 1-bit `CRC-32` tamper attacks rejected; `.hzv v1.1`, `.hzv v1.2` (`1,596` frames), and `.hz2` verified.

---

### Previous `v1.2.0` Documentation (Preserved)

# HZV Video Codec (`v1.2.0`)

**Patent-free GPU Video Codec (`2D-FWHT_256` + `16x16` ME + 4-Subband FP16 Deadzone + C11 `BinRC` on CUDA `sm_75`), Multithreaded Lossless Container (`Modo L + HZ2`), and Bounded Fiber Restoration for Social-Media Video.**

[Earlier releases · Apache-2.0](LICENSE-Apache-2.0-previous.txt)
[![Version: 1.2.0](https://img.shields.io/badge/Version-1.2.0-green.svg)](pyproject.toml)
[![CUDA: sm_75 (11/11, 0 spills)](https://img.shields.io/badge/CUDA-sm__75_%7C_11%2F11_0_spills-76b900.svg)](build/hzv_sm75_compile.json)
[![Verification: 5/5 Passed](https://img.shields.io/badge/Tests-5%2F5_Passed-brightgreen.svg)](out/hzv_verification_report_v12.json)
[![Avalancha: P1 & P4 Pass](https://img.shields.io/badge/Avalancha-P1%20%26%20P4%20Pass%20(P2%2FP3%20Honest%20Fail)-orange.svg)](docs/VEREDICTO-AVALANCHA-HZV-V12.md)

> **Co-Creator & Orchestrator:** **Miguel Elías Flores**  
> **Earlier releases:** Apache License 2.0 (`Copyright 2026 Miguel Elías Flores`)  
> **Reference Platform:** Windows 10/11 · `NVIDIA GeForce GTX 1650` (Turing `sm_75`, 4 GB VRAM, 50 W) · C11 AVX2 + FMA (`Clang`) · Pure NumPy Python (`0` PyTorch imports)

Every metric in this README carries an epistemic tag following Pathfinder rigor:
- `[EXACTO]` — Mathematically proven, structurally verified in source/binary headers, or bit-exact (`SHA-256` match / `0` pixel diff).
- `[MEDIDO]` — Directly measured on this hardware from reproducible JSON logs in `out/` and `build/`.
- `[CONOCIDO]` — Known physical bound, platform limitation, or honest scope boundary.

---

## Plain-English / No-Code User Guide

You do **not** need to know programming, FFmpeg flags, or video engineering to use **HZV v1.2.0**.

### 1. One-Click Install (`INSTALAR-HZV.bat`)

1. Open the project folder (`hzv-video-codec-20261218`).
2. Double-click **`INSTALAR-HZV.bat`**.
3. It checks your Python environment, registers the `hzv` and `hzv-studio` commands offline, verifies your native GPU/CPU binaries (`hzv_native.dll`, `hzv_sm75.cubin`), checks FFmpeg, and optionally creates a Desktop shortcut to **HZV Studio**.  
   *(For automated/non-interactive checks: run `INSTALAR-HZV.bat --headless`.)*

### 2. Visual Window (`HZV-Studio.bat`)

Double-click **`HZV-Studio.bat`** to open **HZV Studio v1.2.0**, a dark, beginner-friendly desktop app (in clear Spanish, built with zero external dependencies on `tkinter` 8.6) with three guided tabs:

1. **1. Restaurar Video (Anti-Instagram)** — Pick an Instagram/TikTok/WhatsApp MP4, choose a quality preset:
   - `Equilibrado (recomendado)` -> `--profile balanced` (`qp = 14`, default)
   - `Maxima calidad` -> `--profile master` (`qp = 10`)
   - `Archivo ligero` -> `--profile compact` (`qp = 18`)
   Click Start to reduce blocky compression, clean chroma bleed, and gently restore muffled high-frequency audio without inventing fake details.
2. **2. Guardar en .HZV (v1.2 Streaming / Lossless)** — Pack any video + audio into a tamper-checked `.hzv` container using either:
   - **`Modo V v1.2 — Streaming GPU (ME 16x16 + BinRC)`** with clear one-click streaming presets:
     - `Streaming Compacto (~1.5 Mbps, q=45)` -> measured `1.32 Mbps`
     - `Streaming Web (~3.0 Mbps, q=65)` -> measured `2.99 Mbps`
     - `Streaming Balanceado (~4.3 Mbps, q=80 - Recomendado)` -> measured `4.29 Mbps` full video (`33.33 MB` incl. lossless `HZ2` audio)
     - `Alta Fidelidad (~7.5 Mbps, q=92)` -> measured `7.57 Mbps`
     - Plus fine slider `q = 10..100` (`Personalizado`)
   - **`Modo L (100% Lossless)`** (bit-for-bit identical archive, beating `FFV1 v3` in size and `HZ2` beating `FLAC` by `-19.03%`).
3. **3. Abrir .HZV (-> MP4 / WAV)** — Verify every `CRC-32` checksum automatically (including legacy `v1.1` `HZVG` files!) and extract a playable MP4 and/or bit-exact lossless WAV audio file.

### 3. Zero-Click Drag-and-Drop (`HZV-Arrastrar-Video-Aqui.bat`)

Just drag any file onto **`HZV-Arrastrar-Video-Aqui.bat`**:
- Drop a normal video (`.mp4`, `.mov`, `.mkv`) -> produces `*_HZV_Restaurado.mp4` (`balanced` profile).
- Drop an `.hzv` archive -> verifies `CRC-32` integrity and extracts `*_Decodificado.mp4` + `*_Audio.wav`.

### How HZV v1.2 Works — Explained Simply

Imagine your video as a giant mosaic built from **16x16 Lego plates** (`tiles`):
- **Copy what moved (`16x16` Motion Estimation):** Instead of redrawing every moving plate from scratch, HZV looks nearby (`[-16, +15]^2`) in the previous frame and says *"slide that exact plate 3 steps left."*
- **True zero means zero bits (`Deadzone`):** Flat noise near zero used to force a random `+`/`-` coin flip (1 full wasted bit per number — `~23.7 MB` across 1,596 frames!). HZV v1.2 snaps near-zero noise to exact `0` and sends **zero sign bits**, unlocking an **`8.77x` smaller file** than v1.1.
- **Smart scene-cut detector:** When the shot suddenly flips to a new Tarot card, HZV checks both motion-compensated difference and color histogram (`mc_mad + hist_L1_orig`). Result on the real video: **`37` true scene cuts** instead of `381` false alarms in v1.1.
- **Built-in wax seal (`CRC-32`):** Every header, video chunk (`HZV2`, `HZVG`, `HZLG`), and audio block (`HZAU`) carries a `CRC-32` seal. Flip even **1 single bit** and HZV catches and rejects it (`24/24` `HZLG` + `24/24` `HZV2` rejected `[MEDIDO]`).

---

## Visual Proofs (`docs/`)

![HZV SOTA Benchmark Dashboard v1.2.0](docs/hzv_proof_4_sota_benchmark.png)

- [`docs/hzv_proof_4_sota_benchmark.png`](docs/hzv_proof_4_sota_benchmark.png) — v1.2.0 SOTA benchmark dashboard (`1880x1580`)
- [`docs/hzv_proof_1_tarot_edges.png`](docs/hzv_proof_1_tarot_edges.png) — Tarot edge sharpness & bounded restoration proof
- [`docs/hzv_proof_2_lyrics_chroma.png`](docs/hzv_proof_2_lyrics_chroma.png) — Lyrics & chroma bleed cleanup proof
- [`docs/hzv_proof_3_audio_spectrogram.png`](docs/hzv_proof_3_audio_spectrogram.png) — Audio `LSD_high` restoration spectrogram proof
- [`docs/VEREDICTO-AVALANCHA-HZV-V12.md`](docs/VEREDICTO-AVALANCHA-HZV-V12.md) — Complete double-blind `/avalancha` scientific verdict (`A1..A3`, `B1..B3`, `P1..P4`)

---

## The Leap from `v1.1.0` to `v1.2.0` (`1,596` Real Frames `720x1280 @ 30 fps`) `[MEDIDO]`

Measured on the exact same vertical reference video (`53.20 s` video / `53.31 s` audio, `2,206,310,400 B` raw YUV + `9,383,936 B` raw PCM16), `--mode vida --vida-q 80`:

| Metric | `HZV v1.1.0` (`HZVG`, `gop=30`) | **`HZV v1.2.0` (`HZV2`, `gop=150`)** | Delta |
|---|---:|---:|---|
| Total `.hzv` file (incl. `4.80 MB` `HZ2`) | `292,255,820 B` (`292.26 MB`) | **`33,332,798 B` (`33.33 MB`)** | **`8.77x` smaller** |
| Video stream only | `287,457,742 B` (`7.68x` vs raw) | **`28,534,720 B` (`77.32x` vs raw)** | **`10.07x` smaller** |
| Video bitrate | `43.23 Mbps` (`1.563 bpp`) | **`4.29 Mbps` (`0.1552 bpp`)** | **`-90.07%`** |
| `HZ2` lossless audio | `4,798,026 B` (`1.96x` vs raw) | **`4,798,026 B` (`1.96x` vs raw)** | Bit-exact (`SHA-256`) |
| `PSNR_Y` pooled | `29.45 dB` | **`31.50 dB`** | **`+2.05 dB`** |
| `PSNR_Y` mean / **min frame** | `36.80` / `23.82 dB` | `31.67` / **`30.03 dB`** | **`+6.21 dB` min** |
| `PSNR_U / V` | `46.25 / 43.36 dB` | `39.26 / 38.14 dB` | Deadzone AC trade-off |
| Scene cuts / chunks | `381` / `435` | **`37` / `39`** | **`10.30x` fewer false cuts** |
| Closed-loop `max_abs_pixel_diff` | `0` | **`0`** (`closed_loop_sha256_exact: true`) | Exact |
| GPU encode / decode kernel FPS | `230.6` / `1,468.9 FPS` | `163.1` / **`1,647.0 FPS`** | **`+12.1%` decode** |
| End-to-end encode / decode FPS | `42.8` / `127.9 FPS` | **`48.7` (`1.62x RT`)** / `114.5 FPS` (`3.82x RT`) | Real-time on 50 W GPU |

`HZV2` substream byte breakdown (`28,534,720 B` video): `header+CRC = 7,020 B`, `tiers = 866,521 B`, `mv = 1,964,290 B`, `dc = 1,693,555 B`, `sb_scales = 1,835,029 B`, `ac = 22,167,213 B`.

---

## SOTA Comparison (`out/hzv_sota_comparison_v12.json`)

### Table A — Lossless Bit-Exact Video + Audio Archive (`150` real frames + `5.0 s` PCM16 = `208,242,000 B` raw) `[MEDIDO]`

| Codec / Container | Pixel Format / Audio | Total Bytes | Video Bytes | Ratio vs Raw (Total / Video) | Enc FPS | Dec FPS | Bit-Exact? (`max_diff`) | Built-in CRC-32? |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Raw YUV420p + PCM16** | `yuv420p` / `pcm_s16le` | `208,242,000` | `207,360,000` | `1.00x / 1.00x` | — | — | Yes (`0`) | No |
| **HuffYUV** (`huffyuv`) | `yuv422p` / `flac` | `150,987,438` | `150,508,268` | `1.38x / 1.38x` | `413.6` | `39.7` | **No** (`5`)* | No |
| **HuffYUV-FFV** (`ffvhuff`) | `yuv420p` / `flac` | `126,893,767` | `126,414,600` | `1.64x / 1.64x` | `621.3` | `38.3` | Yes (`0`) | No |
| **Ut Video** (`utvideo`) | `yuv420p` / `flac` | `113,984,182` | `113,505,108` | `1.83x / 1.83x` | `591.8` | `38.9` | Yes (`0`) | No |
| **FFV1 v3** (`-level 3`) | `yuv420p` / `flac` | `77,392,509` | `76,918,329` | `2.69x / 2.70x` | `158.5` | `37.0` | Yes (`0`) | Optional (`slicecrc`) |
| **HZV v1.2.0 Modo L + HZ2** | `yuv420p` / **`hz2_lossless`** | **`76,411,803`** | **`76,023,583`** | **`2.73x / 2.73x`** | `38.0` e2e (`61.4` C) | **`37.8`** e2e (`81.3` C) | **Yes (`SHA-256`, `0`)** | **Yes (`24/24` rejected)** |
| **AV1 Lossless** (`libaom -crf 0 -cpu-used 8`) | `yuv420p` / `flac` | `41,700,311` | `41,226,321` | `4.99x / 5.03x` | `4.3` | `34.7` | Yes (`0`) | No |
| **H.264 Lossless** (`libx264 -qp 0`) | `yuv420p` / `flac` | `39,931,852` | `39,458,175` | `5.21x / 5.26x` | `38.6` | `27.4` | Yes (`0`) | No |
| **HEVC Lossless** (`libx265 lossless=1`) | `yuv420p` / `flac` | `35,355,482` | `34,879,488` | `5.89x / 5.95x` | `9.2` | `35.1` | Yes (`0`) | No |

*FFmpeg's classic `huffyuv` requires `yuv422p`, causing `max_abs_diff = 5` against `yuv420p`. Third-party rows verified against identical input `SHA-256` (`48b9d60c...` / `282e6c8f...`).*

- **Lossless Audio (`5.0 s` stereo PCM16, `882,000 B` raw):** **`HZ2` = `388,168 B` (`2.272x`, `143.7/65.8 ms`, `SHA-256` exact, per-block CRC)** vs **`FLAC` = `479,387 B` (`1.840x`, `91.6/49.9 ms`)** — **`91,219 B` (`-19.03%`) smaller than FLAC** `[MEDIDO]`.

### Table B — Streaming Ladder (`1.3–7.6 Mbps`) & Mezzanine Comparison (`300` real frames, `10.0 s`) `[MEDIDO]`

| Codec | Audio | Video Mbps | Enc FPS (e2e / GPU) | Dec FPS (e2e / GPU) | `PSNR_Y` Pooled / Min (dB) | `SSIM_Y` | Cuts | CRC-32? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **MJPEG** (`q=3`) | `pcm_s16le` | `43.19` | `555.0` | `53.1` | `41.57 / 40.30` | `0.9865` | — | No |
| **Apple ProRes 422** | `pcm_s16le` | `75.99` | `35.2` | `50.5` | `42.81 / 39.67` | `0.9936` | — | No |
| **H.264 / AVC** (`x264 crf=18`) | `aac_128k` | `3.76` | `90.0` | `56.7` | `43.42 / 38.79` | `0.9927` | — | No |
| **H.265 / HEVC** (`x265 crf=20`) | `aac_128k` | `3.51` | `38.3` | `57.7` | `42.14 / 38.52` | `0.9904` | — | No |
| **HEVC NVENC** (`p5 qp=20`) | `aac_128k` | `9.71` | `384.3` | `59.3` | `43.79 / 42.22` | `0.9916` | — | No |
| **VP9** (`libvpx crf=24`) | `libopus_96k` | `5.99` | `15.7` | `59.7` | `42.18 / 38.60` | `0.9886` | — | No |
| **SVT-AV1** (`crf=24 p6`) | `libopus_96k` | `5.20` | `62.8` | `58.0` | `41.85 / 37.99` | `0.9890` | — | No |
| **HZV v1.1 Legacy** (`q=80 g30`) | **`hz2_lossless`** | `54.53` | `47.2` / `480.4` | `56.5` / `2,281.0` | `28.33 / 25.26` | `0.8435` | `110` | **Yes** |
| **HZV v1.2.0 `q=45`** (`g150`) | **`hz2_lossless`** | **`1.32`** | `50.7` / `220.3` | **`122.6` / `2,556.5`** | `27.29 / 25.28` | `0.8024` | **`3`** | **Yes** |
| **HZV v1.2.0 `q=65`** (`g150`) | **`hz2_lossless`** | **`2.99`** | `50.4` / `216.9` | **`110.7` / `2,505.2`** | `29.59 / 27.98` | `0.8641` | **`3`** | **Yes** |
| **HZV v1.2.0 `q=80` (def)** | **`hz2_lossless`** | **`5.06`** | `48.2` / `214.2` | **`102.3` / `2,356.1`** | **`31.46 / 30.16`** | `0.8924` | **`3`** | **Yes** |
| **HZV v1.2.0 `q=92`** (`g150`) | **`hz2_lossless`** | **`7.57`** | `46.2` / `213.4` | **`100.5` / `2,460.8`** | **`33.04 / 31.96`** | `0.9150` | **`3`** | **Yes** |

*Every HZV v1.2.0 ladder point verified `max_abs_pixel_diff == 0` and `closed_loop_sha256_exact == true`. Clean third-party decode timings exclude CPU SSIM scoring overhead.*

### Table C — Anti-Instagram Restoration (`R > 0%`) vs Generational Loss (`R < 0%`) (`Test A`, `90` frames) `[MEDIDO]`

| Pipeline | Audio Codec | `PSNR Y / U / V` (dB) | `SSIM_Y` | `R_video_Y` (%) | `R_chroma_UV` (%) | `LSD_high` (dB) | Lag |
|---|---|---:|---:|---:|---:|---:|---:|
| **Instagram Sim (baseline)** | `aac_58k` | `37.68 / 47.11 / 47.70` | `0.93388` | `0.00%` | `0.00%` | `17.72` | `0` |
| **H.264 transcode** (`x264 crf=18`) | `aac_128k` | `37.43 / 46.77 / 47.42` | `0.93128` | **`-5.84%`** | **`-7.43%`** | `17.63` | `0` |
| **HEVC transcode** (`x265 crf=20`) | `aac_128k` | `37.26 / 46.97 / 47.54` | `0.92247` | **`-10.19%`** | **`-3.45%`** | `17.63` | `0` |
| **SVT-AV1 transcode** (`crf=22 p6`) | `libopus_96k` | `37.42 / 46.96 / 47.43` | `0.92474` | **`-6.14%`** | **`-4.96%`** | `17.92` | `0` |
| **HZV v1.2.0 Direct** (`sm_75 + DSP`) | `dsp_lossless_pcm` | **`37.72 / 47.82 / 48.18`** | **`0.93400`** | **`+0.87%`** | **`+12.87%`** | **`14.41`** | `0` |
| **HZV v1.2.0 MP4 e2e** (`qp=4`) | `hzv_mp4_audio` | **`37.71 / 47.68 / 48.03`** | `0.93374` | **`+0.69%`** | **`+9.93%`** | **`14.40`** | `0` |

*(In `out/hzv_verification_report_v12.json` Test 3, direct restoration recorded `R_video_Y = +0.88%`, `R_chroma_UV = +13.01%`, `LSD_high = 17.72 -> 14.41 dB`.)*

---

## Honest Scientific Scope & `/avalancha` Double-Blind Verdict `[CONOCIDO]`

Full audit in [`docs/VEREDICTO-AVALANCHA-HZV-V12.md`](docs/VEREDICTO-AVALANCHA-HZV-V12.md) (6 isolated black boxes: `A1..A3`, `B1..B3`; sealed SHA-256 orchestrator prediction `c48a3118...68c958`):
- **`P1` (`ΔPSNR_Y >= +2.50 dB` with `16x16` ME in `A1..A3`):** **`CUMPLE` (`3/3`: `+4.59`, `+4.45`, `+4.75 dB`)**.
- **`P2` (Naive vs MC+Hist `I-frame` cut reduction `>= 50%` on `360p` clip):** **`FALLA`** *(2x2 spatial smoothing lowered naive triggers to `3/120`, yielding `3 -> 2 = -33.3%`, though with `0` false positives across `3/3` boxes)*.
- **`P3` (`>= 1.65x` compression on `v1.1` non-deadzone symbols):** **`FALLA`** *(all 3 boxes converged to `1.470x – 1.487x`, proving the `1.000 bpc` Shannon entropy wall on sign bits without a `0.0` level — the exact discovery that motivated v1.2's deadzone quantizer!)*.
- **`P4` (`v1.2.0` on full `1,596` frames: `<= 6.00 Mbps`, `<= 46 MB`, `PSNR_Y >= 30 dB`, `0` drift):** **`CUMPLE`** *(`4.29 Mbps`, `33.33 MB`, `31.50 dB` pooled, `30.03 dB` min, `0` drift)*.

**Honest gap vs mature standards:** At `~3.5–5.2 Mbps`, `x264`, `x265`, `VP9`, and `SVT-AV1` still achieve roughly **`+10–12 dB` higher `PSNR_Y`** (`41.9–43.4 dB` vs `31.5 dB` pooled) thanks to sub-pixel motion vectors, B-frames, deblocking loop filters, and decades of RD tuning. Where **HZV v1.2.0** excels today: patent-free `2D-FWHT_256` algebra, `0`-spill Turing warp decode (`1,647–2,556 FPS` GPU), exact `0`-drift closed loop, anti-Instagram restoration (`R > 0%`), `Modo L` beating `FFV1 v3`, `HZ2` beating `FLAC` (`-19.03%`), and mandatory `CRC-32` tamper detection.

---

## Developer & Bit-Level Technical Reference

### Build & Verify

```powershell
# Rebuild build\hzv_native.dll (Clang C11 AVX2+FMA) and build\hzv_sm75.cubin (NVRTC + ptxas sm_75)
scripts\build_native.bat

# Editable offline install (registers hzv.exe & hzv-studio.exe)
uv pip install -e . --no-deps --no-build-isolation --offline --python <path\to\python.exe>

# Run full verification suite (Tests 1-5 -> out\hzv_verification_report_v12.json)
build\hzv.cmd verify

# GUI self-check (no CUDA context reserved)
hzv-studio.exe --self-check
```

### `hzv` CLI Quick Reference

```powershell
# 1. Restore social-media video -> MP4 (master=qp10, balanced=qp14 [default], compact=qp18)
hzv reconstruct input.mp4 restored.mp4 --profile balanced

# 2. Encode to HZV v1.2.0 (mode=vida uses HZV_MODE_V12=3 / HZV2 chunks, default gop=150)
hzv encode input.mp4 archive_v12.hzv --mode vida --vida-q 80 --gop 150
hzv encode input.mp4 archive_lossless.hzv --mode lossless
hzv encode input.mp4 legacy_v11.hzv --mode vida-v11 --vida-q 80 --gop 30

# 3. Decode & verify CRC-32 (supports HZV2, HZVG v1.1, and HZLG lossless)
hzv decode archive_v12.hzv --out-mp4 decoded.mp4 --out-wav audio.wav
hzv decode archive_v12.hzv   # integrity & SHA-256 verification only

# 4. Run full v1.2.0 benchmark (writes out\numb_tarot_vida_v12.hzv & out\hzv_full_benchmark_v12.json)
hzv bench path\to\reference.mp4 --out-dir out --vida-q 80 --gop 150
```

### Container & Kernel Architecture (`HZV1` / `HZV2`) `[EXACTO]`

- **52-byte global header (`<4sBBBBIIIIIIHHIQ` + `<I` CRC-32):**
  - `mode = 1` (`HZV_MODE_L`, chunk magic `b"HZLG"`), `mode = 2` (`HZV_MODE_V`, legacy v1.1 `b"HZVG"`), **`mode = 3` (`HZV_MODE_V12`, v1.2.0 `b"HZV2"`)**, audio chunk `b"HZAU"` (`HZ2` lossless).
  - Universal `mode=3` padding aligned to multiples of `32` (`720x1280 -> 736x1280`, cropped back to `(w, h)` on decode with `0` drift).
- **11/11 CUDA `sm_75` kernels (`build/hzv_sm75_compile.json`, `205,280 B` cubin, `zero_spills = true`):**
  - v1.2 new kernels: `hzv_modev12_me_plane_sm75` (`53` reg, `9,216 B` smem), `hzv_modev12_encode_plane_sm75` (`101` reg), `hzv_modev12_decode_plane_sm75` (`38` reg).
  - v1.1/v1.0 kernels preserved for backward compatibility and restoration: `hzv_modev_decode_plane_sm75`, `hzv_modev_quant_recon_plane_sm75`, `hzv_modev_analyze_plane_sm75`, `hzv_chroma_guided_420_sm75`, `hzv_temporal_blend_luma_sm75`, `hzv_fwht256_restore_luma_pass_sm75`, `hzv_deblock8x8_horiz_sm75`, `hzv_deblock8x8_vert_sm75`.
- **v1.2 Entropy Coder (`src/hzv_v12_entropy.h` / `src/hzv_v12_entropy.c`):**
  - Division-free binary range coder (`RcEnc`/`RcDec`) over 6 substreams: `(W,N,T)`-contextualized `tiers` (`T0..T5`), motion vectors (`0, W, N, T, median3+res`), `MED 2D`/`is_eq_T` DC, active sub-band mask + MTF/delta FP16 scales (`B0..B3`), contextualized deadzone magnitudes `mag in {0..4}`, and raw sign bits **emitted solely when `mag > 0`**, sealed with IEEE 802.3 `CRC-32`.

*(For the complete Spanish technical report, see [`INFORME-HZV.md`](INFORME-HZV.md). Release highlights: [`RELEASE-NOTES-v1.2.0.md`](RELEASE-NOTES-v1.2.0.md). Attribution: [`AUTHORS.md`](AUTHORS.md) & [`CITATION.cff`](CITATION.cff).)*
