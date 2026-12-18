# Release Notes — HZV Universal Codec `v2.0.0`

**Co-Creator & Orchestrator:** **Miguel Elías Flores**  
**License:** `Apache-2.0` (`Copyright 2026 Miguel Elías Flores`)  
**Release Date:** `2026-12-18`

**HZV `v2.0.0`** promotes HZV from a Windows/Turing GPU prototype into a **universal, cross-platform video + audio codec** with bit-exact `CUDA == CPU` parity, `10-bit HDR` and odd-resolution support, `HZA2` universal lossless audio (`PCM16/24/32/IEEE-754 Float32`, `1..64` channels), POSIX portability (`Linux` / `macOS` / `Windows`), and `HZV Studio v2.0`.

---

## Highlights & Verified Metrics

Every figure below carries strict epistemic provenance (`[EXACTO]` / `[MEDIDO]` / `[CONOCIDO]`) from [`out/hzv_v20_universal_matrix.json`](out/hzv_v20_universal_matrix.json), [`out/hza_v20_audio_benchmark.json`](out/hza_v20_audio_benchmark.json), and [`build/hzv_cuda_multiarch_compile.json`](build/hzv_cuda_multiarch_compile.json).

### 1. Universal Video (`HZV3` / `HZL2`) `[EXACTO]` `[MEDIDO]`
- **Any resolution & chroma format:** Verified `1920x1080`, `720x1280` (real video), `854x480`, `320x180`, **odd `321x181`**, `yuv420p`, `yuv422p`, `yuv444p`, and **`yuv420p10le` (10-bit HDR)** (`8/8` cases: `Modo L` `SHA-256` bit-exact AND `Modo V` closed-loop exact).
- **Color/HDR metadata (`HZVM`):** Verified exact preservation of `color_primaries=bt2020`, `color_trc=smpte2084`, `colorspace=bt2020nc`, `color_range=tv`, and `sar=4:3` (plus `rotation`).
- **True VFR (`pts_us`):** Verified `is_vfr` detection & `HZVM` storage with exact `0..1,166,000 us` endpoints (`[CONOCIDO]`: decoded MKV remux reports `mkv_out_is_vfr=false` when re-encoded via rawvideo pipe).
- **Instant keyframe seeking (`HZVI`):** Verified `--ss` / `--duration` skipping GOPs (`3` GOPs, `1` skipped, `15/45` frames, exact `SHA-256` slice match).
- **Multi-track audio (`0, 1, 2` `HZA2` tracks) + SRT subtitles (`HZVS`) + Pipe `stdin`/`stdout` (`-`):** All verified `PASS` (`518,400 B` -> `132,221 B` -> `518,400 B`, `SHA-256` exact).
- **Multi-scene detection:** Static, fast motion, fine text, and multiple cuts (`2` true cuts -> `3` `HZV3` chunks) all `PASS`.

### 2. Bit-Exact `CUDA == CPU` Parity & Multi-Arch CUDA `[EXACTO]` `[MEDIDO]`
- **Cross-device parity (`--device auto|cuda|cpu`):**
  - `Modo V` **8-bit (`320x180`)**: `CUDA->CPU = 0`, `CPU->CUDA = 0`, `CUDA_enc vs CPU_enc = 0` (`max_abs_pixel_diff == 0`).
  - `Modo V` **10-bit (`320x180`)**: `CUDA->CPU = 0`, `CPU->CUDA = 0`, `CUDA_enc vs CPU_enc = 0` (`max_abs_pixel_diff == 0`).
  - **`FiberReconstructor`**: `max_abs_diff Y = 0, U = 0, V = 0`.
- **Multi-arch CUDA (`14/14` kernels, `0` spills across all 4 targets):**
  - `sm_75` (`297,952 B` cubin, max 105 regs, 0 spills)
  - `sm_86` (`290,144 B` cubin, max 105 regs, 0 spills)
  - `sm_89` (`290,016 B` cubin, max 105 regs, 0 spills)
  - `sm_90` (`301,880 B` cubin, max 106 regs, 0 spills)
  - Plus `494,176 B` PTX for JIT execution on RTX 30/40/50.

### 3. Universal Lossless Audio Codec (`HZA2` / `.hza`) `[MEDIDO]`
Real music (`44.1 kHz`, stereo, `53.3 s`, `SHA-256` bit-exact) vs `FLAC` and `WavPack`:

| Format | Raw Size | **`HZA2` (`.hza`)** | Ratio | vs `FLAC` | vs `WavPack` |
|---|---:|---:|---:|---:|---:|
| `PCM16` | `9,383,936 B` | **`5,400,855 B`** | `1.7375x` | **`-5.85%`** (`5,736,546 B`) | **`-17.99%`** (`6,585,231 B`) |
| `PCM24` | `14,075,904 B` | **`10,064,151 B`** | `1.3986x` | **`-3.31%`** (`10,408,946 B`) | **`-7.29%`** (`10,855,123 B`) |
| `PCM32` | `18,767,872 B` | **`14,754,484 B`** | `1.2720x` | N/A *(unsupported)* | **`-5.12%`** (`15,551,355 B`) |
| `FLOAT32` | `18,767,872 B` | **`12,553,847 B`** | `1.4950x` | N/A *(unsupported)* | **`-5.96%`** (`13,349,195 B`) |

- `[CONOCIDO]` Honest speed trade-off: `FLAC`/`WavPack` remain faster in raw throughput (`FLAC` `71.4–95.1 MB/s` enc / `114.9–143.8 MB/s` dec vs `HZA2` `29.6–48.6 MB/s` enc / `49.6–72.9 MB/s` dec on CPU).
- **Additional `HZA2` verified capabilities:** `1..64` channels (`mono`, `stereo`, `2.1`, `5.1`, `7.1`, `12ch`), `16/44.1/48/96 kHz`, IEEE-754 edge cases (`-0.0f`, `+0.0f`, `+/-Inf`, `+/-qNaN`, subnormals), `180 s` (`264` blocks) 64-bit streaming (`> 4 GB` ready), `HZAI` seeking (`17.1 ms`, `65/72` blocks skipped), `HZAM` JSON tags + ReplayGain/loudness, and universal restoration (`8..96 kHz`, 4 profiles, `0` clipping, `0` silence leak).

### 4. Integrity & 100% Backward Compatibility `[EXACTO]` `[MEDIDO]`
- `CRC-32` 1-bit tamper attacks rejected: **`24/24` `HZL2`**, **`24/24` `HZV3`**, **`24/24` `HZA2`**.
- Backward compatibility verified `5/5`: `.hzv v1.1` (`HZLG` + `HZVG` + `numb_tarot_vida.hzv` header), full `1,596`-frame CUDA decode of `.hzv v1.2` (`numb_tarot_vida_v12.hzv` `HZV2`), and legacy `.hz2`.

### 5. UX, Drag-and-Drop & Multi-OS CI
- **HZV Studio `v2.0.0`** (`src/hzv_gui.py`): 4 guided tabs (Restore Video, Universal `.HZV`, Open/Seek `.HZV`, Universal `.HZA` Audio) + device selector (`Automatico / GPU NVIDIA CUDA / Solo CPU C11`).
- **Pure 7-bit ASCII Drag-and-Drop:** `HZV-Arrastrar-Video-Aqui.bat` + new `HZV-Arrastrar-Audio-Aqui.bat` (`6/6` `.bat`/`.cmd` verified `non_ascii == 0`).
- **Cross-Platform CI (`.github/workflows/ci.yml`):** `ubuntu-latest`, `macos-latest`, and `windows-latest` compiling C11 (`scripts/build_native.sh` / Clang) and running CPU-only functional tests (`321x181` video + `HZA2` `5.1` `PCM24`/`FLOAT32` + `CRC-32` tamper checks).
- **Safe Publish Script:** `scripts/PUBLISH-GITHUB-V2.ps1` (supports `-DryRun`; never auto-pushes).
