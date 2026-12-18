# Authors & Attribution — HZV Universal Codec

## Co-Creator & Orchestrator

- **Miguel Elías Flores** — *Co-Creator & Orchestrator*
  - Concept, architecture direction, product requirements, scientific validation standards, experimental governance, and release curation for **HZV v2.0.0** (`HZ-Video + VIDA Forge v2.0 + ANTIVIDA + HZA2 Universal Audio`).

## License

All original source code, documentation, and packaging artifacts in this repository are released under the **Apache License 2.0** (`Copyright 2026 Miguel Elías Flores`). See [`LICENSE`](LICENSE) for full terms.

## Core Architecture & Engineering

- **HZV v2.0 Video Engine (`src/hzv_engine.py`, `src/hzv_native.c`, `src/hzv_cpu_v20.c`, `src/hzv_v12_entropy.c`, `kernels/hzv_sm75.cu`)**:
  - Universal resolutions (including non-multiples and odd dimensions like `321x181`), pixel formats `yuv420p`, `yuv422p`, `yuv444p`, and `yuv420p10le` (10-bit HDR), color/HDR metadata (`HZVM`), true VFR (`pts_us`), keyframe seeking (`HZVI`), subtitles (`HZVS`), and streaming pipes (`-`).
  - Patent-free `2D-FWHT_256` GPU compression (multi-arch CUDA `sm_75`, `sm_86`, `sm_89`, `sm_90`, 14/14 kernels, 0 spills + PTX JIT) with bit-exact C11/AVX2 CPU fallback (`max_abs_pixel_diff == 0` vs CUDA in both 8-bit and 10-bit).
  - Multithreaded universal lossless `Modo L` (`HZL2`, 8-bit & 10-bit) + full backward compatibility with `v1.1` (`HZLG` / `HZVG`) and `v1.2` (`HZV2`).
- **HZA2 Universal Lossless Audio (`src/hz_audio/hza_universal.c`, `src/hzv_audio_cli.py`, `src/hzv_audio_restore.py`)**:
  - Bit-exact lossless compression for `PCM16`, `PCM24`, `PCM32`, and IEEE-754 `FLOAT32` (handling `-0.0f`, `Inf`, `qNaN`, subnormals), `1..64` channels (Mono, Stereo, 2.1, 5.1, 7.1, arbitrary N), 64-bit streaming container (`> 4 GB`), `HZAI` seek table, `HZAM` JSON tags + ReplayGain/loudness, per-block `CRC-32`, legacy `.hz2` decoding, and multi-SR/multichannel restoration (`8..96 kHz`, 4 profiles).
- **HZV Studio v2.0 (`src/hzv_gui.py`) & Cross-Platform Tooling**:
  - Zero-dependency desktop GUI in Spanish (`tkinter` 8.6) with 4 tabs (Video Restore, Universal `.HZV` Video, Open/Seek `.HZV`, Universal `.HZA` Audio) and device selector (`Auto / GPU CUDA / CPU C11`).
  - Pure 7-bit ASCII Windows drag-and-drop launchers (`HZV-Arrastrar-Video-Aqui.bat`, `HZV-Arrastrar-Audio-Aqui.bat`), POSIX native build script (`scripts/build_native.sh`), and multi-OS CI (`ubuntu-latest`, `macos-latest`, `windows-latest`).

## Acknowledgments & Toolchain

- **NumPy** and **Python standard library** (`tkinter`, `ctypes`, `threading`, `subprocess`, `json`).
- **FFmpeg / FFprobe** (external mux/demux and comparative codec evaluation against FLAC / WavPack / FFV1 / H.264 / HEVC / AV1).
- **LLVM / Clang / GCC** for portable C11 native library builds (`Win32` `.dll`, `Linux` `.so`, `macOS` `.dylib`, `pthreads`).
- **NVIDIA CUDA Driver API (`nvcuda.dll`), NVRTC, and `ptxas`** for multi-arch cubin/PTX compilation and execution.
