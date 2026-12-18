# Authors & Attribution — HZV Video Codec

## Co-Creator & Orchestrator

- **Miguel Elías Flores** — *Co-Creator & Orchestrator*
  - Concept, architecture direction, product requirements, scientific validation standards, experimental governance, and release curation for HZV v1.2.0 (`HZ-Video + VIDA Forge v1.2 + ANTIVIDA + HZ2 Audio`).

## License

All original source code, documentation, and packaging artifacts in this repository are released under the **Apache License 2.0** (`Copyright 2026 Miguel Elías Flores`). See [`LICENSE`](LICENSE) for full terms.

## Core Architecture & Engineering

- **HZV Engine (`src/hzv_engine.py`, `src/hzv_native.c`, `src/hzv_v12_entropy.c`, `kernels/hzv_sm75.cu`)**: Integrates patent-free `2D-FWHT_256` GPU compression (`sm_75`, 11/11 kernels, 0 spills), `16x16` integer motion estimation + Lagrangian RDO, 4-subband FP16 deadzone quantization, C11 division-free binary range coding (`BinRC`), multithreaded lossless `SKIP + MED + Rice` video coding (`Modo L`), bounded fiber restoration for social-media video/audio, and end-to-end `CRC-32` container protection (`HZV1` / `HZV2` / `HZVG`).
- **HZ2 Lossless Audio (`src/hz_audio/`)**: Mid/Side decorrelation, prefiltering, LPC-32, NLMS residual coding, range coding, and `CRC-32` integrity verification.
- **HZV Studio (`src/hzv_gui.py`) & Installer (`INSTALAR-HZV.bat`, `scripts/install_hzv.ps1`)**: Zero-dependency desktop GUI in Spanish (`tkinter` 8.6), CLI entry points (`hzv`, `hzv-studio`), drag-and-drop launcher, and reproducible native build script (`scripts/build_native.bat`).

## Acknowledgments & Toolchain

HZV builds cleanly upon standard open tools and prior local research:

- **NumPy** (array operations) and **Python standard library** (`tkinter`, `ctypes`, `threading`, `subprocess`, `json`).
- **FFmpeg / FFprobe** (external mux/demux and comparative codec evaluation).
- **LLVM / Clang (llvm-mingw)** for C11 native DLL builds (`-mavx2 -mfma`).
- **NVIDIA CUDA Driver API (`nvcuda.dll`), NVRTC, and `ptxas`** for `sm_75` cubin compilation and execution.
