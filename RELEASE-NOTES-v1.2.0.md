# HZV Video Codec v1.2.0 — Release Notes

**Co-Creator & Orchestrator:** **Miguel Elías Flores**  
**License:** Apache License 2.0 (`Copyright 2026 Miguel Elías Flores`)  
**Release Date:** `2026-12-18`  
**Reference Hardware:** `NVIDIA GeForce GTX 1650` (Turing `sm_75`, 4 GB VRAM, 50 W) · C11 AVX2 + FMA (`Clang`) · Pure NumPy (`0` PyTorch imports)

---

## Executive Summary (English)

**HZV v1.2.0 (`HZV_MODE_V12 = 3`, chunk magic `HZV2`)** is a major architectural leap for our patent-free, tamper-checked GPU video + lossless audio codec, driven by a double-blind `/avalancha` scientific campaign (6 isolated black-box experiments: `A1..A3` and `B1..B3`).

- **8.77x Smaller Full File / 10.08x Smaller Video vs `v1.1`:** On the real 1,596-frame vertical video (`720x1280`, `30 fps`, `53.20 s`), total `.hzv` size dropped from **`292.26 MB` (`43.23 Mbps`)** to **`33.33 MB` (`33,332,798 B` incl. `4.80 MB` lossless `HZ2` audio; `4.29 Mbps` video, `0.1552 bpp`)**.
- **Higher Quality Across Every Metric:** `PSNR_Y` jumped from `29.45 dB` pooled (`23.82 dB` min) to **`31.50 dB` pooled (`31.67 dB` mean, `30.03 dB` min, `U = 39.26 dB`, `V = 38.14 dB`)** — **`+2.05 dB` pooled** and **`+6.21 dB` minimum frame**.
- **Zero Spills & Warp-Speed Decode:** **`11/11` CUDA `sm_75` kernels** compile with **`0` stack bytes, `0` spill stores, `0` spill loads** (`build/hzv_sm75_compile.json`). Real decode throughput: **`1,647.0 FPS` GPU kernel (`114.5 FPS` / `3.82x RT` end-to-end)**; encode: **`163.1 FPS` GPU kernel (`48.7 FPS` / `1.62x RT` end-to-end)**.
- **Zero Drift & Tamper-Checked:** Closed-loop `max_abs_pixel_diff == 0` (`SHA-256` exact match between encoder in-loop reference and standalone decoder), `24/24` simulated 1-bit `CRC-32` flips rejected on `HZV2`, and `100%` backward compatibility decoding legacy `v1.1` (`HZVG`) archives.
- **Unchanged Core Strengths:** `Modo L` (`76.02 MB`, `2.73x`) still beats archival standard `FFV1 v3` (`76.92 MB`, `2.70x`), `HZ2` lossless audio (`388,168 B`) still beats `FLAC` (`479,387 B`) by **`-19.03%`**, and bounded fiber restoration (`Test A`) remains the only pipeline tested with positive `R_video_Y` and `R_chroma_UV` vs generational loss in `x264`/`x265`/`SVT-AV1`.
- **Attribution:** Conceived, directed, scientifically governed, and curated by **Miguel Elías Flores** (*Co-Creator & Orchestrator*), released openly under **Apache-2.0**.

---

## Notas de Lanzamiento (Español)

### ¿Qué cambia en `HZV v1.2.0` (`HZV_MODE_V12 = 3`, chunks `HZV2`)?

Los 3 avances estructurales descubiertos por consenso `3/3` en la batería doble ciego `/avalancha` (`docs/VEREDICTO-AVALANCHA-HZV-V12.md`) fueron integrados en `CUDA sm_75` + `C11 AVX2`:

1. **Compensación de Movimiento `16x16` entera (`[-16, +15]^2`) + RDO Lagrangiano (`J = SSE + lambda * R_est`):**
   - Kernels dedicados `hzv_modev12_me_plane_sm75` (`53` reg, `9,216 B` smem, `0` spills), `hzv_modev12_encode_plane_sm75` (`101` reg, `0` spills) y `hzv_modev12_decode_plane_sm75` (`38` reg, `0` spills).
   - Evalúa 6 tiers por tesela `16x16`: `T0 SKIP_ZERO`, `T1 MV_ONLY`, `T2 DC_MV`, `T3 LF16`, `T4 MF64`, `T5 FULL256`, con padding alineado a múltiplos de `32` (`720x1280 -> 736x1280`) y recorte exacto al decodificar (`0` deriva).
2. **Cuantizador simétrico de 9 niveles con *deadzone* exacto en `0.0` + 4 sub-bandas diádicas FP16:**
   - Rompe la barrera física de entropía de Shannon de `1.000 bit/coef` del signo descubierta en las cajas `B1..B3`: `mag == 0` reconstruye `0.0f` exacto y **emite `0` bits de signo**.
   - 4 sub-bandas de secuenciamiento `2D-FWHT_256` (`B0: 2x2\DC`, `B1: 4x4\2x2`, `B2: 8x8\4x4`, `B3: 16x16\8x8`) cada una con escala IEEE-754 **FP16** propia (o nula).
   - Codificador de rango binario libre de divisiones (`RcEnc`/`RcDec`) en C11 (`src/hzv_v12_entropy.c`) con contextos espaciales/temporales `(W,N,T)`, predicción `MED 2D` y `CRC-32` IEEE 802.3 obligatorio.
3. **Detector de corte de escena invariante a movimiento (`mc_mad + hist_L1_orig`):**
   - Elimina falsos `I-frames` en paneos rápidos: en los `1,596` cuadros reales pasa de **`381` cortes (`435` chunks `HZVG` en `v1.1`)** a **`37` cortes reales (`39` chunks `HZV2` en `v1.2`)**.

### Resultados Principales (`1,596` cuadros `720x1280 @ 30 fps`, `--mode vida --vida-q 80 --gop 150`)

| Métrica | `HZV v1.1.0` (`HZVG`) | **`HZV v1.2.0` (`HZV2`)** | Mejora |
|---|---:|---:|---|
| Tamaño total `.hzv` (incl. `4.80 MB` `HZ2`) | `292.26 MB` | **`33.33 MB`** (`33,332,798 B`) | **`8.77x` menor** |
| Solo video | `287.46 MB` (`7.68x` vs raw) | **`28.53 MB` (`77.32x` vs raw)** | **`10.08x` menor** |
| Bitrate de video | `43.23 Mbps` (`1.563 bpp`) | **`4.29 Mbps` (`0.1552 bpp`)** | **`-90.07%`** |
| `PSNR_Y` acumulado (pooled) | `29.45 dB` | **`31.50 dB`** | **`+2.05 dB`** |
| `PSNR_Y` mínimo por cuadro | `23.82 dB` | **`30.03 dB`** | **`+6.21 dB`** |
| Cortes detectados / Chunks | `381` / `435` | **`37` / `39`** | **`-90.3%` falsos cortes** |
| Deriva `max_abs_pixel_diff` | `0` | **`0`** (`SHA-256` exacto) | Exacto |
| Decodificación GPU kernel | `1,468.9 FPS` | **`1,647.0 FPS`** (`114.5 FPS` e2e) | **`+12.1%`** |
| Integridad `CRC-32` | `24/24` rechazados | **`24/24` rechazados** | Verificado |

### Veredicto Científico Honesto `/avalancha` (`P1..P4`)

- **`P1` (`ΔPSNR_Y >= +2.50 dB` con ME `16x16` en `A1..A3`): `CUMPLE` (`3/3`: `+4.59`, `+4.45`, `+4.75 dB`)**
- **`P2` (Reducción `I-frames` `>= 50%` en sub-clip `360p`): `FALLA`** *(suavizado `2x2` hizo que el detector ingenuo disparara solo `3/120`, dando `3 -> 2 = -33.3%`, aunque con `0` falsos positivos en `3/3` cajas)*
- **`P3` (Factor `>= 1.65x` en símbolos `v1.1` sin deadzone): `FALLA`** *(convergencia `3/3` en `1.470x – 1.487x` por el techo físico de Shannon de `1.000 bpc` en signos sin nivel `0.0`)*
- **`P4` (Integración `v1.2.0` en `1,596` cuadros: `<= 6.00 Mbps`, `<= 46 MB`, `PSNR_Y >= 30 dB`, `0` deriva): `CUMPLE`** *(`4.29 Mbps`, `33.33 MB`, `31.50 dB`, `0` deriva)*

### Novedades de Experiencia de Usuario (`HZV Studio v1.2.0`)

- Nuevos **presets claros de streaming `v1.2`** en la pestaña *2. Guardar en .HZV (Bits)*:
  - `Streaming Compacto (~1.5 Mbps, q=45)`
  - `Streaming Web (~3.0 Mbps, q=65)`
  - `Streaming Balanceado (~4.3 Mbps, q=80 - Recomendado)`
  - `Alta Fidelidad (~7.5 Mbps, q=92)`
  - Ajuste fino deslizante `q = 10..100` (`Personalizado`).
- Conserva `Modo L (100% Lossless)`, `Restaurar Video (Anti-Instagram)` y crédito visible a **Miguel Elías Flores — Co-Creator & Orchestrator**.
- Retrocompatibilidad completa: decodifica archivos `.hzv` de `v1.1` (`HZVG`) y `v1.0`.

### Suite de Verificación (`5/5 PASS`)

Reportes en `out/hzv_verification_report_v12.json` y `out/hzv_full_benchmark_v12.json`:
- Test 1 (`FWHT_256` + `Modo V` closed-loop): **PASS**
- Test 2 (`Modo L` lossless 150f + `FFV1 v3` + `HZ2` + `24/24` CRC-32): **PASS**
- Test 3 (`Test A` simulación Instagram): **PASS**
- Test 4 (padding universal + cortes `v1.1`): **PASS**
- Test 5 (`v1.2` ME + BinRC + `720x1280` & `320x180` deriva `0` + `24/24` CRC `HZV2` + retrocompatibilidad `v1.1` + mejora `11.23x` bitrate / `+4.68 dB` en 60f): **PASS**

### Atribución y Licencia

- **Co-Creator & Orchestrator:** **Miguel Elías Flores**
- **Licencia:** Apache License 2.0 ([`LICENSE`](LICENSE))
- **Cómo citar:** ver [`CITATION.cff`](CITATION.cff) y [`AUTHORS.md`](AUTHORS.md).
