# Informe Técnico HZV `v2.0.0` (Universal Video + Audio `HZA2` + Multi-Arch CUDA + Bit-Exact CPU C11 + POSIX)

**Proyecto:** `D:\antigravity-trabajo\hzv-video-codec-20261218`  
**Co-Creator & Orchestrator:** **Miguel Elías Flores**  
**Licencia:** Apache License 2.0 (`Copyright 2026 Miguel Elías Flores`)  
**Rigor:** Pathfinder / Protocolo Fe (separación estricta entre `[EXACTO]`, `[MEDIDO]` y `[CONOCIDO]`).

---

## 0. Addendum `v2.0.0` — Validación Universal Exhaustiva (`15/15 PASS`)

Reportes verificados: [`out/hzv_v20_universal_matrix.json`](out/hzv_v20_universal_matrix.json), [`out/hza_v20_audio_benchmark.json`](out/hza_v20_audio_benchmark.json), [`build/hzv_cuda_multiarch_compile.json`](build/hzv_cuda_multiarch_compile.json) y [`RELEASE-NOTES-v2.0.0.md`](RELEASE-NOTES-v2.0.0.md).

1. **Video Universal (`HZV3`/`HZL2`):** `8/8` casos `PASS` (`1920x1080`, `854x480`, `320x180`, impar **`321x181`**, `yuv420p`, `yuv422p`, `yuv444p`, **`yuv420p10le` HDR10**) + `720x1280` real + metadatos HDR (`bt2020`, `smpte2084`, `bt2020nc`, `tv`, `4:3`) + escenas (`static`, `motion`, `text`, `2` cortes/`3` chunks) + VFR `pts_us` (`0..1,166,000 us` exactos `[CONOCIDO]`: remux MKV vía pipe reporta `mkv_out_is_vfr=false`) + seeking `HZVI` (`3` GOPs, `1` saltado, `SHA-256` exacto) + multi-audio (`0,1,2` `HZA2`) + SRT (`HZVS`) + pipe `stdin`/`stdout` (`518,400 B` `SHA-256` exacto) `[MEDIDO]`.
2. **Paridad `CUDA == CPU` (`max_abs_pixel_diff == 0`):** `Modo V` 8-bit (`0/0/0`), `Modo V` 10-bit (`0/0/0`) y `FiberReconstructor` (`Y=0, U=0, V=0`) `[EXACTO]` `[MEDIDO]`.
3. **Multi-Arch CUDA (`14/14` kernels, `0` spills):** `sm_75`, `sm_86`, `sm_89` y `sm_90` + PTX JIT `494,176 B` `[MEDIDO]`.
4. **Audio Universal `HZA2` (`.hza`) vs `FLAC` y `WavPack` (`44.1 kHz` estéreo real, `SHA-256` exacto):** `PCM16` **`-5.85%` vs `FLAC` / `-17.99%` vs `WavPack`**; `PCM24` **`-3.31%` vs `FLAC` / `-7.29%` vs `WavPack`**; `PCM32` **`-5.12%` vs `WavPack`**; `FLOAT32` **`-5.96%` vs `WavPack`** (`[CONOCIDO]`: `FLAC`/`WavPack` superan en velocidad bruta MB/s en CPU). Matriz CLI `6/6` (`mono..7.1`, `16..96 kHz`, silencio `1758.48x`) y restauración `20/20` (`0` clipping, `0` fuga silencio) `[MEDIDO]`.
5. **Integridad y Retrocompatibilidad:** `24/24` `HZL2`, `24/24` `HZV3`, `24/24` `HZA2` `CRC-32` rechazados; `5/5` retrocompatibilidad (`v1.1 HZLG/HZVG`, `numb_tarot_vida.hzv`, decode CUDA completo `1,596` cuadros de `numb_tarot_vida_v12.hzv`, `.hz2` legacy) `[MEDIDO]`.
6. **UX, CI y Portabilidad:** `HZV Studio v2.0.0` (4 pestañas + selector `auto|cuda|cpu`), `HZV-Arrastrar-Video-Aqui.bat`, `HZV-Arrastrar-Audio-Aqui.bat` (`6/6` `.bat/.cmd` ASCII 7-bit), `scripts/build_native.sh` (POSIX `pthreads`) y `.github/workflows/ci.yml` (`ubuntu-latest`, `macos-latest`, `windows-latest`).

---

## Histórico `v1.2.0` (Preservado)

# Informe Técnico HZV `v1.2.0` (`HZV1` / `HZV2`): Códec GPU `sm_75` con ME `16x16`, Deadzone de 4 Sub-bandas, `BinRC` C11 y Validación `/avalancha`

**Proyecto:** `D:\antigravity-trabajo\hzv-video-codec-20261218`  
**Co-Creator & Orchestrator:** **Miguel Elías Flores**  
**Licencia:** Apache License 2.0 (`Copyright 2026 Miguel Elías Flores`)  
**Rigor:** Pathfinder / Protocolo Fe (separación estricta entre `[EXACTO]`, `[MEDIDO]` y `[CONOCIDO]`, sin reinterpretar fallos de predicciones selladas ni suavizar límites frente a códecs maduros).

---

## 1. Resumen Ejecutivo (`v1.0 -> v1.1 -> v1.2.0`)

1. **Salto arquitectónico verificado en `v1.2.0` (`HZV_MODE_V12 = 3`, chunks `HZV2`):**
   - Integrando los 3 descubrimientos en consenso `3/3` de la batería doble ciego `/avalancha` ([`docs/VEREDICTO-AVALANCHA-HZV-V12.md`](docs/VEREDICTO-AVALANCHA-HZV-V12.md)), el archivo real completo de `1,596` cuadros (`720x1280`, `30 fps`, `53.20 s`) pasó de **`292.26 MB` (`43.23 Mbps`, `29.45 dB` pooled, `23.82 dB` mín., `381` cortes)** en `v1.1` a **`33.33 MB` (`33,332,798 B` incl. `4.80 MB` audio `HZ2` lossless; `4.29 Mbps` video, `0.1552 bpp`, `31.50 dB` pooled, `30.03 dB` mín., `37` cortes)** `[MEDIDO]`.
   - Reducción total **`8.77x`**, reducción de video/bitrate **`10.07x`**, **`+2.05 dB` `PSNR_Y` pooled**, **`+6.21 dB` `PSNR_Y` mínimo por cuadro**, **`10.30x` menos falsos cortes**, **`max_abs_pixel_diff == 0`** (`SHA-256` exacto en bucle cerrado) y decodificación GPU **`1,647.0 FPS` (`114.5 FPS` / `3.82x RT` e2e)** `[MEDIDO]`.
2. **Compilación nativa limpia (`0` errores, `0` spills):**
   - **`11/11` kernels CUDA `sm_75`** ([`build/hzv_sm75_compile.json`](build/hzv_sm75_compile.json), `205,280 B` cubin) con **`0` bytes de *stack*, `0` *spill stores* y `0` *spill loads***.
   - **`build\hzv_native.dll`** compilada con Clang `-std=c11 -O3 -mavx2 -mfma -ffp-contract=off` incluyendo el nuevo codificador de rango binario sin divisiones `src\hzv_v12_entropy.c`.
3. **Suite de verificación (`5/5 PASS`, `all_passed = true`):** [`out/hzv_verification_report_v12.json`](out/hzv_verification_report_v12.json) valida álgebra `2D-FWHT_256`, `Modo L` lossless + `FFV1 v3` + `24/24` CRC-32 `HZLG`, `Test A` anti-Instagram, padding/cortes `v1.1`, y `Test 5` (`v1.2` ME + BinRC, deriva `0` en `720x1280` y `320x180`, `24/24` CRC-32 `HZV2`, retrocompatibilidad `v1.1` y ganancia `11.23x` bitrate / `+4.68 dB` en `60f`) `[MEDIDO]`.
4. **SOTA `v1.2.0` (`out/hzv_sota_comparison_v12.json`) y ventajas intactas:**
   - `Modo L` (`76,023,583 B`, `2.728x`) supera a `FFV1 v3` (`76,918,329 B`, `2.696x`); `HZ2` (`388,168 B`, `2.272x`) supera a `FLAC` (`479,387 B`, `1.840x`) por **`-19.03%`**.
   - Restauración anti-Instagram (`Test A`): HZV sigue siendo el único flujo con **`R_video_Y > 0%` (`+0.87%` directo / `+0.69%` MP4 `qp=4`) y `R_chroma_UV > 0%` (`+12.87%` / `+9.93%`)**, frente a pérdidas negativas en `x264`/`x265`/`SVT-AV1`.
5. **Custodia y empaquetado Open-Source:**
   - Entregables `v1.1` (`out/numb_tarot_vida.hzv`, `out/hzv_full_benchmark.json`, `out/hzv_verification_report.json`, `out/hzv_sota_comparison.json`) preservados intactos.
   - `HZV Studio v1.2.0` con 4 presets de streaming `v1.2`, `.gitignore` limpio (`< 8 MB` repo), `.github/workflows/ci.yml`, `RELEASE-NOTES-v1.2.0.md` y `scripts/PUBLISH-GITHUB.ps1` (sin push remoto automático).

---

## 2. Arquitectura Técnica Bit-Level (`C11 AVX2` + `CUDA sm_75`)

### 2.1 Kernels CUDA `sm_75` (`build/hzv_sm75.cubin`, `205,280 B`, `zero_spills = true`) `[EXACTO]` `[MEDIDO]`

| Kernel (`sm_75`) | Versión | Rol en el motor | Registros | Stack | Spills (S/L) |
|---|---|---|---:|---:|---:|
| `hzv_modev12_me_plane_sm75` | **`v1.2`** | Compensación de movimiento `16x16` `[-16,+15]^2` (`9,216 B` smem) | 53 | 0 B | 0 / 0 |
| `hzv_modev12_encode_plane_sm75` | **`v1.2`** | `2D-FWHT_256`, 4 sub-bandas FP16 deadzone, RDO 6 tiers y recon in-loop | 101 | 0 B | 0 / 0 |
| `hzv_modev12_decode_plane_sm75` | **`v1.2`** | Decodificación exacta `T0..T5` + MC (`0` deriva vs in-loop) | 38 | 0 B | 0 / 0 |
| `hzv_modev_decode_plane_sm75` | `v1.1` | Reconstrucción legacy `HZVG` (`SKIP`/`DC`/`LOW64`/`E2B`) | 43 | 0 B | 0 / 0 |
| `hzv_modev_quant_recon_plane_sm75` | `v1.1` | Cuantización + reconstrucción *in-loop* legacy `HZVG` | 59 | 0 B | 0 / 0 |
| `hzv_modev_analyze_plane_sm75` | `v1.1` | Residuo + `2D-FWHT_256` + `dc_q` + `ac_energy` legacy | 40 | 0 B | 0 / 0 |
| `hzv_chroma_guided_420_sm75` | `v1.0+` | Refinamiento de croma `U/V` guiado por luma `Y` | 64 | 0 B | 0 / 0 |
| `hzv_temporal_blend_luma_sm75` | `v1.0+` | Fusión temporal `[t-1, t, t+1]` acotada por movimiento | 20 | 0 B | 0 / 0 |
| `hzv_fwht256_restore_luma_pass_sm75` | `v1.0+` | Filtrado espectral `2D-FWHT_256` en registros | 45 | 0 B | 0 / 0 |
| `hzv_deblock8x8_horiz_sm75` | `v1.0+` | Deblocking horizontal `8x8` | 20 | 0 B | 0 / 0 |
| `hzv_deblock8x8_vert_sm75` | `v1.0+` | Deblocking vertical `8x8` | 20 | 0 B | 0 / 0 |

### 2.2 Los 3 Cambios Estructurales de `HZV v1.2.0` (`HZV_MODE_V12 = 3`, `b"HZV2"`) `[EXACTO]`

1. **RDO Lagrangiano + Compensación de Movimiento `16x16` (`A1..A3`):** evalúa `J = SSE + lambda * R_est` en registros del warp aprovechando Parseval exacto de `2D-FWHT_256`, eligiendo entre 6 tiers por tesela `16x16`: `T0 SKIP_ZERO`, `T1 MV_ONLY`, `T2 DC_MV`, `T3 LF16 (B0..B1)`, `T4 MF64 (B0..B2)`, `T5 FULL256 (B0..B3)`. Padding alineado a múltiplos de `32` (`720x1280 -> 736x1280`), recortado exacto al decodificar (`0` deriva).
2. **Cuantizador de 9 Niveles con *Deadzone* Exacto en `0.0` + 4 Sub-bandas Diádicas FP16 + `BinRC` C11 (`B1..B3`):**
   - Sub-bandas anidadas de secuenciamiento `(su, sv) in [0..15]^2`: `B0: 2x2\DC (3 AC)`, `B1: 4x4\2x2 (12 AC)`, `B2: 8x8\4x4 (48 AC)`, `B3: 16x16\8x8 (192 AC)`, cada una con escala IEEE-754 **FP16** propia (`0` si toda la sub-banda es nula).
   - Magnitud `mag in {0..4}` (`0 -> 0.0f` exacto, `{1..4} -> {1.0, 2.35, 4.25, 7.0} * s_b`) + bit de signo **emitido únicamente cuando `mag > 0`**, rompiendo el piso incompresible de `1.000 bit/coef` (`~23.7 MB` de ruido blanco de signo en `v1.1`).
   - Codificador de rango binario libre de divisiones (`RcEnc`/`RcDec`) en [`src/hzv_v12_entropy.c`](src/hzv_v12_entropy.c) con contextos `(W,N,T)`, predictores de vector `{(0,0), W, N, T, median3+res}`, `MED 2D`/`is_eq_T` para DC, MTF/delta para escalas FP16 y `CRC-32` IEEE 802.3 por chunk `HZV2`.
3. **Detector de corte invariante a movimiento (`mc_mad + hist_L1_orig`):** `gop_size = 150` por defecto en `Modo V`; evita la divergencia de histograma cuantizado comparando `Y_orig[t]` vs `Y_orig[t-1]` combinado con `mc_mad` en bucle cerrado.

### 2.3 Distribución de Tiers y Sub-flujos en `numb_tarot_vida_v12.hzv` (`1,596` cuadros) `[MEDIDO]`

- **Tiers (`8,809,920` teselas acumuladas en `736x1280`):**
  - `T0 (SKIP_ZERO)`: `5,201,362` (`59.04%`)
  - `T1 (MV_ONLY)`: `1,781,568` (`20.22%`)
  - `T2 (DC_MV)`: `167,286` (`1.90%`)
  - `T3 (LF16)`: `288,463` (`3.27%`)
  - `T4 (MF64)`: `674,757` (`7.66%`)
  - `T5 (FULL256)`: `696,484` (`7.91%`)
- **Bytes por sub-flujo (`28,534,720 B` video):** `header+CRC = 7,020 B`, `tiers = 866,521 B`, `mv = 1,964,290 B`, `dc = 1,693,555 B`, `sb_scales = 1,835,029 B`, `ac = 22,167,213 B`.

---

## 3. Veredicto `/avalancha` a Doble Ciego (`docs/VEREDICTO-AVALANCHA-HZV-V12.md`)

Predicción sellada previa al lanzamiento (`SHA-256`: `c48a3118f9575022b6e13352025bdaccce4bb0278f905aa2c5269bbcc068c958`, intacto). Seis cajas independientes sin GPU (`A1..A3`: ME `16x16` + R-D + scene-cut; `B1..B3`: entropía C11 lossless + `CRC-32`).

| ID | Criterio sellado | Resultado medido multi-caja / integración | Veredicto |
|---|---|---|---|
| **P1** | En `>= 2/3` cajas `A1..A3`, `ΔPSNR_Y_pooled >= +2.50 dB` vs `Control_0_SinMV` a `0.25–0.35 bpp`, `max_pixel_diff == 0` | `A1 = +4.59 dB`, `A2 = +4.45 dB`, `A3 = +4.75 dB` (media **`+4.60 dB`**, `0` deriva en `3/3`) | **`CUMPLE` (`3/3`)** |
| **P2** | Detector ingenuo `> 15%` de 120f `360p` y MC+Hist reduce `I-frames` `>= 50%` con `ΔPSNR_Y_min >= +1.50 dB` | `0` falsos positivos en `3/3` cajas (`[0,34]` vs `[0,34,79]`), pero el reescalado `2x2` dejó el detector ingenuo en `3/120` (`2.5% < 15%`), dando `-33.3% < 50%` | **`FALLA`** *(declarada sin reinterpretación)* |
| **P3** | En `>= 2/3` cajas `B1..B3`, factor `>= 1.65x` vs `CONTROL_0_BYTES`, `0` errores, `20/20` CRC, `>= 25 MB/s` dec | `0` errores, `20/20` CRC y `46.9–81.2 MB/s` dec en `3/3`, pero convergencia en **`1.487x / 1.478x / 1.470x`** (`< 1.65x`) por techo de Shannon de `1.000 bpc` en signos sin nivel `0.0` | **`FALLA`** *(descubrimiento clave para v1.2)* |
| **P4** | `HZV v1.2.0` en `1,596` cuadros `720x1280`: `<= 6.00 Mbps`, `.hzv <= 46 MB`, `PSNR_Y >= 30 dB` pooled, `0` deriva, `CRC-32` | **`4.29 Mbps`**, **`33.33 MB`** (incl. `4.80 MB` `HZ2`), **`31.50 dB` pooled / `30.03 dB` mín.**, **`max_abs_pixel_diff == 0`**, **`24/24` CRC**, `1,647 FPS` GPU dec | **`CUMPLE`** |

---

## 4. Suite de Verificación `v1.2.0` (`out/hzv_verification_report_v12.json`) `[MEDIDO]`

Tiempo total: `167.78 s`, **`5/5 PASS` (`all_passed = true`)**:

| Test | Alcance | Resultados verificados clave | Estado |
|---|---|---|---|
| **Test 1** | Álgebra `2D-FWHT_256` + `Modo V` | `fwht256_max_abs_err = 0.0`, `ac_energy_max_rel_err = 8.033e-08`, `dc_q_max_diff = 0`, `modev_closed_loop_max_pixel_diff = 0` | **PASS** |
| **Test 2** | `Modo L` lossless `150f` + `HZ2` + CRC-32 | `SHA-256` YUV (`48b9d60c...`) & PCM (`282e6c8f...`) exactos; `76,023,583 B` vs `FFV1 v3` `76,920,812 B`; `HZ2 = 388,168 B`; `24/24` flips `HZLG` rechazados | **PASS** |
| **Test 3** | `Test A` anti-Instagram (`90f`) | GPU directo: `R_video_Y = +0.88%`, `R_chroma_UV = +13.01%`, `SSIM 0.93373 -> 0.93385`. MP4 `qp=4`: `R_video_Y = +0.69%`, `1,470.55 FPS` GPU. Audio: `LSD_high 17.72 -> 14.41 dB`, `silence_leak = 0` | **PASS** |
| **Test 4** | Padding universal + scene-cuts `v1.1` | `320x180 -> 320x192` (`diff=0`), `1080p -> 1920x1088`, `scene_cuts_detected = 1`, `hzvg_chunks = 2`, `diff = 0` | **PASS** |
| **Test 5** | **`v1.2` ME + BinRC + Retrocompatibilidad** | `diff = 0` en `720x1280` y `320x180`; tiers `[0,1,2,4,5]` / `[0,1,2,5]`; **`24/24` flips `HZV2` rechazados**; `v1.1` (`HZVG`) decodificado OK; `60f` reales: **`6.51` vs `73.18 Mbps` (`11.23x` menos) y `+4.68 dB` (`31.14` vs `26.46 dB`)** | **PASS** |

---

## 5. Comparativa SOTA `v1.2.0` (`out/hzv_sota_comparison_v12.json`)

### 5.1 Tabla A — Archivo Lossless Bit-Exacto (`150f` + `5.0 s` PCM16 = `208,242,000 B` raw) `[MEDIDO]`

| Códec | Formato / Audio | Total (B) | Video (B) | Ratio Total / Video | Enc FPS | Dec FPS | Bit-exacto (`max_diff`) | CRC-32 |
|---|---|---:|---:|---:|---:|---:|---|---|
| Raw YUV420p + PCM16 | `yuv420p` / `pcm_s16le` | `208,242,000` | `207,360,000` | `1.00x / 1.00x` | — | — | Sí (`0`) | No |
| HuffYUV (`huffyuv`) | `yuv422p` / `flac` | `150,987,438` | `150,508,268` | `1.38x / 1.38x` | `413.6` | `39.7` | **No** (`5`) | No |
| HuffYUV-FFV (`ffvhuff`) | `yuv420p` / `flac` | `126,893,767` | `126,414,600` | `1.64x / 1.64x` | `621.3` | `38.3` | Sí (`0`) | No |
| Ut Video | `yuv420p` / `flac` | `113,984,182` | `113,505,108` | `1.83x / 1.83x` | `591.8` | `38.9` | Sí (`0`) | No |
| FFV1 v3 (`-level 3`) | `yuv420p` / `flac` | `77,392,509` | `76,918,329` | `2.69x / 2.70x` | `158.5` | `37.0` | Sí (`0`) | Opcional |
| **HZV v1.2.0 Modo L + HZ2** | `yuv420p` / **`hz2_lossless`** | **`76,411,803`** | **`76,023,583`** | **`2.73x / 2.73x`** | `38.0` e2e (`61.4` C) | **`37.8`** e2e (`81.3` C) | **Sí (`SHA-256`, `0`)** | **Sí (`24/24`)** |
| AV1 Lossless (`libaom`) | `yuv420p` / `flac` | `41,700,311` | `41,226,321` | `4.99x / 5.03x` | `4.3` | `34.7` | Sí (`0`) | No |
| H.264 Lossless (`x264 qp=0`) | `yuv420p` / `flac` | `39,931,852` | `39,458,175` | `5.21x / 5.26x` | `38.6` | `27.4` | Sí (`0`) | No |
| HEVC Lossless (`x265 ll=1`) | `yuv420p` / `flac` | `35,355,482` | `34,879,488` | `5.89x / 5.95x` | `9.2` | `35.1` | Sí (`0`) | No |

- **Audio lossless (`5.0 s`, `882,000 B` PCM16):** **`HZ2 = 388,168 B` (`2.272x`, `143.7 / 65.8 ms`, `SHA-256` exacto, CRC)** vs `FLAC = 479,387 B` (`1.840x`, `91.6 / 49.9 ms`) -> **`-19.03%`** (`91,219 B` menos).

### 5.2 Tabla B — Escalera Streaming `v1.2.0` (`1.3–7.6 Mbps`) vs SOTA (`300` cuadros `720x1280`) `[MEDIDO]`

| Códec | Audio | Video Mbps | Enc FPS (e2e / GPU) | Dec FPS (e2e / GPU) | `PSNR_Y` Pooled / Min (dB) | `SSIM_Y` | Cortes | CRC-32 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| MJPEG (`q=3`) | `pcm_s16le` | `43.19` | `555.0` | `53.1` | `41.57 / 40.30` | `0.9865` | — | No |
| Apple ProRes 422 | `pcm_s16le` | `75.99` | `35.2` | `50.5` | `42.81 / 39.67` | `0.9936` | — | No |
| H.264 (`x264 crf=18`) | `aac_128k` | `3.76` | `90.0` | `56.7` | `43.42 / 38.79` | `0.9927` | — | No |
| H.265 (`x265 crf=20`) | `aac_128k` | `3.51` | `38.3` | `57.7` | `42.14 / 38.52` | `0.9904` | — | No |
| HEVC NVENC (`p5 qp=20`) | `aac_128k` | `9.71` | `384.3` | `59.3` | `43.79 / 42.22` | `0.9916` | — | No |
| VP9 (`libvpx crf=24`) | `libopus_96k` | `5.99` | `15.7` | `59.7` | `42.18 / 38.60` | `0.9886` | — | No |
| SVT-AV1 (`crf=24 p6`) | `libopus_96k` | `5.20` | `62.8` | `58.0` | `41.85 / 37.99` | `0.9890` | — | No |
| HZV v1.1 Legacy (`q=80 g30`) | **`hz2_lossless`** | `54.53` | `47.2` / `480.4` | `56.5` / `2,281.0` | `28.33 / 25.26` | `0.8435` | `110` | **Sí** |
| **HZV v1.2.0 `q=45`** (`g150`) | **`hz2_lossless`** | **`1.32`** | `50.7` / `220.3` | **`122.6` / `2,556.5`** | `27.29 / 25.28` | `0.8024` | **`3`** | **Sí** |
| **HZV v1.2.0 `q=65`** (`g150`) | **`hz2_lossless`** | **`2.99`** | `50.4` / `216.9` | **`110.7` / `2,505.2`** | `29.59 / 27.98` | `0.8641` | **`3`** | **Sí** |
| **HZV v1.2.0 `q=80` (def)** | **`hz2_lossless`** | **`5.06`** | `48.2` / `214.2` | **`102.3` / `2,356.1`** | **`31.46 / 30.16`** | `0.8924` | **`3`** | **Sí** |
| **HZV v1.2.0 `q=92`** (`g150`) | **`hz2_lossless`** | **`7.57`** | `46.2` / `213.4` | **`100.5` / `2,460.8`** | **`33.04 / 31.96`** | `0.9150` | **`3`** | **Sí** |

### 5.3 Tabla C — Restauración Anti-Instagram vs Pérdida Generacional (`Test A`, `90` cuadros) `[MEDIDO]`

| Pipeline | Audio | `PSNR Y/U/V` (dB) | `SSIM_Y` | `R_video_Y` | `R_chroma_UV` | `LSD_high` (dB) | Lag |
|---|---|---:|---:|---:|---:|---:|---:|
| Instagram Sim (baseline) | `aac_58k` | `37.68 / 47.11 / 47.70` | `0.93388` | `0.00%` | `0.00%` | `17.72` | `0` |
| H.264 transcode (`x264 crf=18`) | `aac_128k` | `37.43 / 46.77 / 47.42` | `0.93128` | `-5.84%` | `-7.43%` | `17.63` | `0` |
| HEVC transcode (`x265 crf=20`) | `aac_128k` | `37.26 / 46.97 / 47.54` | `0.92247` | `-10.19%` | `-3.45%` | `17.63` | `0` |
| SVT-AV1 transcode (`crf=22 p6`) | `libopus_96k` | `37.42 / 46.96 / 47.43` | `0.92474` | `-6.14%` | `-4.96%` | `17.92` | `0` |
| **HZV v1.2.0 Directo (`sm_75 + DSP`)** | `dsp_lossless_pcm` | **`37.72 / 47.82 / 48.18`** | **`0.93400`** | **`+0.87%`** | **`+12.87%`** | **`14.41`** | `0` |
| **HZV v1.2.0 MP4 e2e (`qp=4`)** | `hzv_mp4_audio` | **`37.71 / 47.68 / 48.03`** | `0.93374` | **`+0.69%`** | **`+9.93%`** | **`14.40`** | `0` |

### 5.4 Benchmark Real Completo `1,596` Cuadros (`out/hzv_full_benchmark_v12.json`) `[MEDIDO]`

- **`encode_vida_v12`:** `33,332,798 B` (`28,534,720 B` video = `4.29 Mbps`, `77.32x` vs raw + `4,798,026 B` `HZ2`), `37` cortes (`39` chunks `HZV2`), GPU `9,785.72 ms` (`163.1 FPS`), C11 `4,169.66 ms`, HZ2 `1,506.58 ms`, pared `32.79 s` (**`48.68 FPS` / `1.62x RT`**).
- **`decode_vida_v12`:** `crc_all_passed = true`, `max_abs_pixel_diff = 0`, `yuv_sha256 = a418f8eb...ad0d70`, `pcm_sha256 = a6c79bd8...807a101`, GPU `969.04 ms` (**`1,646.99 FPS`**), C11 `2,272.33 ms`, HZ2 `683.74 ms`, pared `13.94 s` (**`114.45 FPS` / `3.82x RT`**).
- **Calidad vs entrada:** `PSNR_Y` pooled **`31.50 dB`**, mean **`31.67 dB`**, min **`30.03 dB`**, `U = 39.26 dB`, `V = 38.14 dB`.

---

## 6. Empaquetado Open-Source, UX `v1.2.0` y Límites Honestos

### 6.1 Verificación de Empaquetado (`v1.2.0`) `[EXACTO]` `[MEDIDO]`

- **`uv pip install -e . --no-deps --no-build-isolation --offline`:** `hzv-video-codec==1.2.0` (`exit 0`).
- **`hzv-studio.exe --self-check` y `python -B src\hzv_gui.py --self-check`:** `exit 0` -> `{"gui_self_check": "OK", "author": "Miguel Elías Flores", "version": "1.2.0", "dll_present": true, "cubin_present": true, "ffmpeg_present": true, "gpu_detected": true, "tabs": 3, "buttons_count": 3, "streaming_presets": 4, "credit_visible": true}`.
- **ASCII puro de 7 bits en todos los `.bat`/`.cmd`:** `INSTALAR-HZV.bat`, `HZV-Studio.bat`, `HZV-Arrastrar-Video-Aqui.bat`, `scripts\build_native.bat`, `build\hzv.cmd` -> `0` bytes no-ASCII.
- **Pruebas visuales copiadas a `docs/`:** `hzv_proof_1_tarot_edges.png`, `hzv_proof_2_lyrics_chroma.png`, `hzv_proof_3_audio_spectrogram.png`, `hzv_proof_4_sota_benchmark.png` (`1880x1580`, `67,692 B`) y `VEREDICTO-AVALANCHA-HZV-V12.md` (`SHA-256` idéntico).
- **CI y publicación preparada:** `.github/workflows/ci.yml` (Windows + Ubuntu Clang C11 AVX2 + Python + ASCII check), `.gitignore` (excluye binarios pesados `.hzv`/`.mp4`/`.yuv`/`.wav`/`.dll`/`.cubin`), `RELEASE-NOTES-v1.2.0.md`, y `scripts/PUBLISH-GITHUB.ps1` (validado sintácticamente, **no ejecutado** hasta confirmación del usuario).

### 6.2 Límites Honestos Vigentes `[CONOCIDO]`

1. **Brecha R-D frente a estándares de streaming maduros:** aunque `v1.2.0` redujo el bitrate `10.07x` y llevó `Modo V` al rango `1.3–7.6 Mbps`, `x264`, `x265`, `VP9` y `SVT-AV1` siguen logrando `~10–12 dB` más en `PSNR_Y` (`41.9–43.4 dB` vs `31.5 dB` pooled) a bitrates comparables gracias a ME sub-píxel, B-frames y décadas de optimización psico-visual.
2. **Trade-off de croma en `Modo V v1.2`:** el *deadzone* agresivo sobre sub-bandas AC de croma redujo `PSNR_U/V` (`46.25/43.36 -> 39.26/38.14 dB`) a cambio de bajar el archivo total `8.77x` y elevar `PSNR_Y` pooled `+2.05 dB` y mínimo `+6.21 dB`.
3. **Ausencia de verdad terreno pre-Instagram en el video real:** la causalidad `R > 0%` solo es verificable de forma rigurosa en el experimento controlado `Test A`.
4. **Siguientes pasos naturales (`v1.3`):** ME sub-píxel (`1/2`-pel) en warp `sm_75`, filtro de desbloqueo en bucle (*in-loop deblocking*) y ponderación específica de `lambda` para croma `U/V`.
