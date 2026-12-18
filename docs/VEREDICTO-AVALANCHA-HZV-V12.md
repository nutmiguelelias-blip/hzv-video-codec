# Veredicto de Avalancha a Doble Ciego — HZV v1.2 (Neon + Helio)

**Fecha de cierre de cajas:** `2026-12-18T15:06:48-06:00`  
**Co-Creator & Orchestrator:** **Miguel Elías Flores**  
**Coordinación científica:** Protocolo bilateral `Pacto` + `Caja Negra` + `Avalancha` (`max_concurrent = 3`, `FREE_RAM_GB >= 8.36 GB`, `0` procesos GPU en las 6 cajas ciegas).  
**Predicción sellada del orquestador (previa al lanzamiento):**  
- Archivo: `D:\antigravity-trabajo\avalancha-hzv-v12\lado-orquestador\PREDICCION-SELLADA-avalancha-hzv-v12.md`  
- `SHA-256` verificado intacto antes y después de la batería: `c48a3118f9575022b6e13352025bdaccce4bb0278f905aa2c5269bbcc068c958` `[EXACTO]`

---

## 1. Registro Criptográfico de las 6 Cajas Aisladas (`sobres/HUELLAS-sobres.txt`)

Todas las cajas sellaron sus propias hipótesis (`HIPOTESIS-SELLADAS.md.sha256`) **antes** de inspeccionar los datos o programar, mantuvieron `2/2` archivos de `material/` intactos (`SELLO-entrada.sha256`) y fueron empaquetadas en sobres POSIX `.zip` **antes** de cualquier lectura del coordinador:

| Caja | Modelo asignado | Pregunta | `SHA-256` `HIPOTESIS-SELLADAS.md` | Sobre `.zip` sellado | `SHA-256` del sobre `.zip` | Estado de custodia (`Pacto`) |
|---|---|---|---|---|---|---|
| **A1** | `Gemini Neon (High)` | **A** (ME `16×16` + R-D + Scene-Cut) | `581fdf253065b030cd6aa7964dd86265963454cba2a6bd96f0f0901e7a9ba442` | `sobre-A1-20261218-1456.zip` | `a543bb6b3f90b0cf2658a5c7f06fab694d5d6a1a44e8ece9530dc81c8d2421d5` | Abierto post-cierre (**Causa `c`**: auditoría e integración v1.2) |
| **A2** | `Gemini Helium (High)` | **A** (ME `16×16` + R-D + Scene-Cut) | `7ebd23d62537bd141faa8775acc8ca750e04ac296816c60044ef3f8cd151d26b` | `sobre-A2-20261218-1449.zip` | `310e16d2afa02f84d1b70b020e21042dec12fe2c42bbc77ba1b1b1ea780cd48d` | Sellado sin abrir |
| **A3** | `Gemini Helium (High)` | **A** (ME `16×16` + R-D + Scene-Cut) | `e5d136b9d6959c9316344e2cd9c2e847730149bfe79122a34d1c16c3f92d83a2` | `sobre-A3-20261218-1506.zip` | `710b371608ed174918fae998139e18dc22ae61473e9c6996566b03905c463398` | Sellado sin abrir |
| **B1** | `Gemini Neon (High)` | **B** (Entropía C11 sin pérdida + `CRC-32`) | `b6c6fabd4ed7ba52c6490ba5cfe5d5e98f6b357e6d9296c5cb86360598836e55` | `sobre-B1-20261218-1457.zip` | `b721a1bf2c26be7f5c3d212b2985a8767fec2831f9dc26d75ee62690d15c5d1e` | Abierto post-cierre (**Causa `c`**: auditoría e integración v1.2) |
| **B2** | `Gemini Helium (High)` | **B** (Entropía C11 sin pérdida + `CRC-32`) | `6773fa58ac464ad0375c2d752ccdc63af133dde5e512f9b72929f47ed36500e6` | `sobre-B2-20261218-1503.zip` | `86c9ab6e8a21a7e6e35534218f92d1cd6a3bffae3212632d15ab2b6f6b9e6edf` | Sellado sin abrir |
| **B3** | `Gemini Helium (High)` | **B** (Entropía C11 sin pérdida + `CRC-32`) | `2c924fb72ced759fb76ea1b342cb58ab87c626cc4d512a14882c00caba914bdc` | `sobre-B3-20261218-1506.zip` | `060a3da03dbfcc81af62710f2a987089ade533f64260a110e0f5780a6905402a` | Sellado sin abrir |

---

## 2. Convergencia Multi-Caja — Pregunta A (`A1 [Neon]`, `A2 [Helio]`, `A3 [Helio]`)

Dataset ciego común: `120` cuadros reales (`360×640` `uint8`, *edge-padded* a `368×640` = `920` teselas `16×16`, recortados a `360×640` al medir `MSE`/`PSNR_Y`, `30.0 fps`).

| Métrica verificada | **Caja A1 (`Neon`)** | **Caja A2 (`Helio`)** | **Caja A3 (`Helio`)** | Consenso inter-caja |
|---|---:|---:|---:|---|
| `ΔPSNR_Y` pooled vs `Control_0_SinMV` a `~0.15 bpp` (`~1.04 Mbps`) | **`+4.71 dB`** (`28.05` vs `23.34`) | **`+3.67 dB`** (`27.00` vs `23.34`) | **`+4.32 dB`** (`27.04` vs `22.73`) | **`3/3` convergen (`+3.67` a `+4.71 dB`)** `[MEDIDO]` |
| `ΔPSNR_Y` pooled vs `Control_0_SinMV` a `~0.30 bpp` (`~2.07 Mbps`) | **`+4.59 dB`** (`30.49` vs `25.90`, `Δbpp=-1.58%`) | **`+4.45 dB`** (`29.55` vs `25.10`, `Δbpp=-0.15%`) | **`+4.75 dB`** (`29.58` vs `24.83`, `Δbpp=+0.09%`) | **`3/3` convergen en `0.30 dB` (`+4.45` a `+4.75 dB`)** `[MEDIDO]` |
| `ΔPSNR_Y` pooled vs `Control_0_SinMV` a `~0.50 bpp` (`~3.45 Mbps`) | **`+4.40 dB`** (`32.59` vs `28.18`) | **`+4.77 dB`** (`31.40` vs `26.62`) | **`+4.93 dB`** (`31.63` vs `26.70`) | **`3/3` convergen (`+4.40` a `+4.93 dB`)** `[MEDIDO]` |
| `ΔPSNR_Y` mínimo por cuadro a `~0.30 bpp` vs `Control_0 (GOP=30)` | **`+5.84 dB`** (`29.53` vs `23.69`) | `+0.54 dB` (`21.76` vs `21.22`, sin sub-bandas ni `λ_I < λ_P`) | **`+3.67 dB`** (`27.32` vs `23.65`) | **`2/3` superan `+3.6 dB`** (explicado por sub-bandas FP16) `[MEDIDO]` |
| `I-frames` disparados: `Ctrl_0` / `Ctrl_1` ingenuo / `Propuesto` | `4` / `3 [0,34,79]` / **`2 [0,34]`** | `4` / `3 [0,34,79]` / **`2 [0,34]`** | `4` / `3 [0,34,79]` / **`2 [0,34]`** | **`3/3` identidad exacta (`[0, 34]`, 0 falsos +)** `[EXACTO]` |
| Deriva `max_abs_pixel_diff` (encoder in-loop vs decoder standalone) | **`0`** (`11/11` flujos) | **`0`** (`15/15` flujos) | **`0`** (`13/13` flujos) | **`3/3` deriva cero exacta (`0`)** `[EXACTO]` |
| Velocidad CPU C11 a `0.30 bpp` (`enc` / `dec` ms por cuadro) | **`15.01 ms`** (2T WPP) / **`0.28 ms`** (`6.92 ms` FastME) | `92.51 ms` (1T) / `1.09 ms` | **`13.51 ms`** (1T SSE2+poda) / **`0.34 ms`** | **`3/3` decodifican en `< 1.1 ms/f` (`> 900 fps` CPU)** `[MEDIDO]` |
| Hipótesis internas selladas de cada caja | **5/5 `CUMPLE`** | **5/5 `CUMPLE`** | **5/5 `CUMPLE`** *(v1 sin poda habría fallado H5; v2 exacta cumple)* | `15/15` hipótesis internas cumplidas |

### Hallazgos estructurales descubiertos independientemente en Pregunta A
1. **Escalas FP16 por sub-bandas anidadas de secuenciamiento (`A1` + `A3`):** Usar una sola escala FP16 sobre los `255` coeficientes AC con una paleta sin nivel `0` satura los cuadros `I` en `~20.2–21.8 dB` (`A2` y prototipo inicial de `A3`). Dividir el bloque `16×16` en **4 sub-bandas diádicas de secuenciamiento** (`2×2`, `4×4\2×2`, `8×8\4×4`, `16×16\8×8`) eleva el cuadro `I` en **`+7.04 dB`** (`27.26–29.77 dB`). `[MEDIDO]`
2. **Sesgo de histograma cuantizado en detección de cortes (`A2` + `A3`):** Comparar `hist(Y_orig[t])` contra `hist(Y_rec[t-1])` introduce falsas divergencias (`0.12–0.72`) por cuantización de `Y_rec`; comparar `hist_L1(Y_orig[t], Y_orig[t-1])` junto con el error residual compensado por movimiento en bucle cerrado (`mc_mad`) separa el corte real (`hist_L1 = 0.810`, `mc_mad = 37.8`) del peor paneo rápido (`hist_L1 = 0.068`, `mc_mad = 7.6–9.8`) con un margen superior a **`8×`**. `[MEDIDO]`

---

## 3. Convergencia Multi-Caja — Pregunta B (`B1 [Neon]`, `B2 [Helio]`, `B3 [Helio]`)

Dataset ciego común: `48` cuadros reales `720×1280` de símbolos cuantizados `Modo V` (`172,800` teselas `16×16`, `6,691,152` B crudos en RAM, `CONTROL_0_BYTES = 2,554,220` B).

| Métrica verificada | **Caja B1 (`Neon`)** | **Caja B2 (`Helio`)** | **Caja B3 (`Helio`)** | Consenso inter-caja |
|---|---:|---:|---:|---|
| Tamaño total comprimido (incl. cabecera + `CRC-32`) | **`1,717,420 B`** | **`1,728,273 B`** | **`1,737,099 B`** | **`3/3` convergen dentro de `1.13%`!** `[EXACTO]` |
| Factor vs `CONTROL_0_BYTES` (`2,554,220` B) | **`1.4872×`** (`-32.76%`) | **`1.4779×`** (`-32.34%`) | **`1.4704×`** (`-31.99%`) | **`3/3` en `1.470× – 1.487×`** `[EXACTO]` |
| Factor vs símbolos crudos (`6,691,152` B) | **`3.8960×`** | **`3.8716×`** | **`3.8519×`** | **`3/3` en `3.85× – 3.90×`** `[EXACTO]` |
| Tasa efectiva `LOW64 AC` (vs `3.000` bits/coef) | **`2.6038 bpc`** (`539,122 B`) | **`2.6256 bpc`** (`543,627 B`) | **`2.6069 bpc`** (`539,761 B`) | **`3/3` convergen en `2.604 – 2.626 bpc`** `[EXACTO]` |
| Tasa efectiva `E2B AC` (vs `3.000` bits/coef) | **`1.9806 bpc`** (`1,001,250 B`) | **`1.9803 bpc`** (`1,001,121 B`) | **`2.0100 bpc`** (`1,016,146 B`) | **`3/3` convergen en `1.980 – 2.010 bpc`** `[EXACTO]` |
| Subtotal metadatos (`hdr+CRC+tiers+MVs+DC+scales`) | **`177,048 B`** (`-55.8%`) | **`183,525 B`** (`-54.2%`) | **`181,192 B`** (`-54.8%`) | **`3/3` reducen metadatos `~55%`** `[EXACTO]` |
| Exactitud bit-a-bit en los 8 arreglos | **`0` discrepancias** | **`0` discrepancias** | **`0` discrepancias** | **`3/3` 100% lossless exacto** `[EXACTO]` |
| Rechazo de corrupción `CRC-32` (`20` flips de 1 bit) | **`20 / 20` rechazados** | **`20 / 20` rechazados** | **`20 / 20` rechazados** | **`3/3` integridad `20/20`** `[EXACTO]` |
| Velocidad C11 **Codificación** (`720×1280`, 1 hilo) | **`86.18 MB/s`** (`618.2 fps`) | **`95.26 MB/s`** (`683.3 fps`) | **`49.59 MB/s`** (`355.7 fps`) | **`3/3` tiempo real holgado (`356–683 fps`)** `[MEDIDO]` |
| Velocidad C11 **Decodificación** (`720×1280`, 1 hilo) | **`76.78 MB/s`** (`550.8 fps`) | **`81.15 MB/s`** (`582.2 fps`) | **`46.86 MB/s`** (`336.2 fps`) | **`3/3` superan `25 MB/s` (`46.9–81.2 MB/s`)** `[MEDIDO]` |
| Hipótesis internas selladas de cada caja | **5/5 `CUMPLE`** | **4/5 `CUMPLE`**, `1 FALLA` (`H2 LOW64`) | **4/5 `CUMPLE`**, `1 FALLA` (`H2 LOW64`) | Convergencia honesta en límite físico de `LOW64` |

### Ley física / informacional descubierta en consenso `3/3` en Pregunta B
¿Por qué tres agentes totalmente aislados (`1 Neon` + `2 Helio`) convergieron entre `1,717,420 B` (`1.4872×`) y `1,737,099 B` (`1.4704×`), quedándose por debajo del `1.65×` (`1,548,012 B`) predicho en `P3`?  
Las **tres cajas demostraron empíricamente la misma barrera de entropía de Shannon**:
- La paleta simétrica de 8 niveles `LloydMax_Gauss` (`[-7.0, -4.37, -2.46, -0.80, +0.80, +2.46, +4.37, +7.0]`) **carece de nivel `0.0` (*deadzone*)**. Todo coeficiente cercano a cero cae al azar en `3` (`-0.797·s`) o `4` (`+0.797·s`).
- En consecuencia, el bit de signo `s = (c >= 4)` tiene entropía empírica **`H(s) = 0.99999 bpc` en `LOW64` y `0.99980 bpc` en `E2B`**, imponiendo un **piso incompresible de `712,588 B` (`1.000 bit/coef`) de puro ruido blanco de signos** en los 48 cuadros (`~23.7 MB` en `1,596` cuadros).
- **Consecuencia directa de ingeniería para `HZV v1.2.0` (`Modo V2`):** Al sustituir la paleta sin cero por un **cuantizador simétrico de 9 niveles con *deadzone* exacto en `0.0`** (`mag ∈ {0..4}`, donde `mag == 0` reconstruye `0.0` exacto y **emite `0` bits de signo**, emitiendo bit de signo únicamente cuando `mag > 0`) más **4 sub-bandas diádicas de secuenciamiento con máscara de sub-banda nula**, se rompe simultáneamente la barrera de `1.000 bit/coef` de ruido de signo **y** el piso de ruido de alta frecuencia de `±0.797·s` en cuadros `I` y `P`. `[DEMOSTRADO]` / `[MEDIDO]`

---

## 4. Contraste Estricto contra la Predicción Sellada del Orquestador (`P1..P4`)

Regla aplicada: **cero reinterpretación posterior**; toda cláusula que incumpla su umbral numérico sellado se declara `FALLA` con explicación física transparente.

| ID | Criterio sellado en `PREDICCION-SELLADA-avalancha-hzv-v12.md` | Medición multi-caja obtenida | Veredicto estricto |
|---|---|---|---|
| **P1** | En `>= 2/3` cajas `A1..A3`, a `0.25–0.35 bpp` (`±5%`), `ΔPSNR_Y_pooled >= +2.50 dB` vs `Control_0_SinMV` con `max_pixel_diff == 0`. | **`3/3` cajas superan ampliamente `+2.50 dB`**: `A1 = +4.59 dB`, `A2 = +4.45 dB`, `A3 = +4.75 dB` (media **`+4.60 dB`**), con `max_pixel_diff == 0` en las 3 cajas. | **`CUMPLE` (`3/3`)** |
| **P2** | En `>= 2/3` cajas `A1..A3`, detector ingenuo dispara `> 15%` de los 120 cuadros, y detector MC+Hist reduce `I-frames` totales en `>= 50%` manteniendo `ΔPSNR_Y_min >= +1.50 dB` vs `GOP=30`. | Aunque el detector MC+Hist eliminó el **100% de falsos positivos** (`[0,34]` vs `[0,34,79]` en `3/3` cajas; `-50%` en `I-frames` extra) y superó `+1.50 dB` de `PSNR_Y_min` en `2/3` cajas (`A1 = +5.84 dB`, `A3 = +3.67 dB`), el submuestreo espacial `2×2` (`720p -> 360p`) suavizó `p90_y` haciendo que el detector ingenuo disparara solo `3/120` (`2.5% < 15%`), por lo que la reducción de `I-frames` totales fue `3 -> 2` (`-33.3% < 50%`). | **`FALLA`** *(premisa en clip `360p` y conteo total `-33.3% < 50%`; `0` falsos positivos en `3/3` cajas)* |
| **P3** | En `>= 2/3` cajas `B1..B3`, factor `>= 1.65×` vs `CONTROL_0_BYTES`, `0` discrepancias, `20/20` `CRC-32` y `>= 25.0 MB/s` decode en C11. | Las `3/3` cajas cumplieron `0` discrepancias, `20/20` `CRC-32` y `46.9–81.2 MB/s` decode (`2×–3.2×` sobre `25 MB/s`), pero convergieron en **`1.4872×` (`B1`), `1.4779×` (`B2`), `1.4704×` (`B3`)** (`< 1.65×`), demostrando la barrera de Shannon de `1.000 bpc` del signo sin *deadzone*. | **`FALLA`** *(umbral `1.487× < 1.65×` por techo físico de signo sin nivel `0`; hallazgo clave para `v1.2.0`)* |
| **P4** | Integración `HZV v1.2.0` en `1,596` cuadros `720×1280`: bitrate video `<= 6.00 Mbps`, `.hzv` total `<= 46.00 MB` (con `4.80 MB` `HZ2`), `PSNR_Y >= 30.00 dB` pooled, `0` deriva y `CRC-32` válido. | **`4.29 Mbps` video (`28.53 MB`, `-90.1%` vs `v1.1`)**, **`.hzv` total `33.33 MB`** (`33,332,798 B` incl. `4.80 MB` `HZ2` lossless; **`8.77×` menor** que `292.26 MB` de `v1.1`), **`PSNR_Y = 31.50 dB` pooled** (`31.67 dB` medio, `30.03 dB` mín., `U=39.26 dB`, `V=38.14 dB`), **`37` cortes** (vs `381` en `v1.1`), **`max_abs_pixel_diff == 0`** (`SHA-256` exacto), **`24/24` `CRC-32` rechazados**, `11/11` kernels `sm_75` con `0` spills, `163.1 FPS` GPU enc / `1,647.0 FPS` GPU dec. | **`CUMPLE`** |

---

## 5. Resumen Final del Ciclo `/avalancha` (`P1..P4`)

- **Predicciones cumplidas:** **`2 / 4` (`P1: CUMPLE`, `P4: CUMPLE`)**; **predicciones fallidas declaradas sin reinterpretación:** **`2 / 4` (`P2: FALLA`, `P3: FALLA`)**.
- **Valor científico del doble ciego:** Las dos fallas parciales (`P2` por suavizado espacial `2×2` del sub-clip `360p` aunque con `0` falsos positivos en `3/3` cajas, y `P3` por la barrera física de Shannon de `1.000 bit/coef` del signo en una paleta sin nivel `0.0` descubierta independientemente por `B1`, `B2` y `B3`) revelaron exactamente la modificación estructural necesaria (cuantizador simétrico de 9 niveles con *deadzone* exacto en `0.0` + 4 sub-bandas diádicas FP16 + ME `16×16` + `BinRC` C11 + detector `mc_mad + hist_L1_orig`) que permitió a **HZV v1.2.0** reducir el video real completo de **`292.26 MB` (`43.23 Mbps`, `29.45 dB`) a `33.33 MB` (`4.29 Mbps`, `31.50 dB` pooled, `30.03 dB` mín., `0` deriva)** en la **NVIDIA GeForce GTX 1650 (`sm_75`, 50 W)**. `[MEDIDO]` / `[EXACTO]`

