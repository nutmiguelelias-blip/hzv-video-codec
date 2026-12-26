# Resultados de integración HZV + Forge + Carta

Mediciones nuevas sobre el núcleo portátil C99 y un corpus procedural controlado. No son resultados de CUDA ni una comparación general de vídeo natural.

## Resultados principales en los clips de examen

| Experimento | Tamaño/calidad | Cambio de tiempo de codificación |
|---|---|---|
| Rice por coste real | -0.1010% bytes agregados; 330,617 → 330,283 B; reconstrucción exacta | +5.79% mediana de razones por clip |
| RD contextual | +0.345% BD-rate medio entre 3 clips comparables; negativo es ahorro | +2.40% mediana por clip/punto |
| Menos copias | Archivos idénticos al baseline | -0.11% mediana por clip/punto; no implica aceleración robusta |

Los porcentajes de tiempo positivos indican más tiempo. Son procesos CLI cortos, incluidos inicio e I/O; diferencias pequeñas pueden ser ruido. El promedio BD asigna igual peso a cada clip, no a cada fotograma.

## Curvas de examen, por clip

| Clip | BD-rate RD frente a base | Intervalo PSNR común |
|---|---:|---|
| exam_cuts | -0.340% | 29.68–34.63 dB |
| exam_motion | +1.045% | 28.66–32.86 dB |
| exam_static | +0.330% | 29.83–34.69 dB |

![Curvas de examen](curves.png)

Los puntos x264 son una referencia externa con preset medium y GOP/B-frames predeterminados. HZV usa GOP=4. No son perfiles igualados de latencia; los tiempos cortos están dominados en parte por arranque. FFV1 se compara solo en modo sin pérdida.

## Qué quedó integrado y corregido

- Evaluador Forge y lector/calificador Carta reales, con commits, hashes y licencias conservadas. El adaptador usa posiciones de parches conocidas y targets separados para desarrollo/examen.
- Compilación estricta GCC sin desactivar advertencias; comprobaciones de tamaño para 32 bits preservadas.
- CI ya no captura su propia aserción de rechazo de corrupción: exige el error CRC esperado.
- Y4M conserva la tasa de cuadros de origen; 24/1 y 30000/1001 ya no se convierten silenciosamente a 30/1.
- Tres opciones de encoder independientes, apagadas por defecto. No cambia la sintaxis de los archivos ni el decodificador.

## Controles ejecutados

- 8 configuraciones: 104 decodificaciones de vectores, 104 codificaciones y 32 controles de tasa de cuadros.
- Salidas con flags decodificadas por el baseline. Modo L exige igualdad de muestras; copy exige identidad de archivo; Rice no puede aumentar el tamaño de los casos comprobados.
- Los controles del banco cubren identidad, error conocido, claves invertidas, abstención y hashes de proveedores; BD-rate tiene controles analíticos de 0% y −20%, ausencia de solapamiento y curvas no monótonas.

## Reproducibilidad y límites

- Equipo/compilador: `Linux-6.18.64-x86_64-with-glibc2.41`; `cc (Debian 14.2.0-19) 14.2.0`. Versiones, hashes de fuentes/binarios y comandos completos en environment.json/results.json.gz.
- Corpus: 6 clips, 256×256, 8 cuadros por clip, 24 FPS; tres familias por split.
- 5 repeticiones medidas y una de calentamiento por configuración; orden aleatorio con semilla fija; evaluación fuera del cronómetro.
- Corpus gris SDR con U/V neutros. No valida detalle cromático natural, HDR, cámara, voces ni música. Los cortes coinciden con frontera GOP y no evalúan el detector automático.
- BD-rate: PCHIP de log(bytes) sobre PSNR pooled; cuatro puntos, solo intervalo compartido. Los puntos brutos están disponibles; diferencias pequeñas requieren más puntos y más clips [R8].
- La velocidad de copias requiere una corrida dedicada más larga antes de activarla por rendimiento. Se eliminan seis bytes de copia por tile, no transferencias CUDA ni todas las copias del sistema.
- Ninguna clave Carta se entrega al encoder. La clave solo genera el patrón y califica decisiones después de leerlo.

## Fuentes y formulación

Investigación previa: [bibliografía comentada](../HZV-LEGO-RESEARCH.md), [BibTeX R1–R14](../references.bib). Formulación: [hipótesis y supuestos](../HYPOTHESES.md). Implementación: [contrato de flags](../../../portable/EXPERIMENTS.md). Datos nuevos: [CSV](clips.csv), [filas y comandos JSON comprimidos](results.json.gz), [resumen](summary.json), [entorno](environment.json), [corpus sellado](manifest.json).

La herramienta específica Deep Research de ChatGPT no estaba disponible; se realizó investigación web/académica de fuentes primarias. El post de X solicitado posteriormente no pudo leerse y no se le atribuye ninguna hipótesis. Su integración queda pendiente de recibir el contenido.

## Verificación temporal adicional de copias

512×512, 24 cuadros, GOP=12, q=80; dos calentamientos y once pares medidos por clip, orden aleatorio. Archivos idénticos en todos los pares.

| Clip | Mediana del cambio de tiempo por par | Rango observado entre pares |
|---|---:|---:|
| exam_static | +0.67% | -7.16% a +11.98% |
| exam_motion | +1.11% | -10.31% a +3.51% |
| exam_cuts | +1.39% | -3.47% a +8.86% |

No se demostró aceleración: las medianas fueron mayores y la variación entre pares fue apreciable. La igualdad de bytes sí quedó comprobada. [Datos completos](copy-results.json).

## Decisión

Mantener las tres opciones apagadas por defecto. Rice ofrece ahorro exacto pero marginal con coste de CPU; RD no demuestra mejora global y su delta es pequeño frente a las limitaciones de interpolación/corpus; la eliminación de copias no acelera estos ensayos. Las correcciones GCC/CI/FPS y el banco reproducible sí quedan aplicados.

Pruebas adicionales locales: 22/22 vectores de audio, 20/20 recodificaciones HZA exactas, 13/13 vectores de vídeo del harness y checks de corrupción/truncamiento; 16 tests Python del banco/BD/CI. La comprobación funcional CPU de CI se ejecutó con la biblioteca C11 real (vídeo impar y audio PCM24/FLOAT32), con rechazo CRC esperado. ASan+UBSan pasó los casos del encoder y los vectores de vídeo; detección de fugas no ejecutada por limitación ptrace del entorno. Clang y GCC32 quedan para CI.
