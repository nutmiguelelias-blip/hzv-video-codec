# Previo bibliográfico para HZV: costes, contextos y memoria

Referencia metodológica complementaria **[R14]**: ITU-T (2020),
*Working practices using objective metrics for evaluation of video coding
efficiency experiments*, HSTP-VID-WPOM, aprobado el 3 de julio de 2020;
referencias corregidas en marzo de 2025.
[Documento oficial](https://www.itu.int/dms_pub/itu-t/opb/tut/T-TUT-ASC-2020-HSTP1-PDF-E.pdf).
Se utiliza para distinguir calidad por secuencia, comparación de curvas y
solapamiento; no convierte un corpus procedural pequeño en prueba general.

Antecedentes de fuentes primarias y código oficial para orientar los experimentos de HZV. Las aplicaciones a HZV indicadas abajo son propuestas de ingeniería; ninguna demuestra por sí sola una mejora en HZV. Enlaces de ramas `master` y documentación `trunk` son móviles: antes de importar código se debe fijar revisión.

Las claves [R1]–[R13] corresponden exactamente a las entradas de [references.bib](references.bib). [R1]–[R10] son antecedentes externos; [R11]–[R13] identifican las revisiones de software consultadas. No se atribuyen resultados nuevos de HZV a los artículos externos.

## [R1] FLAC: sintaxis que determina el coste real

**M.Q.C. van Beurden y A. Weaver (2024). _Free Lossless Audio Codec (FLAC)_, RFC 9639. DOI: 10.17487/RFC9639.** [Texto oficial](https://www.rfc-editor.org/rfc/rfc9639.html), especialmente §§4.3–4.4 y 9.2.5–9.2.7.

La especificación separa predictor, muestras iniciales y residuo Rice particionado; cada partición tiene parámetro y posible escape de longitud fija. Aplicación: seleccionar el predictor lossless contando **todo** lo que el bitstream HZV escribe, no solo suma de residuos absolutos: identificador de modo, warmup, parámetros, escapes, alineación y residuo. Para un Rice ordinario, el coste de un símbolo plegado es cociente + 1 + k; si HZV introduce un escape, prevalece su propia sintaxis.

**No importar:** límites de subframe, canales o sintaxis FLAC como requisitos HZV. La RFC define el formato, no impone una búsqueda exhaustiva óptima del encoder.

## [R2] libFLAC: el coste exacto también cuesta tiempo

**Josh Coalson / Xiph.Org Foundation (2000–2025, código consultado en `master`). _libFLAC stream_encoder.c_.** [Fuente oficial](https://github.com/xiph/flac/blob/master/src/libFLAC/stream_encoder.c).

`evaluate_fixed_subframe_`, `evaluate_lpc_subframe_` y la comparación de `_candidate_bits` muestran selección por coste codificado estimado. El encabezado desactiva `EXACT_RICE_BITS_CALCULATION` y `ENABLE_RICE_PARAMETER_SEARCH`: explica que las aproximaciones suelen quedar a menos de 0.1 % de la opción exacta/óptima en su experiencia. Es una declaración de sus mantenedores, no un resultado trasladable a HZV.

**Aplicación:** comparar tres variantes: selección actual, shortlist barata seguida de coste real, y búsqueda completa. Reportar bytes y tiempo; conservar la variante más barata si la mejora es insignificante. **No importar:** su 0.1 % como cota para HZV ni supuestos de audio sobre imágenes. Preservar avisos si se reutiliza código.

## [R3] JPEG-LS / LOCO-I: modelar la imagen antes de complicar la entropía

**Marcelo J. Weinberger, Gadiel Seroussi y Guillermo Sapiro (2000). _The LOCO-I Lossless Image Compression Algorithm: Principles and Standardization into JPEG-LS_. IEEE TIP 9(8), 1309–1324. DOI: 10.1109/83.855427.** [Artículo](https://www.sfu.ca/~jiel/courses/861/ref/LOCOI.pdf), [registro bibliográfico](https://pubmed.ncbi.nlm.nih.gov/18262969/).

Combina predicción local, contextos sencillos, códigos Golomb adaptados y tratamiento de regiones de baja entropía. **Aplicación:** para imagen lossless y pantallas, ensayar contextos de gradientes y modos de regiones constantes; medir si se reduce residuo o señalización antes de reemplazar el codificador. Ofrece un antecedente directo para diseño ligero, no una exigencia de redes neuronales.

**No importar:** todo JPEG-LS ni afirmar que una mejora observada en imágenes fijas garantiza mejora de video interframe. Si HZV ya usa MED, el aporte nuevo estaría en contextos/run mode/adaptación, no en volver a añadir MED.

## [R4] FFV1: referencia práctica para archivo lossless

**Michael Niedermayer, Dave Rice y Jérôme Martinez (2021). _FFV1 Video Coding Format Versions 0, 1, and 3_, RFC 9043. DOI: 10.17487/RFC9043.** [Especificación oficial](https://www.rfc-editor.org/rfc/rfc9043.html).

Describe video intra sin pérdida, predicción y contextos, slices, características de imagen y comprobaciones por CRC. **Aplicación:** usarlo como baseline de archivo, con idéntico formato de píxel/profundidad y recuperación exacta; estudiar cómo independencia de slices facilita paralelismo y limita propagación de errores. Comparar compresión junto con memoria, velocidad y acceso parcial.

**No importar:** un formato completo solo para añadir una función. CRC sirve para integridad accidental; no equivale a autenticación. La especificación de bitstream no reemplaza pruebas de entradas malformadas del decoder HZV. No mezclar este baseline lossless con curvas de calidad de modos con pérdida.

## [R5] rav1e: contador de bits y rollback para decisiones RD

**AOMedia y colaboradores de rav1e (copyright 2001–2016 / 2017–2022; versión `master` consultada). _src/ec.rs_.** [Fuente oficial](https://github.com/xiph/rav1e/blob/master/src/ec.rs).

Una interfaz `Writer` admite contador, grabador de tokens y escritor real. `symbol_bits`, `tell_frac`, `checkpoint` y `rollback` permiten evaluar decisiones sin generar todos los bytes; los símbolos pueden actualizar CDF. **Aplicación:** abstraer la escritura de entropía HZV para que el coste use sus contextos reales. Evaluar cada candidato desde el mismo estado y restaurar **también** las probabilidades modificadas, no solo el contador. Validar el estimador contra tamaños reales, incluidos finales y alineación.

**No importar:** tablas AV1 o constantes de lambda al FWHT de HZV. `tell_frac` es coste fraccionario aproximado, no longitud final exacta de archivo. Una buena estimación RD tampoco prueba ventaja perceptual. Si se copia código, atender BSD y los avisos AOM indicados en el archivo.

## [R6] AV1: piezas específicas para pantallas

**Peter de Rivaz y Jack Haughton / Alliance for Open Media (2018; versión 1.0.0 con Errata 1, 2019). _AV1 Bitstream & Decoding Process Specification_.** [PDF aprobado](https://aomediacodec.github.io/av1-spec/av1-spec.pdf).

Las herramientas de pantalla incluyen paletas e intra block copy. La copia tiene restricciones de disponibilidad y distancia sobre regiones ya reconstruidas para permitir decodificación por etapas. **Aplicación:** corpus separado de UI, texto, diapositivas y gráficos; estudiar una paleta pequeña por bloque y copia de regiones repetidas si las estadísticas justifican el coste. Ambos necesitan contabilizar señalización y modificar de forma explícita la sintaxis/versionado si no existen ya.

**No importar:** las herramientas completas antes de medir. Ni eliminar restricciones de referencias ni asumir que funcionan mejor sobre cámara natural. El HTML de trabajo advierte que no es la versión aprobada; este informe usa el PDF aprobado para el antecedente normativo. Ninguna afirmación jurídica de ausencia de patentes se deduce de esta consulta.

## [R7] FFmpeg: propiedad de buffers y copias evitables

**FFmpeg developers (documentación continua, `trunk`). _AVBuffer / AVFrame API_.** [AVBuffer](https://www.ffmpeg.org/doxygen/trunk/group__lavu__buffer.html), [AVFrame](https://www.ffmpeg.org/doxygen/trunk/group__lavu__frame.html).

`av_buffer_ref` comparte almacenamiento; `av_buffer_make_writable` y `av_frame_make_writable` evitan copia cuando el buffer ya es exclusivo y copian cuando hace falta. **Aplicación:** documentar propiedad y vida útil en los bordes Python/C/GPU, reutilizar scratch por contexto y cambiar buffers por intercambio de referencias donde sea correcto. Medir bytes copiados, asignaciones por frame y tiempo end-to-end; distinguirlo del tiempo del kernel.

**No importar:** una dependencia FFmpeg para obtener esta disciplina. No hacer escrituras in-place sobre referencias todavía usadas por predicción, GPU o salida. Cero copias no es objetivo absoluto: layouts, stride, alineación y propiedad pueden exigir una copia. Estas APIs no garantizan por sí solas cero transferencias CPU/GPU.

## [R8] BD-rate: comparación que puede sostener una afirmación

**Christian Herglotz et al. (preprint 2023; IEEE TIP 33, 987–1001, 2024). _The Bjøntegaard Bible — Why your Way of Comparing Video Codecs May Be Wrong_. DOI: 10.1109/TIP.2023.3346695.** [Artículo de los autores](https://arxiv.org/abs/2304.12852), [registro institucional](https://cris.fau.de/publications/317562068/).

Analiza errores de interpolación de BD con distintas métricas y tipos de contenido. Recomienda examinar diferencias de curvas y tratar con cuidado métricas saturantes y diferencias pequeñas. **Aplicación:** barrer varios puntos de calidad por clip, limitarse al intervalo de calidad compartido, mostrar curvas y distribuir resultados por tipo de contenido. Usar más puntos cuando curvas/interpolación hacen dudosa una conclusión; acompañar PSNR con SSIM/VMAF según el caso y revisión visual.

**No importar:** BD-rate de un único punto, extrapolaciones fuera del solapamiento o una cifra agregada que esconda regresiones. Para lossless comparar tamaño/velocidad exactos: PSNR infinito no produce una curva RD útil.

## Orden experimental propuesto

1. Instrumentar bytes por componente, copias, memoria y tiempos separados de ejecución total/kernel [R7, R10].
2. Medir selección de predictor por coste real frente a baseline y shortlist, manteniendo el mismo decoder [R1, R2, R11].
3. Introducir contador contextual RD con pruebas de rollback, comparando predicción de bits contra emisión final [R5].
4. Evaluar paleta/copia solo después de confirmar oportunidad en corpus de pantalla; estos sí pueden exigir nueva sintaxis [R6].
5. Publicar curva/tamaño/velocidad por fuente independiente y sus regresiones [R8, R9]. No extrapolar desde variantes del mismo video.

La biblioteca más reutilizable aquí es el método: separar modelo, coste, escritura y memoria. Los resultados de los otros códecs no se convierten en resultados de HZV hasta ejecutar la comparación correspondiente.


## [R9] SSIM: medir estructura además de error cuadrático

**Zhou Wang, Alan C. Bovik, Hamid R. Sheikh y Eero P. Simoncelli (2004). _Image Quality Assessment: From Error Visibility to Structural Similarity_. IEEE TIP 13(4), 600–612. DOI: 10.1109/TIP.2003.819861.** [Página de los autores](https://www.cns.nyu.edu/~lcv/pubs/makeAbs.php?loc=Wang03), [artículo](https://www.cns.nyu.edu/pub/lcv/wang03-reprint.pdf).

SSIM aporta comparación estructural como complemento del error de píxel. **Aplicación:** publicar PSNR y SSIM con ventana, rango y muestreo definidos; añadir inspección de texto, bordes y estabilidad temporal. **No importar:** una única media SSIM como prueba de fidelidad perceptual total ni equiparar SSIM global simplificado con la versión local del artículo. El error cero y la recuperación exacta siguen siendo condiciones distintas.

## [R10] CUDA: optimizar transferencias antes de contar solo FPS de kernel

**NVIDIA (documentación continua). _CUDA C++ Best Practices Guide_, §10.1, Data Transfer Between Host and Device.** [Guía oficial](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#data-transfer-between-host-and-device).

Recomienda reducir transferencias CPU/GPU, conservar intermedios en dispositivo y agrupar transferencias pequeñas. Explica memoria fijada y transferencias asíncronas. **Aplicación:** perfilar el ciclo completo HZV, incluidos subida, descarga, compactación, serialización y sincronización; reutilizar buffers de GOP y comprobar si queda una ida/vuelta innecesaria. **No importar:** memoria fijada ilimitada ni concurrencia sin propiedad y dependencias claras; la guía advierte del coste de fijar memoria y del daño por exceso. La disponibilidad y beneficio de solapar transferencia/cómputo dependen del hardware y pipeline; no están medidos en esta revisión CPU.

## [R11] HZV: código base de los experimentos

**Miguel Elías Flores (2026). _hzv-video-codec_.** [Revisión consultada](https://github.com/nutmiguelelias-blip/hzv-video-codec/tree/144812cfa0ea0bb43912291c82ad47fd2d6fb94f): commit `144812cfa0ea0bb43912291c82ad47fd2d6fb94f`, del 20 de diciembre de 2026. Identifica el upstream base; los cambios experimentales del presente trabajo deben acompañarse de su propio commit y configuración al publicar resultados.

Las correcciones de compilación GCC y de aserciones CI son mantenimiento original de este código [R11]. No proceden de copiar una implementación de las fuentes [R1]–[R10]. El modo de selección Rice se inspira en contabilizar sintaxis [R1, R2]; cualquier proxy RD experimental sigue siendo un proxy y no debe denominarse contador contextual de rav1e [R5] si no reproduce sus responsabilidades. Reutilizar scratch adopta la disciplina de propiedad de buffers [R7], sin prometer ausencia de copias en todo el pipeline.

## [R12] VIDA Forge: piezas de evaluación y corpus

**Miguel Elías Flores (2026). _vida-forge_.** [Revisión consultada](https://github.com/nutmiguelelias-blip/vida-forge/tree/e400a7a1118400659a29c18924278e5fde07543b): commit `e400a7a1118400659a29c18924278e5fde07543b`, del 20 de diciembre de 2026.

`vida_forge/patterns.py` y `vida_forge/evaluator.py` son antecedentes internos para patrones de imagen y evaluación de bordes/detalle. Citar esta revisión cuando se adapten funciones o patrones. Un corpus nuevo inspirado en sus categorías no debe describirse como una copia de aquellos archivos. Las secuencias sintéticas requieren fuentes naturales independientes para sostener conclusiones generales.

## [R13] VIDA Carta: conservación de información legible

**Miguel Elías Flores (2026). _vida-chart / VIDA Carta_.** [Revisión consultada](https://github.com/nutmiguelelias-blip/vida-chart/tree/817cb653bed4a37b9260ba2d6cfa26e9719ebaf0): commit `817cb653bed4a37b9260ba2d6cfa26e9719ebaf0`, del 20 de diciembre de 2026.

`app/measure.js` es antecedente interno para evaluar patrones conocidos con resultados correctos, falsos y abstenciones. La idea ayuda a diseñar pruebas de legibilidad, pero no equivale a ejecutar Carta, disponer de OCR general ni demostrar exactitud sobre texto arbitrario. Si el benchmark presente no ejecuta esa función, su relación se limita a inspiración de diseño.
