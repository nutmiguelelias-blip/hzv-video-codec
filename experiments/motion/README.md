# HZV y el movimiento de medio píxel

**El modo experimental `vhalf` redujo la tasa media un 31,58 % a igual
PSNR de luminancia frente a `v20`** en seis escenas naturales cortas de
320 × 180. En CPU, al mismo ajuste de calidad, la mediana del tiempo de
codificación subió un 26,38 % y la de decodificación un 9,15 %.
La mejora de luminancia no se trasladó de manera uniforme al color ni a la
estructura. Por eso se mantiene `v20` como modo predeterminado.

![Ahorro por escena frente a v20](results/motion.png)

## Resultados

El intervalo es el de PSNR-Y compartido por los dos perfiles. Un BD-rate
negativo indica que vhalf necesita menos bits. La última columna muestra
la diferencia media de SSIM-Y en ese intervalo, también a igual PSNR-Y.
Los valores negativos de esa columna señalan pérdida de similitud estructural.

| Escena | Intervalo (dB) | BD-rate | Sensibilidad lineal | Δ SSIM-Y |
|---|---:|---:|---:|---:|
| Giro de cámara · blue_sky | 24,40–34,39 | −32,65 % | −32,41 % | +0,00499 |
| Peatones · pedestrian_area | 26,47–33,63 | −35,33 % | −35,20 % | +0,02196 |
| Tráfico · rush_hour | 26,82–34,03 | −31,49 % | −31,38 % | +0,01012 |
| Estación · station2 | 27,79–33,22 | −19,89 % | −19,85 % | −0,01140 |
| Flor y abeja · sunflower | 26,53–33,64 | −29,77 % | −29,71 % | −0,00245 |
| Seguimiento · tractor | 24,08–32,28 | −40,37 % | −40,15 % | −0,01165 |
| **Media** | | **−31,58 %** | **−31,45 %** | **+0,00193** |

**De dónde procede el ahorro.** A Q=75, la suma de los seis archivos pasó de
633.765 a 477.317 bytes. Los vectores de movimiento costaron 8.934 bytes más,
mientras que los datos AC ocuparon 156.173 bytes menos. El resto del cambio se
reparte entre escalas, niveles y DC. En peatones en particular, el tamaño pasó
de 104.609 a 87.834 bytes, PSNR-Y de 30,86 a 32,08 dB y SSIM-Y de 0,834 a 0,885.

**Límites.** En los 48 pares a igual Q, el tamaño mediano relativo bajó un
15,74 % y el PSNR-Y nunca fue inferior. Bajó SSIM-Y en 7 pares, PSNR-U en 24 y
PSNR-V en 18. Ambos modos usaron dos GOP de 24 cuadros en todos los pares.
El mayor ahorro a igual PSNR-Y se dio en el seguimiento del tractor, que
también tuvo la mayor caída media de SSIM-Y a igual PSNR-Y. Antes de ampliar
el perfil conviene evaluar un coste conjunto de luminancia y color, medir
la calidad percibida y repetir en escenas nuevas de mayor resolución.

**Qué ocurre si se fija la tasa.** Como análisis secundario, se interpoló
cada métrica respecto al logaritmo de la tasa (kbit/s) usando PCHIP sobre
la intersección de ambas curvas. El promedio de la diferencia vhalf menos
v20, integrado uniformemente en ese eje, fue positivo para cada métrica en
cada escena. Esto no implica que cada punto individual mejore. Esta comparación
da a ambos modos el mismo presupuesto de bits. La tabla anterior permite
que vhalf gaste menos bits para alcanzar el mismo PSNR-Y.

| Escena | Tasa común (kbit/s) | Δ PSNR-Y (dB) | Δ SSIM-Y | Δ PSNR-U (dB) | Δ PSNR-V (dB) |
|---|---:|---:|---:|---:|---:|
| Giro de cámara | 82,4–870,8 | +1,565 | +0,02726 | +0,465 | +0,384 |
| Peatones | 86,0–623,9 | +1,671 | +0,06819 | +0,214 | +0,194 |
| Tráfico | 59,1–457,0 | +1,387 | +0,04188 | +0,114 | +0,341 |
| Estación | 31,4–250,7 | +0,523 | +0,00879 | +0,102 | +0,036 |
| Flor y abeja | 52,6–363,5 | +1,243 | +0,03466 | +0,624 | +0,476 |
| Seguimiento | 78,0–1058,1 | +1,566 | +0,05141 | +0,349 | +0,656 |
| **Media** | | **+1,326** | **+0,03870** | **+0,311** | **+0,348** |

**Referencia externa.** En una comparación directa con `vhalf` y su propio
intervalo común por escena, libx264 en Matroska todavía necesitó un **40,41 %
menos** de tasa media a igual PSNR-Y. Esta referencia usa una configuración
restringida y el tamaño del archivo completo. No mide el rendimiento óptimo
de H.264.

**Datos de la corrida.** Se midieron 132 configuraciones y 396 pares de
codificación y decodificación después de calentar. Los cinco ficheros permiten
revisar [mediciones y huellas por punto](results/points.csv),
[curvas respecto a v20](results/curves.json), [resumen y comparación directa
con x264](results/summary.json), [entorno y fuentes](results/environment.json)
y [comandos y tiempos individuales](results/timings.json.gz).
El [programa del informe](report.py) comprueba fuentes, repeticiones, medianas
y curvas antes de publicar. Los valores son mediciones del proyecto.

## Hipótesis y modelo

En una traslación de cámara, una textura puede desplazarse una fracción de píxel
entre cuadros. Si se reduce el error de predicción, el codificador puede gastar
menos bits en el residuo que los que añade al describir el movimiento [1].
La hipótesis comprobable fue que el perfil completo reduce la tasa a igual PSNR
de luminancia frente a `v20`. Se mide la diferencia sobre los archivos finales.

En cada plano por separado, para cada bloque de 16 × 16, el codificador prueba
vectores $m=(m_x,m_y)$ con componentes enteras de −32 a 30. El desplazamiento
es $m/2$ en muestras del propio plano. Para cada eje se escribe
$m_i=2a_i+f_i$, con $a_i=\lfloor m_i/2\rfloor$ y $f_i\in\{0,1\}$.
Para $w_0(f)=2-f$ y $w_1(f)=f$, la predicción a partir de la última
reconstrucción $R$ es

$$
P_m(x,y)=\left\lfloor
\frac{2+\sum_{i=0}^{1}\sum_{j=0}^{1} w_i(f_x)w_j(f_y)
R(x+a_x+i,y+a_y+j)}{4}
\right\rfloor.
$$

Cada coordenada de lectura se limita al borde de su plano. La suma se redondea
una sola vez, hacia arriba en caso de empate. En particular, $-1$ representa
$-0.5$ muestras y se descompone como $2(-1)+1$. Tanto el codificador como el
decodificador usan esta misma reconstrucción, incluido el redondeo.

La búsqueda minimiza entre los candidatos visitados

$$
J_B(m) = \sum_{p\in B} (X(p)-P_m(p))^2 +
\lambda_{mv}\,\widehat L(m\mid m_{prev}).
$$

Se conserva la búsqueda entera gruesa y su refinamiento local. El coste
estimado del vector se expresa en las nuevas unidades. Se visitan hasta ocho
vecinos de medio píxel del ganador entero y se exige mejora estricta para
reemplazarlo. Esta heurística no garantiza el mínimo global. El perfil modifica
la elección de vectores, el coste estimado y la predicción. Los resultados
miden su efecto conjunto. El detector de corte también usa el error de movimiento.
Véanse [implementación](../../portable/src/hzv_modev.c) y
[contenedor](../../portable/src/hzv_container.c).

## Uso y compatibilidad

```sh
make -C portable
portable/build/hz video encode entrada.y4m salida.hzv --mode vhalf --quality 75 --gop 24
portable/build/hz video verify salida.hzv
portable/build/hz video decode salida.hzv reconstruido.y4m
```

Perfil experimental de la biblioteca portable C99 para **YUV 4:2:0 a 8 bits**.
El byte de modo es 128 en la cabecera HZV1 y cada GOP se identifica con
`HZVH`. Conserva el diseño de HZV3 y la entropía H2PL. Los vectores tienen
unidades distintas. Se necesita el decodificador de esta rama. Los archivos
predeterminados siguen usando `v20`. La implementación CUDA y los cuadernos
de Colab siguen usando su motor anterior. No miden este perfil.

Las pruebas incluyen desplazamientos conocidos, signos negativos, diagonales,
bordes, límites, reconstrucción sin deriva, rechazo con CRC válidos pero modo o
formato incoherentes, tuberías, dimensiones impares y acceso por índice con
la bandera VFR sobre una entrada de cadencia constante.
Al repetir las 48 configuraciones de referencia con el ejecutable anterior
([0b2d010](https://github.com/nutmiguelelias-blip/hzv-video-codec/commit/0b2d010844b777a64f0f765c107f01dc0d3de613))
en modo predeterminado, coincidieron las 48 huellas de los archivos HZV y
las 48 de los Y4M reconstruidos con las de `v20` de esta rama.

## Protocolo reproducible

Desde la raíz, en Linux, con compilador C99, Make y FFmpeg con libx264 y
ffprobe. La descarga de los seis prefijos suma unos 896 MB. Las salidas y
vídeos se guardan fuera del repositorio. El directorio de la corrida debe ser nuevo.

```sh
python -m pip install -r experiments/requirements.txt matplotlib==3.10.8
python -B portable/tests/run_host_tests.py --cc gcc --build-dir build-motion-host
python -B experiments/motion/corpus.py --out ../hzv-motion-data
python -B experiments/motion/benchmark.py --manifest ../hzv-motion-data/manifest.json \
  --out ../hzv-motion-run --x264 --repeats 3
python -B experiments/motion/report.py ../hzv-motion-run ../hzv-motion-report --plot
```

* Seis secuencias naturales de Taurus Media Technik [2], los primeros 48 cuadros
  de cada una, sin audio. Lanczos de 1920 × 1080 a 320 × 180, 25 fps, 1,92 s por
  escena. Se asume rango limitado porque falta la etiqueta original. Se comparan
  las muestras YUV directamente. [Permiso, preparación y huellas](CORPUS.md).
* Un ejecutable de un hilo para ambos perfiles. GOP máximo 24. Calidades HZV
  24, 35, 45, 55, 65, 75, 85 y 95. Referencia externa FFmpeg/libx264 [3],
  preset medium, CRF 46, 40, 34, 28, 22 y 16, un hilo, una referencia, sin
  cuadros B, GOP 24 sin detección adaptativa de corte. Se incluyen cabeceras e
  índices tanto en HZV como en Matroska. Los números de CRF y Q no se equiparan.
* Orden aleatorio por pasada, semilla 196703, una pasada de calentamiento y tres
  cronometradas. Se verifica que archivo y decodificación repitan sus respectivas
  huellas. Los tiempos incluyen inicio de proceso y E/S. Las métricas se calculan
  aparte. Para cada par escena/Q se divide la mediana de vhalf por la mediana de
  v20. Se toma la mediana de esos 48 cocientes. El campo de memoria del proceso
  auxiliar puede incluir memoria heredada y se excluye del análisis.
* PSNR por plano con pico 255 y MSE de todas las muestras del clip. SSIM de Y
  medio por cuadro, ventana gaussiana de sigma 1,5 y covarianza poblacional [4].
  El MSE de la primera diferencia temporal del error es un diagnóstico auxiliar
  sin compensación de movimiento. No mide directamente la percepción del parpadeo.
* Para cada escena se interpola el logaritmo de bytes respecto a PSNR-Y con
  PCHIP en el intervalo común $[l,h]$ [5]. A igual duración el cociente de
  bytes coincide con el de tasas. Se publica además una sensibilidad lineal.
  No se extrapolan curvas ni se eliminan puntos para imponer monotonía.

$$
\mathrm{BD} = 100 \left[\exp\left(
\frac{1}{h-l}\int_l^h (\ln B_{candidato}(s)-\ln B_{base}(s))\,ds
\right)-1\right].
$$

La media aritmética concede el mismo peso a cada escena. El signo negativo
indica ahorro. Las 288 imágenes pertenecen a seis series temporales. El
resultado no permite inferir el ahorro para HD, vídeo largo, 10 bits, otras
cámaras o una GPU. Tampoco se evaluó calidad subjetiva.

## Bibliografía

1. B. Girod (1993). [Motion-compensating prediction with fractional-pel accuracy](https://doi.org/10.1109/26.223785).
   *IEEE Transactions on Communications*, 41(4), 604–612.
2. Taurus Media Technik (2001). [1080p test sequences, ficha de producción y permiso](https://media.xiph.org/video/derf/ftp.ldv.e-technik.tu-muenchen.de/pub/test_sequences/1080p/ReadMe_1080p.txt).
   Distribución de [Xiph.Org](https://media.xiph.org/video/derf/).
3. FFmpeg Developers. [libx264, opciones del codificador](https://ffmpeg.org/ffmpeg-codecs.html#libx264_002c-libx264rgb).
   [Documentación de escalado](https://ffmpeg.org/ffmpeg-scaler.html).
4. Z. Wang, A. C. Bovik, H. R. Sheikh y E. P. Simoncelli (2004).
   [Image quality assessment: From error visibility to structural similarity](https://doi.org/10.1109/TIP.2003.819861).
   *IEEE Transactions on Image Processing*, 13(4), 600–612.
5. C. Herglotz et al. (2024). [The Bjøntegaard Bible: Why Your Way of Comparing Video Codecs May Be Wrong](https://doi.org/10.1109/TIP.2023.3346695).
   *IEEE Transactions on Image Processing*, 33, 987–1001.
