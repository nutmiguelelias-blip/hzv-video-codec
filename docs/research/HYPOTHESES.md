# Hipótesis matemáticas y criterios de refutación

Este documento formaliza los experimentos de HZV. Son propuestas de ingeniería
de compresión; no son resultados nuevos sobre cosmología ni soluciones de
problemas matemáticos abiertos. La investigación previa y bibliografía están
en [HZV-LEGO-RESEARCH.md](HZV-LEGO-RESEARCH.md).

## Modelo común

Sea una secuencia de muestras de luminancia
\(X=(X_t)_{t=1}^{T}\), con \(X_t\in\{0,\ldots,255\}^{H\times W}\).
Para un codificador \(E_\theta\) y decodificador fijo \(D\), definimos

\[
 B_\theta=E_\theta(X),\quad \widehat X_\theta=D(B_\theta),\qquad
 L_\theta=8|B_\theta|,\qquad
 d_\theta=\frac{1}{THW}\sum_{t,i,j}(X_{tij}-\widehat X_{\theta,tij})^2.
\]

El tamaño incluye el contenedor completo. La fidelidad, coste temporal y memoria
son objetivos diferentes: minimizar \(J=d+\lambda L\) no demuestra minimizar
tiempo ni conservar toda información legible. Medimos por separado PSNR,
SSIM, puntuación Carta, tiempo y memoria. Para error cero se registra `null`
en PSNR y un indicador exacto, evitando interpretar infinito como una curva RD.
La comparación de curvas usa solo el dominio de PSNR común, sin extrapolar
[Herglotz et al., 2024; ITU-T, 2020].

## H1: tasa adaptativa por contexto

Para magnitud \(m\in\{0,1,2,3,4\}\) y contexto \(c\) (banda y bin de
escala FP16), el estimador usado es

\[
 \widehat p_t(m\mid c)=\frac{n_t(c,m)+\alpha_{c,m}}
 {\sum_k(n_t(c,k)+\alpha_{c,k})},\qquad
 \widehat\ell_t(m,c)=-\log_2\widehat p_t(m\mid c)+\mathbf1_{m\ne0}.
\]

El término final representa el signo cuando la magnitud es no nula. La decisión
elige una magnitud según error de cuantización más \(\lambda\widehat\ell\).
Solo símbolos de tiles anteriores efectivamente elegidos actualizan el modelo;
todos los candidatos de un tile usan la misma instantánea. Los pseudoconteos
son positivos y los conteos se renormalizan para acotar memoria.

**Hipótesis experimental:** este proxy reduce bytes a calidad comparable frente
a los costes fijos actuales. **No es un teorema:** omite contextos vecinos,
grupos de ceros, terminación y otras dependencias del range coder. La propuesta
se inspira en separación entre estimación y escritura de rav1e, sin copiar su
algoritmo ni afirmar equivalencia. Se refuta en un clip si la curva empeora;
una ganancia pequeña no basta para compensar cualquier aumento de tiempo.

## H2: elección lossless según longitud realmente emitida

Para un tile, sean \(r_s\) y \(r_t\) los residuos de los predictores espacial
y temporal existentes. Si \(C(r)\) cuenta los bits que escriben los grupos Rice
de HZV, incluidos parámetro y escape, elegimos

\[
 p^*=\operatorname*{arg\,min}_{p\in\{s,t\}} C(r_p).
\]

En u8 cada grupo de 16 símbolos plegados \(z_i\) tiene coste

\[
 C_g(z)=\min\left(3+16\cdot9,
 \min_{k\in\{0,\ldots,6\}:\max_i(z_i\!\gg k)\le24}
 [3+\sum_i((z_i\!\gg k)+1+k)]\right).
\]

La regla u16 utiliza los límites y ancho de escape del escritor u16, no los
de FLAC. El mismo helper calcula coste y selecciona el parámetro de escritura.

**Propiedad demostrable bajo estos supuestos:** ambos predictores reconstruyen
exactamente el mismo original y cuestan el mismo bit de señalización de modo.
Por ello el mínimo no supera el coste de la elección anterior en cada tile;
la suma y su redondeo a bytes tampoco crecen. No se deduce una mejora temporal:
evaluar dos residuos puede costar más CPU. El antecedente es la selección por
coste de residuos en FLAC/FFV1; esta desigualdad se aplica a la sintaxis de HZV
[van Beurden y Weaver, 2024; Niedermayer et al., 2021].

## H3: escritura directa de metadatos

Sea \(N_t\) el número de tiles codificados en todos los planos. La variante
escribe los mismos valores directamente en sus posiciones finales del GOP:

\[
 B_{\rm copy}=B_{\rm base},\qquad
 M_{\rm copiado,base}-M_{\rm copiado,copy}=6\sum_t N_t\ \text{bytes}.
\]

La igualdad exige que los buffers destino tengan capacidad y no se solapen con
referencias aún vivas. No se eliminan buffers reservados ni transferencias GPU.
Se prueban identidad de archivo, límites de memoria y compatibilidad de decode.
La hipótesis de velocidad se mide aparte: eliminar trabajo pequeño puede no
superar el ruido de ejecución [FFmpeg AVBuffer/AVFrame; NVIDIA Best Practices].

## Protocolo congelado y alcance

Los ocho estados de las tres opciones se compilan por separado. Los modelos no
se ajustan con los clips de examen. Se publican filas por clip y configuración,
incluidos resultados negativos. Los tiempos incluyen inicio del proceso e I/O;
las métricas se calculan fuera del intervalo medido. Las salidas experimentales
se abren con el decodificador baseline.

El primer corpus es procedural, gris SDR, con Carta de posición conocida y
fondos Forge: no representa vídeo natural, HDR, captura de cámara ni la
localización de la hoja Carta completa. Los resultados no justifican una
afirmación de superioridad general.

## Nueva inspiración solicitada: pendiente del contenido verificable

El usuario proporcionó el [post de X de @isjuustadream](https://x.com/isjuustadream/status/2136697152277754309)
para una cuarta hipótesis. La búsqueda no recuperó ese post y el navegador
de este entorno devolvió `ERR_TUNNEL_CONNECTION_FAILED`. Se solicitó su texto
y la descripción de la imagen/vídeo. No se atribuye ninguna afirmación a esa
fuente mientras no pueda leerse. La formulación y prueba específica quedan
pendientes de ese dato; las hipótesis H1–H3 anteriores no se presentan como
derivadas del post.
