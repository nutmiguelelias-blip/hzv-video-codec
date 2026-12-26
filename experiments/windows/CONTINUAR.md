# Continuar HZV en esta laptop

Este es un proyecto local para controlar Google Colab desde Windows. El cálculo
se quiere hacer en una H100 de Google. Habla en español. Miguel ya probó el
cuaderno y quiere recuperar el resultado sin repetir la prueba.

1. Comprueba el estado del servidor MCP del proyecto, hzv_colab. Usa su
   herramienta oficial open_colab_browser_connection una vez para abrir
   Colab en el navegador del usuario. Deja que el usuario elija la cuenta y
   autorice la conexión en Google. Nunca imprimas ni pidas el token de la URL,
   credenciales ni códigos de acceso. Si la respuesta es false, comprueba si
   la conexión terminó después del tiempo de espera antes de volver a abrirla.
   Si no aparecen las herramientas, el conector de Google pudo cancelar su
   tarea al cabo de 60 segundos. Reinicia solo hzv_colab en la configuración
   MCP si tienes esa opción y vuelve a intentar una vez. Conserva la máquina.
2. Vuelve a consultar las herramientas disponibles. El MCP de Google puede abrir
   un cuaderno vacío. Verifica el cuaderno y la máquina seleccionados antes de
   operar. No supongas que es la sesión anterior. No inicies una GPU, no cambies
   el acelerador ni ejecutes otra prueba con coste sin autorización expresa.
3. Busca primero en la carpeta local, en las descargas de Windows y, si están
   disponibles, en Drive y en la máquina de Colab ya conectada. Limita la búsqueda
   a informes hzv-debug-*.json, hzv-cuda_verified-*.json y copias de HZV_Movil
   o HZV_GPU con salidas guardadas. No ejecutes las celdas de una copia recuperada.
   Una conexión con el navegador tampoco prueba que haya una GPU activa.
4. Revisa el último intento. El informe completo exige CUDA en una H100, sm_90,
   14 kernels compilados y 8 decodificaciones verificadas entre CPU y GPU,
   para dos clips de 12 cuadros a 8 y 10 bits. Comprueba CRC, huellas de
   reconstrucción de cada archivo y tiempos de GPU positivos. Para un diagnóstico
   fallido, informa de la etapa y del error. No confundas el código de una celda
   ni una prueba en CPU con su resultado en H100.
5. Si la máquina caducó y no queda informe, explica qué se pudo recuperar.
   Si Miguel decide comenzar otra prueba, usa una sola máquina. Conserva una
   copia del informe en esta carpeta antes de liberar los recursos. El cuaderno
   autónomo está en experiments/colab/HZV_Movil.ipynb. La primera celda prueba
   el motor y la segunda muestra el informe sin repetir la codificación.

Esta carpeta incluye los cuadernos, fuentes de referencia y resultados anteriores.
El código completo vive en https://github.com/nutmiguelelias-blip/hzv-video-codec/pull/1
en la rama codex/vida-evaluation-experiments. La revisión de los cuadernos es
158ec600682ad8e19541136469c5d7053518e1e1. El motor de vídeo incluido en las
celdas corresponde a af5c46eed9234651487a1a19f4401eb9311ce81e.

Tras verificar el hardware, el objetivo de investigación es vídeo general,
personas, cámara y movimiento. Mantén las citas bibliográficas y separa
los resultados medidos de las hipótesis de predicción subpíxel.
