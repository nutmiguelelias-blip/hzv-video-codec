# HZV en Google Colab

**En iPhone** abre [HZV_Movil.ipynb](HZV_Movil.ipynb) en Colab con Safari y
pulsa ▶ junto a **1 · Comprobar y ejecutar HZV**. La conexión de Colab
indica que hay una máquina asignada. Para verificar la prueba busca **✓ CUDA
verificada** o **HZV · FALLO** en la salida de esa celda.

## Diagnóstico después de «GPU asignada»

Los dos cuadernos incorporan las fuentes de HZV. Tras abrirlos, el motor puede
compilarse sin conexión a GitHub, sin Git, sin montar Drive y sin iniciar una
sesión de la CLI. Se necesita mantener la conexión del navegador con Colab.
El cuaderno no intenta reconectar sesiones, solicitar una segunda máquina ni
sustituir CUDA por CPU de forma automática.

| Última etapa | Qué indica |
|---|---|
| No aparece «HZV iniciado» | El código aún no ha empezado en la máquina. Comprueba que la celda esté en ejecución. |
| GPU | Consulta de NVIDIA, modelo, memoria o arquitectura. Una consulta vacía o agotada se repite una vez. |
| DRIVER | El controlador debe permitir inicializar CUDA y acceder al dispositivo 0 desde el proceso del códec. |
| SOURCE | Se comprueba la huella del código de la revisión fijada antes de escribir las fuentes. |
| C11 / NVCC | Compilación local del motor de CPU o de los 14 kernels. |
| ENC / DEC | Codificación o lectura. El código de etapa identifica profundidad, codificador y, si aplica, decodificador. |
| VERIFY | Comprobación del informe, tiempos de GPU, reconstrucciones y CRC. |

Cada intento crea su propio archivo de progreso y limpia el resultado anterior
en memoria. Una interrupción puede dejar un JSON con estado `running` y el último
paso iniciado. Solo `cuda_verified` identifica un recorrido completo de GPU.
El archivo se guarda en **Archivos** de la máquina de Colab, no en Drive ni
en el teléfono. Destruir la máquina elimina esos archivos.

Usa la celda **2 · Informe del último intento** cuando quieras ver **Texto**
o solicitar **Descargar** sin codificar otra vez. Si la descarga falla, el
texto sigue disponible y puedes guardar el cuaderno con las salidas en Drive.
Una solicitud de descarga del navegador no confirma que el teléfono lo guardó [6].

## Procedencia y reproducción

Las celdas incluyen el lanzador legible y un paquete de 26 archivos de texto
UTF-8 (código y avisos de licencia) de la revisión [5], comprimido con zlib y
codificado en Base64. La huella SHA-256 del JSON descomprimido se comprueba
antes de compilar. Los cuadernos no incluyen binarios, credenciales ni salidas
de pruebas anteriores.

Para regenerar los cuadernos en la raíz del repositorio con la versión indicada
de las fuentes, instala `nbformat>=5.10,<6` y NumPy. Edita los archivos Python y
regenera los cuadernos con estos comandos.

```sh
python experiments/colab/make_notebooks.py
python -m unittest experiments.colab.test_hzv_colab experiments.colab.test_device experiments.colab.test_notebooks
```

## CLI de Google Colab

El [lanzador](hzv_colab.py) utiliza la CLI oficial de Google Colab 0.8.1. La
cuenta se autoriza en el equipo donde lo ejecutas. Quien abra el repositorio
solo obtiene el código de la prueba. Cada usuario autoriza su propia cuenta.

## Vincular la cuenta desde una terminal

En Linux o macOS con [uv](https://docs.astral.sh/uv/getting-started/installation/),
ejecuta este comando desde la raíz del repositorio. También funciona si
descargas solo el archivo y ajustas la ruta.

```sh
uv run --script experiments/colab/hzv_colab.py
```

En el primer uso, abre en tu navegador el enlace de Google que muestra la CLI.
Elige la cuenta con acceso a Colab. Introduce el código que muestre Google
únicamente en el indicador de la CLI de esa misma terminal. No lo envíes por
chat. La consulta `colab usage` verifica el acceso sin iniciar una GPU.
La CLI usa el llavero del sistema para recordar la sesión cuando está disponible.

## Probar una GPU

Agrega `--gpu A100` o `--gpu H100` al comando. Elige una sola GPU. La ejecución
consume unidades de Colab si se asigna una máquina, según tu plan y disponibilidad.

```sh
uv run --script experiments/colab/hzv_colab.py --gpu A100
```

El programa usa `colab run` para solicitar una sesión temporal y termina
con un archivo local `hzv-xxxxxxxx.json`. La CLI intenta liberar la máquina
al terminar, también si falla la prueba. Si el proceso se interrumpe, comprueba
las sesiones con `uvx --from google-colab-cli==0.8.1 colab sessions`.
Para detener solo la sesión de esta prueba, usa
`uvx --from google-colab-cli==0.8.1 colab stop -s NOMBRE` con el nombre que
imprimió el lanzador. Para quitar la vinculación de esa CLI, usa
`uvx --from google-colab-cli==0.8.1 colab logout`.

## Desde el navegador

Abre [HZV_GPU.ipynb](HZV_GPU.ipynb) en Google Colab, elige el acelerador en
**Entorno de ejecución → Cambiar tipo de entorno de ejecución** y ejecuta
todas las celdas. Esta versión también admite **Solo CPU**. Desconecta la
máquina una vez que conserves el informe. Esta ruta y la
autorización de la CLI son independientes.

## Qué comprueba

- Se obtiene el motor [af5c46e](https://github.com/nutmiguelelias-blip/hzv-video-codec/tree/af5c46eed9234651487a1a19f4401eb9311ce81e)
  en una carpeta temporal. Se compila C11 y un binario CUDA para la GPU elegida
  con aritmética reproducible. El nombre de carga histórico contiene `sm75`,
  aunque nvcc compila para `sm_80` en A100 o `sm_90` en H100.
- Se generan dos secuencias de movimiento en color, sin audio, de 12 cuadros
  a 24 FPS y 320 × 192 píxeles. Se prueban YUV 4:2:0 de 8 y 10 bits.
- Cada archivo codificado en CPU o CUDA se abre con ambos decodificadores.
  Se verifican dispositivo, actividad de kernels, longitud, CRC y la huella
  de la reconstrucción interna del codificador. El informe también indica si
  ambos codificadores eligieron reconstrucciones idénticas. El modo V usa
  compresión con pérdida y estas pruebas cortas no predicen la velocidad en
  grabaciones reales.
- Para probar únicamente el software en Linux con Git, GCC y Bash usa
  `uv run --with numpy --script experiments/colab/hzv_colab.py --cpu-check`.
  Este recorrido informa `cpu_only`. Solo una ejecución completa con GPU
  puede informar `cuda_verified`.

## Fuentes

1. Shumway, S., Pirtle, T. y Troisi, S. (2026). [Introducing the Google Colab CLI](https://developers.googleblog.com/introducing-the-google-colab-cli/). Google Developers Blog.
2. Google Colab. [google-colab-cli, versión 0.8.1](https://pypi.org/project/google-colab-cli/0.8.1/) y [código de la CLI](https://github.com/googlecolab/google-colab-cli).
3. Google Research. [Preguntas frecuentes de Colab y límites de recursos](https://research.google.com/colaboratory/faq.html).
4. NVIDIA. [CUDA GPU Compute Capability](https://developer.nvidia.com/cuda/gpus) y [CUDA Compiler Driver NVCC](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html).
5. Flores, M. E. [Motor de HZV, revisión af5c46e](https://github.com/nutmiguelelias-blip/hzv-video-codec/tree/af5c46eed9234651487a1a19f4401eb9311ce81e). Véase también la [bibliografía del banco VIDA](../../docs/research/references.bib).
6. Google Colab. [Implementación de files.download, revisión b82964b](https://github.com/googlecolab/colabtools/blob/b82964b68358d9e6304689cc3db59b5e035a88ad/google/colab/files.py#L219-L304).
