# HZV en Google Colab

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

Para ejecutar la revisión verificada sin clonar el repositorio, también puedes
usar el enlace fijado por commit.

```sh
uv run --script https://raw.githubusercontent.com/nutmiguelelias-blip/hzv-video-codec/5881cec84a7d703cca84d62bccc5b98d80def9ec/experiments/colab/hzv_colab.py
```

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

En el teléfono, [HZV_Movil.ipynb](HZV_Movil.ipynb) reúne el diagnóstico y la
prueba en un solo botón ▶. Muestra el modelo asignado antes de compilar. Si no
hay A100 o H100, explica cómo revisar el acelerador. El JSON también aparece
en un desplegable del cuaderno por si el navegador impide la descarga.

Abre [HZV_GPU.ipynb](HZV_GPU.ipynb) en Google Colab, elige el acelerador en
**Entorno de ejecución → Cambiar tipo de entorno de ejecución** y ejecuta
todas las celdas. El cuaderno usa la sesión web de Google y ofrece una descarga
JSON sin montar Drive. Desconecta la máquina al terminar. Esta ruta y la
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
