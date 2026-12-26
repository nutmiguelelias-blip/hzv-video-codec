"""Build offline Colab worksheets with readable Python and pinned HZV source text."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import textwrap
import zlib

import nbformat as nb


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# Computed from the UTF-8 files of af5c46e, without notebook or machine state.
SOURCE_REV = "af5c46eed9234651487a1a19f4401eb9311ce81e"
SOURCE_DIGEST = "887f4b7f967aa73b33b2613c4e8c962e2c3d3b32eca86a0c18543669ac275078"
BASE = f"https://github.com/nutmiguelelias-blip/hzv-video-codec/tree/{SOURCE_REV}"


def source_bundle():
    files = ["AUTHORS.md", "LICENSE", "LICENSE-Apache-2.0-previous.txt",
             "src/__init__.py", "src/hzv_engine.py", "src/hzv_audio_restore.py",
             "scripts/build_native.sh", "kernels/hzv_sm75.cu"]
    files.extend(p.relative_to(ROOT).as_posix() for p in (ROOT / "src").rglob("*")
                 if p.suffix in (".c", ".h", ".inc"))
    data = {name: (ROOT / name).read_bytes().decode("utf-8") for name in files}
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    if hashlib.sha256(raw).hexdigest() != SOURCE_DIGEST:
        raise ValueError("Use the source snapshot listed in SOURCE_REV to regenerate.")
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def engine_code():
    """Use the tested functions directly. Exclude CLI launch and remote Git paths."""
    src = (HERE / "hzv_colab.py").read_text(encoding="utf-8")
    code = []
    for node in ast.parse(src).body:
        if isinstance(node, ast.Expr):  # module docstring
            continue
        if isinstance(node, ast.FunctionDef) and node.name in {
                "cli", "read_report", "launch", "main", "checkout", "verify"}:
            continue
        if isinstance(node, ast.If):  # __main__ entry
            continue
        if isinstance(node, ast.Assign) and node.targets[0].id in {"REPOSITORY", "MARKER"}:
            continue
        code.append(ast.get_source_segment(src, node))
    runtime = (HERE / "notebook_runtime.py").read_text(encoding="utf-8")
    return "\n\n".join(code) + "\n\n" + runtime


def notebook(mobile):
    name = "HZV_Movil" if mobile else "HZV_GPU"
    doc = nb.v4.new_notebook(metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}, "accelerator": "GPU",
        "colab": {"name": name + ".ipynb", "provenance": []}})
    title = "HZV · Prueba en móvil" if mobile else "HZV · Prueba de CPU y CUDA"
    intro = ("# " + title + "\n\n**Toca ▶ en la primera celda.** "
             "El cuaderno comprueba qué GPU asignó Colab y prueba HZV en A100 o H100. "
             "Deja esta pestaña abierta hasta que aparezca el resultado.\n\n"
             "Si falla, copia la línea **HZV · FALLO**. La segunda celda permite recuperar el "
             "informe sin volver a codificar. El uso de GPU puede consumir unidades de Colab.")
    if not mobile:
        intro += "\n\nPara una prueba local sin CUDA, elige «Solo CPU»."
    doc.cells.append(nb.v4.new_markdown_cell(intro, id="inicio"))
    options = 'prueba = "CUDA"' if mobile else 'prueba = "CUDA" # @param ["CUDA", "Solo CPU"]'
    header = ('# @title 1 · Comprobar y ejecutar HZV\n' + options + '\n'
              'ultimo_hzv = None\n'
              'print("HZV iniciado · comprobando este entorno…", flush=True)\n\n')
    # Keep the compression data separate from the human-readable runner.
    payload = "\n".join(f'    "{line}"' for line in textwrap.wrap(source_bundle(), 160))
    main = (header + engine_code() + '\n\n'
            '# 26 archivos de texto originales de HZV y sus avisos. JSON UTF-8 + zlib + Base64.\n'
            f'HZV_SHA256 = "{SOURCE_DIGEST}"\n'
            'HZV_SOURCES = (\n' + payload + '\n)\n'
            'if prueba not in ("CUDA", "Solo CPU"):\n'
            '    raise ValueError("Selecciona CUDA o Solo CPU.")\n'
            'ultimo_hzv = run_notebook(verify_engine, REVISION, HZV_SOURCES, HZV_SHA256,\n'
            '                          cpu_only=prueba == "Solo CPU")')
    doc.cells.append(nb.v4.new_code_cell(main, id="probar", metadata={"cellView": "form"}))
    doc.cells.append(nb.v4.new_markdown_cell(
        "### Recuperar el informe\n\nElige **Texto** para verlo aquí o **Descargar** para pedir "
        "el JSON al navegador. Si el navegador bloquea la descarga, usa Texto y guarda una "
        "copia del cuaderno con sus salidas en Drive. Conserva el resultado antes de "
        "desconectar y eliminar la máquina de Colab.", id="guardar"))
    export = '''# @title 2 · Informe del último intento
accion = "Texto" # @param ["Texto", "Descargar"]
if globals().get("ultimo_hzv") is None:
    print("Si sigues en la misma máquina, revisa Archivos en Colab. Al eliminar la máquina se borran los archivos locales.")
else:
    export_report(ultimo_hzv, download=accion == "Descargar")'''
    doc.cells.append(nb.v4.new_code_cell(export, id="informe", metadata={"cellView": "form"}))
    doc.cells.append(nb.v4.new_markdown_cell(f"""### Qué se verifica

Tras cargar el cuaderno, HZV usa las fuentes de texto incluidas y no descarga código,
clona repositorios ni monta Drive. La comunicación entre tu navegador y Colab sigue
siendo necesaria. Una conexión a Colab puede estar activa sin una GPU compatible.

Se generan en la máquina dos vídeos breves en color a 8 y 10 bits. Para cada
profundidad se codifica en CPU y GPU y se prueba cada archivo con ambos decodificadores.
Se cotejan las reconstrucciones internas, los CRC y la actividad de CUDA.
El modo V usa compresión con pérdida. Esto comprueba el funcionamiento del motor
y no mide su rendimiento en vídeo natural.

### Fuentes

- Miguel Elías Flores. [HZV, revisión af5c46e]({BASE}). Fuentes y licencias incluidas.
- Google. [Disponibilidad y límites de Colab](https://research.google.com/colaboratory/faq.html)
  y [descarga de archivos desde el navegador](https://github.com/googlecolab/colabtools/blob/b82964b68358d9e6304689cc3db59b5e035a88ad/google/colab/files.py#L219-L304).
- NVIDIA. [Capacidad de cómputo](https://developer.nvidia.com/cuda/gpus)
  y [manual de nvcc](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html).
""", id="metodo"))
    nb.validate(doc)
    return doc


if __name__ == "__main__":
    for mobile in (True, False):
        doc = notebook(mobile)
        nb.write(doc, HERE / doc.metadata.colab.name)
