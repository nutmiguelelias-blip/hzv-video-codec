"""Notebook UI. The generator supplies the engine functions and its pinned sources."""
import base64
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import time
import uuid
import zlib


def unpack_sources(folder, payload, digest):
    """The bundle contains only UTF-8 source files and notices, no binaries."""
    packed = base64.b64decode(payload, validate=True)
    data = zlib.decompress(packed)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Las fuentes no coinciden con la versión indicada. Abre el cuaderno original.")
    for name, text in json.loads(data).items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Ruta inesperada en las fuentes de HZV.")
        target = folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as dest:
            dest.write(text.encode("utf-8"))


def hint(stage):
    if stage == "GPU":
        return ("Revisa el acelerador en ▾ junto a RAM y Disco. "
                "Si está en CPU o T4, selecciona A100 o H100 si está disponible.")
    if stage == "SOURCE":
        return "Abre la versión original del cuaderno para recuperar los archivos incluidos."
    if stage == "DRIVER":
        return ("NVIDIA identifica la tarjeta, pero el controlador CUDA no la abre. "
                "Conserva el informe y vuelve a conectar el entorno GPU de Colab.")
    if stage == "C11":
        return "Comprueba que el entorno Linux tenga GCC o Clang y los encabezados de C."
    if stage == "NVCC":
        return "Comprueba la versión de CUDA y el compilador nvcc en el entorno de Colab."
    if stage.startswith(("ENC-", "DEC-", "VERIFY")):
        return "Conserva el diagnóstico. Se detuvo la prueba antes de validar todas las reconstrucciones."
    return "Conserva el diagnóstico de este intento para poder revisarlo."


def problem(exc):
    if isinstance(exc, subprocess.TimeoutExpired):
        return f"Tiempo de espera agotado ({exc.timeout} s)."
    if isinstance(exc, KeyboardInterrupt):
        return "Ejecución interrumpida."
    text = str(exc) or type(exc).__name__
    # The display and the downloadable report only need the final diagnostic.
    text = re.sub(r"https?://\S+", "[URL]", text)
    text = re.sub(r"(?i)(bearer\s+|(?:token|password|authorization|secret)\s*[:=]\s*)\S+",
                  r"\1[oculto]", text)
    if "Traceback (most recent call last)" in text or 'File "' in text:
        text = text.rstrip().splitlines()[-1]
    return " ".join(text.split())[-320:]


def run_notebook(engine, revision, payload, digest, cpu_only=False, output=None):
    """Keep one independent checkpoint per attempt, even on compiler failures."""
    attempt = uuid.uuid4().hex[:10]
    output = Path.cwd() if output is None else Path(output)
    path = output / f"hzv-debug-{attempt}.json"
    started = time.monotonic()
    status = dict(schema="hzv-diagnostic-v1", revision=revision, attempt=attempt,
                  status="running", stage="START", python=platform.python_version(),
                  history=[], clips=[])

    def save():
        try:
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(status, ensure_ascii=False, allow_nan=False, indent=2),
                            encoding="utf-8")
            temp.replace(path)
        except OSError as exc:
            print("No se pudo escribir el informe en la máquina de Colab.", problem(exc), flush=True)
            return False
        return True

    def progress(stage, message, **details):
        status["stage"] = stage
        status["history"].append(dict(stage=stage, elapsed_s=round(time.monotonic() - started, 3)))
        if "clip" in details:
            status["clips"].append(details.pop("clip"))
        status.update(details)
        print(f"[{stage}] {message}", flush=True)
        save()

    print(f"Intento {attempt} · HZV {revision[:12]}", flush=True)
    try:
        result = engine(cpu_only=cpu_only, progress=progress,
                        source_loader=lambda folder: unpack_sources(folder, payload, digest))
        status.update(result)
        status["stage"] = "FIN"
    except (Exception, KeyboardInterrupt) as exc:
        status.update(status="failed", error_type=type(exc).__name__, error=problem(exc))
        print(f"\nHZV · FALLO [{status['stage']}] · {attempt} · {status['error']}", flush=True)
        print(hint(status["stage"]), flush=True)
    else:
        if status["status"] == "cuda_verified":
            print(f"\n✓ CUDA verificada · {attempt} · {status['gpu']['name']} · 8 y 10 bits · 8 lecturas correctas")
        else:
            print(f"\n✓ CPU verificada · {attempt} · 8 y 10 bits. No se ejecutó CUDA.")
        for clip in result["clips"]:
            for device, check in clip["checks"].items():
                print(f"{clip['depth']} bits · {device.upper()} · {check['encode']['file_bytes']:,} bytes")

    status["elapsed_s"] = round(time.monotonic() - started, 3)
    written = save()
    if written and status["status"] in ("cuda_verified", "cpu_only"):
        try:
            path = path.rename(output / f"hzv-{status['status']}-{attempt}.json")
        except OSError:
            pass  # The completed JSON remains at its original checkpoint path.
    if written:
        print("Archivo en Colab ·", path.name)
    print("Si necesitas ayuda, comparte la línea de resultado con el identificador del intento.")
    return status


def export_report(report, *, download=True):
    """Never run the codec or search old files when retrying a download."""
    if not report or report.get("status") not in {"cuda_verified", "cpu_only", "failed"}:
        print("No hay informe de este intento. Si sigues en la misma máquina, revisa Archivos en Colab.")
        return
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    if not download:
        print(data)
        return
    prefix = "debug" if report["status"] == "failed" else report["status"]
    name = f"hzv-{prefix}-{report['attempt']}.json"
    try:
        Path(name).write_text(data, encoding="utf-8")
        from google.colab import files
        files.download(name)
    except Exception as exc:
        print("El informe sigue disponible en texto. No se repitió la prueba.", problem(exc))
    else:
        print("Descarga solicitada ·", name)
        print("Si no se abre la descarga, selecciona Texto en la celda de informe.")
