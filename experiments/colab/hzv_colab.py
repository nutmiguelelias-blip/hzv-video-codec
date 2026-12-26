# /// script
# requires-python = ">=3.12"
# dependencies = ["google-colab-cli==0.8.1"]
# ///
"""Link with Google Colab using its official CLI and verify HZV on a GPU.

Without arguments only "colab usage" is run. The --gpu option explicitly
requests one ephemeral run. No Google credentials are passed to this script.
See README.md for the reproducible procedure and bibliography.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import uuid


REPOSITORY = "https://github.com/nutmiguelelias-blip/hzv-video-codec.git"
REVISION = "af5c46eed9234651487a1a19f4401eb9311ce81e"
ARCH = {"A100": "80", "H100": "90"}
MARKER = "HZV_COLAB_V1 "
CUDA_OPTIONS = ["--std=c++17", "--fmad=false", "--prec-div=true", "--prec-sqrt=true"]


def run(args, cwd=None, data=None, timeout=150):
    proc = subprocess.run(args, cwd=cwd, input=data, capture_output=True, timeout=timeout)
    if proc.returncode:
        detail = proc.stderr.decode(errors="replace").strip()[-1500:]
        if Path(args[0]).name == "nvidia-smi" and not detail:
            detail = proc.stdout.decode(errors="replace").strip()[-500:]
        raise RuntimeError(f"{Path(args[0]).name} terminó con código {proc.returncode}. {detail}")
    return proc.stdout.decode()


def _gpu_query(binary, fields):
    """One retry for empty/timeout responses; real driver errors stay errors."""
    command = [binary, "-i", "0", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
    for attempt in range(2):
        try:
            output = run(command, timeout=15)
        except subprocess.TimeoutExpired as exc:
            if attempt:
                raise RuntimeError("La consulta NVIDIA agotó dos intentos de 15 segundos. "
                                   "Comprueba que el entorno GPU siga conectado y vuelve a ejecutar la prueba.") from exc
        else:
            if output.strip():
                return output
            if attempt:
                raise RuntimeError("NVIDIA no devolvió datos de la GPU en dos intentos. "
                                   "Comprueba el acelerador y la conexión del entorno de Colab.")
        print("La GPU aún no respondió; repito su consulta una vez.", flush=True)


def _gpu_row(output):
    try:
        rows = list(csv.reader(line for line in output.splitlines() if line.strip()))
    except csv.Error as exc:
        raise RuntimeError("La respuesta de nvidia-smi no es un CSV válido.") from exc
    if len(rows) != 1 or len(rows[0]) != 4:
        raise RuntimeError("nvidia-smi devolvió un formato inesperado para la GPU 0. "
                           "Se esperaban cuatro campos de una sola GPU.")
    return tuple(value.strip() for value in rows[0])


def _driver_compute_capability(pci_bus_id):
    """Read real CC from the CUDA driver for the same physical GPU, no context."""
    import ctypes
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        driver.cuInit.argtypes = [ctypes.c_uint]
        driver.cuInit.restype = ctypes.c_int
        driver.cuDeviceGetByPCIBusId.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_char_p]
        driver.cuDeviceGetByPCIBusId.restype = ctypes.c_int
        driver.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        driver.cuDeviceGetAttribute.restype = ctypes.c_int
    except (OSError, AttributeError) as exc:
        raise RuntimeError("nvidia-smi no admite compute_cap y no se pudo consultar libcuda.so.1. "
                           "Vuelve a conectar un entorno GPU de Colab; no se inferirá la arquitectura por el nombre.") from exc
    def checked(code, operation):
        if code:
            raise RuntimeError(f"El driver CUDA falló en {operation} (código {code}). "
                               "No se pudo confirmar la capacidad real de la GPU.")
    checked(driver.cuInit(0), "cuInit")
    device = ctypes.c_int()
    checked(driver.cuDeviceGetByPCIBusId(ctypes.byref(device), pci_bus_id.encode("ascii")), "cuDeviceGetByPCIBusId")
    major, minor = ctypes.c_int(), ctypes.c_int()
    checked(driver.cuDeviceGetAttribute(ctypes.byref(major), 75, device), "COMPUTE_CAPABILITY_MAJOR")
    checked(driver.cuDeviceGetAttribute(ctypes.byref(minor), 76, device), "COMPUTE_CAPABILITY_MINOR")
    return f"{major.value}.{minor.value}"


def check_cuda_driver():
    """Check in a child like the codec, without creating a GPU context in IPython."""
    probe = """
import ctypes as c
lib = c.CDLL("libcuda.so.1")
device = c.c_int()
for function, args in (("cuInit", (0,)), ("cuDeviceGet", (c.byref(device), 0))):
    rc = getattr(lib, function)(*args)
    if rc:
        raise RuntimeError(f"CUDA {function} falló (código {rc})")
"""
    run([sys.executable, "-c", probe], timeout=20)


def identify_gpu(expected=None):
    if expected is not None and expected not in ARCH:
        raise ValueError("Esta prueba sólo admite A100 o H100.")
    binary = shutil.which("nvidia-smi")
    if not binary:
        raise RuntimeError("Colab no tiene disponible nvidia-smi en esta sesión.")
    try:
        output = _gpu_query(binary, "name,compute_cap,driver_version,memory.total")
    except RuntimeError as exc:
        detail = str(exc).lower()
        # Only an explicitly unsupported query field permits the driver fallback.
        if "compute_cap" not in detail or not any(word in detail for word in ("not a valid field", "invalid", "unsupported", "not supported", "unrecognized")):
            raise RuntimeError(f"No se pudo identificar la GPU: {exc}") from exc
        output = _gpu_query(binary, "name,pci.bus_id,driver_version,memory.total")
        name, bus_id, driver, memory = _gpu_row(output)
        capability = _driver_compute_capability(bus_id)
    else:
        name, capability, driver, memory = _gpu_row(output)
    model = next((m for m in ARCH if re.search(rf"\b{m}\b", name, re.IGNORECASE)), None)
    if not model or expected and model != expected:
        raise RuntimeError(f"Colab asignó {name}. Selecciona {expected or 'A100 o H100'} para esta prueba.")
    cc_match = re.fullmatch(r"(\d+)\.(\d+)", capability)
    cc = "".join(cc_match.groups()) if cc_match else None
    if cc != ARCH[model]:
        raise RuntimeError(f"Capacidad de cómputo inesperada para {name} ({capability}). "
                           "La prueba se detuvo antes de compilar; no se sustituirá por una arquitectura supuesta.")
    if not re.fullmatch(r"[0-9]+(?:\.0+)?", memory) or int(float(memory)) <= 0:
        raise RuntimeError(f"NVIDIA no informó una cantidad válida de memoria para {name}: {memory!r}.")
    if not driver or driver in ("N/A", "[N/A]"):
        raise RuntimeError("NVIDIA no informó la versión del driver; vuelve a conectar el entorno GPU.")
    return dict(model=model, name=name, architecture=cc, driver=driver, vram_mib=int(float(memory)))


def checkout(folder, local_repo=None):
    """Use a fresh directory and the chosen revision even if the branch moves."""
    run(["git", "init", "--quiet"], folder)
    source = str(Path(local_repo).resolve()) if local_repo else REPOSITORY
    run(["git", "fetch", "--quiet", "--no-tags", "--depth=1", source, REVISION], folder)
    if run(["git", "rev-parse", "FETCH_HEAD"], folder).strip() != REVISION:
        raise RuntimeError("La revisión descargada no coincide con HZV.")
    run(["git", "checkout", "--quiet", "FETCH_HEAD", "--", "src", "kernels/hzv_sm75.cu",
         "scripts/build_native.sh", "LICENSE"], folder)


def build_gpu(folder, cc):
    if cc not in ARCH.values():
        raise ValueError("Se esperaba una arquitectura de A100 o H100.")
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).is_file():
        raise RuntimeError("No se encontró nvcc en el entorno GPU de Colab. "
                           "Selecciona un entorno GPU estándar con CUDA Toolkit y vuelve a ejecutar la prueba.")
    try:
        version_output = run([nvcc, "--version"], timeout=15)
    except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
        raise RuntimeError(f"No se pudo ejecutar nvcc para comprobar CUDA Toolkit: {exc}") from exc
    version_match = re.search(r"release\s+(\d+)\.(\d+)", version_output)
    if not version_match:
        raise RuntimeError("nvcc no informó una versión reconocible de CUDA Toolkit.")
    toolkit = tuple(map(int, version_match.groups()))
    minimum = (11, 8) if cc == "90" else (11, 0)
    if toolkit < minimum:
        raise RuntimeError(f"CUDA Toolkit {toolkit[0]}.{toolkit[1]} no admite esta prueba sm_{cc}. "
                           f"Se requiere CUDA {minimum[0]}.{minimum[1]} o posterior; vuelve a conectar un entorno Colab actualizado.")
    version = next(line.strip() for line in version_output.splitlines() if version_match.group(0) in line)
    # The pinned loader checks this legacy filename when PTX is absent.
    # The private build directory is fresh and only contains this GPU's binary.
    target = folder / "build/hzv_sm75.cubin"
    target.parent.mkdir(exist_ok=True)
    source = folder / "kernels/hzv_sm75.cu"
    names = re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(', source.read_text())
    if len(names) != 14 or len(set(names)) != 14:
        raise RuntimeError("La fuente CUDA no contiene los 14 kernels esperados de la revisión elegida.")
    temporary = target.with_name(f".{target.stem}-{uuid.uuid4().hex}.cubin")
    try:
        try:
            run([nvcc, "--cubin", f"--gpu-architecture=sm_{cc}", *CUDA_OPTIONS, str(source),
                 "-o", str(temporary)], folder, timeout=150)
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            raise RuntimeError(f"Falló la compilación CUDA sm_{cc} con {version}: {exc}") from exc
        if not temporary.is_file():
            raise RuntimeError("nvcc terminó sin crear el binario CUDA esperado.")
        binary = temporary.read_bytes()
        if not binary or any(n.encode() + b"\0" not in binary for n in names):
            raise RuntimeError("El binario compilado no contiene los 14 kernels de la revisión elegida.")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(target=f"sm_{cc}", nvcc=version, kernels=len(names), options=CUDA_OPTIONS,
                cubin_sha256=hashlib.sha256(binary).hexdigest())


# Each engine call gets a clean process. This also isolates CUDA contexts from
# Colab's Python kernel. Feed raw planes so that the GPU need not support NVDEC.
ENCODE = """
import json, sys
from src.hzv_engine import run_encode_hzv
device, fmt, out, w, h = sys.argv[1:]
r = run_encode_hzv('-', out, mode='vida', vida_quality=80, gop_size=8, device=device,
                   raw_width=int(w), raw_height=int(h), raw_fps='24/1', pix_fmt=fmt,
                   prefer_cuvid=False, audio_tracks='none', track_inloop_sha256=True)
print(json.dumps({k:r[k] for k in ('device','frames','bit_depth','gpu_kernel_ms','file_bytes',
                                  'total_wall_ms','inloop_yuv_sha256')}))
"""

DECODE = """
import json, sys
from src.hzv_engine import run_decode_hzv
device, archive, out = sys.argv[1:]
r = run_decode_hzv(archive, out_raw_yuv=out, device=device)
print(json.dumps({k:r[k] for k in ('device','frames','bit_depth','gpu_kernel_ms','yuv_sha256',
                                  'total_wall_ms','crc_all_passed')}))
"""


def synthetic_clip(depth, width=320, height=192, frames=12):
    """Small deterministic color pan with moving foreground, 4:2:0 at 24 fps."""
    import numpy as np
    y, x = np.indices((height, width), dtype=np.int32)
    planes = []
    peak = 1 << (depth - 8)
    for t in range(frames):
        a = (x + 3*t) % width
        lum = 20 + ((a + y + ((a//16) ^ (y//16))*11) % 206)
        lum[(x-55-5*t)**2 + (y-86-t)**2 <= 32**2] = 232
        for p in [lum, 60 + (a[::2, ::2] % 128), 70 + (y[::2, ::2] + t) % 114]:
            samples = peak*p + (p + t) % peak
            planes.append(samples.astype("u1" if depth == 8 else "<u2").tobytes())
    return b"".join(planes)


def check_engine(record, device, depth, frames):
    if (record["device"], record["bit_depth"], record["frames"]) != (device, depth, frames):
        raise RuntimeError("Dispositivo, profundidad o número de cuadros inesperado.")
    if device == "cuda" and not record["gpu_kernel_ms"] > 0:
        raise RuntimeError("No se pudo confirmar actividad de los kernels CUDA.")


def progress_cli(stage, message, **details):
    print(f"[{stage}] {message}", flush=True)


def check_clip(folder, depth, gpu, raw, width=320, height=192, frames=12, progress=progress_cli):
    devices = ("cpu", "cuda") if gpu else ("cpu",)
    fmt = {8: "yuv420p", 10: "yuv420p10le"}[depth]
    entries = {}
    for encoder in devices:
        progress(f"ENC-{depth}-{encoder}", f"{depth} bits · codificación {encoder.upper()}")
        archive = f"video-{encoder}-{depth}.hzv"
        enc = json.loads(run([sys.executable, "-c", ENCODE, encoder, fmt, archive,
                              str(width), str(height)], folder, raw))
        check_engine(enc, encoder, depth, frames)
        if enc["file_bytes"] != (folder / archive).stat().st_size:
            raise RuntimeError("Tamaño del archivo inesperado.")
        decoded = {}
        for decoder in devices:
            progress(f"DEC-{depth}-{encoder}-{decoder}",
                     f"{depth} bits · lectura {encoder.upper()} → {decoder.upper()}")
            output = f"out-{encoder}-{decoder}-{depth}.yuv"
            dec = json.loads(run([sys.executable, "-c", DECODE, decoder, archive, output], folder))
            check_engine(dec, decoder, depth, frames)
            actual = (folder / output).read_bytes()
            if (len(actual) != len(raw) or not dec["crc_all_passed"] or
                    hashlib.sha256(actual).hexdigest() != dec["yuv_sha256"] or
                    dec["yuv_sha256"] != enc["inloop_yuv_sha256"]):
                raise RuntimeError(f"Reconstrucción incompatible en {encoder} → {decoder} ({depth} bits).")
            decoded[decoder] = dec
        entries[encoder] = dict(encode=enc, decode=decoded)
    return dict(depth=depth, frames=frames, source_sha256=hashlib.sha256(raw).hexdigest(),
                checks=entries, same_reconstructions_across_encoders=(
                    entries["cpu"]["encode"]["inloop_yuv_sha256"] ==
                    entries["cuda"]["encode"]["inloop_yuv_sha256"] if gpu else None))


def verify_engine(*, source_loader, expected=None, cpu_only=False, progress=progress_cli):
    progress("GPU" if not cpu_only else "CPU",
             "Identificando la GPU asignada…" if not cpu_only else "Comprobando solo CPU…")
    gpu = None if cpu_only else identify_gpu(expected)
    if gpu:
        progress("GPU-OK", f"GPU asignada · {gpu['name']} · {gpu['vram_mib']} MiB de VRAM", gpu=gpu)
        progress("DRIVER", "Comprobando que el controlador CUDA pueda abrir la GPU…")
        check_cuda_driver()
    with tempfile.TemporaryDirectory(prefix="hzv-colab-") as scratch:
        folder = Path(scratch)
        progress("SOURCE", f"Preparando las fuentes · {REVISION[:12]}")
        source_loader(folder)
        progress("C11", "Compilando el motor de CPU…")
        run(["bash", "scripts/build_native.sh"], folder)
        build = None
        if gpu:
            progress("NVCC", f"Compilando CUDA para sm_{gpu['architecture']}…")
            build = build_gpu(folder, gpu["architecture"])
            progress("NVCC-OK", f"Compilación correcta · {build['kernels']} kernels", cuda_build=build)
        clips = []
        for depth in (8, 10):
            progress(f"INPUT-{depth}", f"Generando vídeo de {depth} bits…")
            clip = check_clip(folder, depth, bool(gpu), synthetic_clip(depth), progress=progress)
            clips.append(clip)
            count = len(clip["checks"])**2
            progress(f"OK-{depth}", f"{depth} bits · verificaciones correctas · {count}", clip=clip)
    report = dict(schema="hzv-colab-v1", revision=REVISION, gpu=gpu, cuda_build=build,
                  status="cuda_verified" if gpu else "cpu_only",
                  source="synthetic moving color YUV420, 320x192, 12 frames at 24 fps", clips=clips)
    if gpu:
        progress("VERIFY", "Comprobando el informe de CUDA…")
        validate_report(report, gpu["model"])
    return report


def verify(expected=None, *, cpu_only=False, local_repo=None):
    return verify_engine(source_loader=lambda folder: checkout(folder, local_repo),
                         expected=expected, cpu_only=cpu_only)


def cli():
    binary = shutil.which("colab")
    if not binary:
        sibling = Path(sys.executable).with_name("colab")
        if sibling.is_file():
            binary = str(sibling)
    if binary:
        return [binary]
    if shutil.which("uvx"):
        return ["uvx", "--python", "3.12", "--from", "google-colab-cli==0.8.1", "colab"]
    raise SystemExit("Instala google-colab-cli con Python 3.12 o usa uv run --script hzv_colab.py.")


def read_report(stream):
    """Pass the CLI's interactive prompt through without waiting for a newline."""
    prefix = ""
    report = None
    for char in iter(lambda: stream.read(1), ""):
        prefix += char
        if prefix == MARKER:
            report = json.loads(stream.readline())
            prefix = ""
        elif not MARKER.startswith(prefix):
            sys.stdout.write(prefix)
            sys.stdout.flush()
            prefix = ""
    if prefix:
        sys.stdout.write(prefix)
    return report


def validate_report(report, gpu):
    if (not report or report.get("schema") != "hzv-colab-v1" or report.get("revision") != REVISION
            or report.get("status") != "cuda_verified" or report["gpu"]["model"] != gpu
            or report["cuda_build"]["target"] != f"sm_{ARCH[gpu]}"
            or [clip["depth"] for clip in report["clips"]] != [8, 10]):
        raise RuntimeError("El informe CUDA está incompleto o corresponde a otra GPU o versión.")
    for clip in report["clips"]:
        for encoder in ("cpu", "cuda"):
            check = clip["checks"][encoder]
            check_engine(check["encode"], encoder, clip["depth"], 12)
            for device in ("cpu", "cuda"):
                dec = check["decode"][device]
                check_engine(dec, device, clip["depth"], 12)
                if not dec["crc_all_passed"] or dec["yuv_sha256"] != check["encode"]["inloop_yuv_sha256"]:
                    raise RuntimeError("El informe contiene una reconstrucción fallida.")


def launch(gpu):
    """OAuth stays in the official CLI. Save only a structured HZV report."""
    name = "hzv-" + uuid.uuid4().hex[:8]
    command = [*cli(), "run", "-s", name, "--gpu", gpu, "--timeout", "300",
               str(Path(__file__).resolve()), "--worker", gpu]
    print(f"Sesión {name} · {gpu} · consumirá unidades de Colab si se asigna.", flush=True)
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, bufsize=1) as proc:
        report = read_report(proc.stdout)
        if proc.wait():
            raise SystemExit(f"Falló Colab. Verifica que la sesión {name} se haya liberado.")
    validate_report(report, gpu)
    out = Path.cwd() / (name + ".json")
    with out.open("x", encoding="utf-8") as dest:
        json.dump(report, dest, indent=2, allow_nan=False)
    print("Verificación CUDA completada. Informe guardado en", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--gpu", choices=ARCH, help="Solicitar una sola prueba en Colab.")
    group.add_argument("--worker", choices=ARCH, help=argparse.SUPPRESS)
    group.add_argument("--cpu-check", action="store_true", help="Probar solo la ruta CPU local.")
    args = parser.parse_args()
    if args.worker:
        report = verify(args.worker)
        print(MARKER + json.dumps(report, separators=(",", ":"), allow_nan=False), flush=True)
    elif args.cpu_check:
        print(json.dumps(verify(cpu_only=True), indent=2))
    elif args.gpu:
        launch(args.gpu)
    else:
        print("Vincula tu cuenta en la pantalla oficial de Google. Este paso no reserva una GPU.", flush=True)
        raise SystemExit(subprocess.call([*cli(), "usage"]))


if __name__ == "__main__":
    main()
