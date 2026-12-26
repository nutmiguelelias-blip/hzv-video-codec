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
        raise RuntimeError(f"{Path(args[0]).name} terminó con código {proc.returncode}. {detail}")
    return proc.stdout.decode()


def identify_gpu(expected=None):
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Falta una GPU NVIDIA. En Colab selecciona GPU y vuelve a ejecutar todo.")
    info = run(["nvidia-smi", "-i", "0", "--query-gpu=name,compute_cap,driver_version,memory.total",
                "--format=csv,noheader,nounits"], timeout=15)
    name, capability, driver, memory = (x.strip() for x in next(csv.reader(info.splitlines())))
    model = next((m for m in ARCH if re.search(rf"\b{m}\b", name)), None)
    if not model or expected and model != expected:
        raise RuntimeError(f"Colab asignó {name}. Selecciona {expected or 'A100 o H100'} para esta prueba.")
    cc = capability.replace(".", "")
    if cc != ARCH[model]:
        raise RuntimeError(f"Capacidad de cómputo inesperada para {name} ({capability}).")
    return dict(model=model, name=name, architecture=cc, driver=driver, vram_mib=int(memory))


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
        raise RuntimeError("No se encontró nvcc en el entorno GPU de Colab.")
    # The pinned loader checks this legacy filename when PTX is absent.
    # The private build directory is fresh and only contains this GPU's binary.
    target = folder / "build/hzv_sm75.cubin"
    target.parent.mkdir(exist_ok=True)
    source = folder / "kernels/hzv_sm75.cu"
    run([nvcc, "--cubin", f"--gpu-architecture=sm_{cc}", *CUDA_OPTIONS, str(source),
         "-o", str(target)], folder)
    binary = target.read_bytes()
    names = re.findall(r'extern "C" __global__ void (\w+)\(', source.read_text())
    if len(set(names)) != 14 or any(n.encode() + b"\0" not in binary for n in names):
        raise RuntimeError("No se encontraron los 14 kernels de la revisión elegida.")
    version = next(line for line in run([nvcc, "--version"]).splitlines() if "release" in line)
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


def check_clip(folder, depth, gpu, raw, width=320, height=192, frames=12):
    devices = ("cpu", "cuda") if gpu else ("cpu",)
    fmt = {8: "yuv420p", 10: "yuv420p10le"}[depth]
    entries = {}
    for encoder in devices:
        archive = f"video-{encoder}-{depth}.hzv"
        enc = json.loads(run([sys.executable, "-c", ENCODE, encoder, fmt, archive,
                              str(width), str(height)], folder, raw))
        check_engine(enc, encoder, depth, frames)
        if enc["file_bytes"] != (folder / archive).stat().st_size:
            raise RuntimeError("Tamaño del archivo inesperado.")
        decoded = {}
        for decoder in devices:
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


def verify(expected=None, *, cpu_only=False, local_repo=None):
    gpu = None if cpu_only else identify_gpu(expected)
    print(f"Dispositivo de prueba · {gpu['name'] if gpu else 'CPU local'}", flush=True)
    with tempfile.TemporaryDirectory(prefix="hzv-colab-") as scratch:
        folder = Path(scratch)
        checkout(folder, local_repo)
        print(f"HZV · {REVISION[:12]} · compilando C11", flush=True)
        run(["bash", "scripts/build_native.sh"], folder)
        build = build_gpu(folder, gpu["architecture"]) if gpu else None
        clips = []
        for depth in (8, 10):
            clip = check_clip(folder, depth, bool(gpu), synthetic_clip(depth))
            clips.append(clip)
            count = len(clip["checks"])**2
            print(f"{depth} bits · verificaciones correctas · {count}", flush=True)
    return dict(schema="hzv-colab-v1", revision=REVISION, gpu=gpu, cuda_build=build,
                status="cuda_verified" if gpu else "cpu_only",
                source="synthetic moving color YUV420, 320x192, 12 frames at 24 fps", clips=clips)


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
        raise RuntimeError("La CLI no devolvió el informe CUDA esperado.")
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
