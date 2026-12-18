#!/usr/bin/env python3
"""Compilador NVRTC + ptxas -O3 -v multi-arquitectura (sm_75, sm_86, sm_89, sm_90).

Compila `kernels/hzv_sm75.cu` -> `build/hzv_sm75.ptx` + `build/hzv_sm75.cubin`
con IEEE-754 determinista (`--fmad=false --prec-div=true --prec-sqrt=true`)
para paridad bit-exacta CUDA == CPU (`max_abs_pixel_diff == 0`), y verifica
estrictamente 0 bytes stack frame, 0 spill stores, 0 spill loads en las 4 arquitecturas.
"""

from __future__ import annotations

import ctypes
import json
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV_SITE = pathlib.Path(r"D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217\.venv\Lib\site-packages\nvidia")
NVRTC_DLL = VENV_SITE / "cuda_nvrtc" / "bin" / "nvrtc64_120_0.dll"
PTXAS_EXE = VENV_SITE / "cuda_nvcc" / "bin" / "ptxas.exe"
INC_DIRS = [
    VENV_SITE / "cuda_nvcc" / "include",
    VENV_SITE / "cuda_nvrtc" / "include",
    VENV_SITE / "cuda_runtime" / "include",
]

MULTIARCH_TARGETS = ("sm_75", "sm_86", "sm_89", "sm_90")


def _parse_ptxas_verbose(ptxas_out: str) -> tuple[dict[str, dict[str, int]], bool]:
    kernels: dict[str, dict[str, int]] = {}
    cur_k: str | None = None
    for line in ptxas_out.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur_k = m_fn.group(1)
            kernels[cur_k] = {
                "registers": 0,
                "stack_frame": -1,
                "spill_stores": -1,
                "spill_loads": -1,
                "smem_bytes": 0,
            }
            continue
        if cur_k:
            m_sp = re.search(
                r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads",
                line,
            )
            if m_sp:
                kernels[cur_k]["stack_frame"] = int(m_sp.group(1))
                kernels[cur_k]["spill_stores"] = int(m_sp.group(2))
                kernels[cur_k]["spill_loads"] = int(m_sp.group(3))
            m_reg = re.search(r"Used\s+(\d+)\s+registers", line)
            if m_reg:
                kernels[cur_k]["registers"] = int(m_reg.group(1))
            m_smem = re.search(r"(\d+)\s+bytes smem", line)
            if m_smem:
                kernels[cur_k]["smem_bytes"] = int(m_smem.group(1))

    zero_spills = bool(kernels) and all(
        k["stack_frame"] == 0 and k["spill_stores"] == 0 and k["spill_loads"] == 0
        for k in kernels.values()
    )
    return kernels, zero_spills


def compile_hzv_sm75(cu_path: pathlib.Path | None = None, out_dir: pathlib.Path | None = None) -> dict:
    if cu_path is None:
        cu_path = ROOT / "kernels" / "hzv_sm75.cu"
    if out_dir is None:
        out_dir = ROOT / "build"
    out_dir.mkdir(parents=True, exist_ok=True)

    for bdir in (VENV_SITE / "cuda_nvrtc" / "bin", VENV_SITE / "cuda_nvcc" / "bin", VENV_SITE / "cuda_runtime" / "bin"):
        if bdir.is_dir():
            try:
                os.add_dll_directory(str(bdir))
            except (OSError, AttributeError):
                pass
            os.environ["PATH"] = str(bdir) + os.pathsep + os.environ.get("PATH", "")

    lib = ctypes.WinDLL(str(NVRTC_DLL))
    lib.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
    ]
    lib.nvrtcCreateProgram.restype = ctypes.c_int
    lib.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    lib.nvrtcCompileProgram.restype = ctypes.c_int
    lib.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetProgramLogSize.restype = ctypes.c_int
    lib.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcGetProgramLog.restype = ctypes.c_int
    lib.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetPTXSize.restype = ctypes.c_int
    lib.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcGetPTX.restype = ctypes.c_int
    lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.nvrtcDestroyProgram.restype = ctypes.c_int

    src = cu_path.read_text(encoding="utf-8")
    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), cu_path.name.encode("utf-8"), 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed rc={rc}")

    opts = [
        b"--gpu-architecture=compute_75",
        b"--std=c++17",
        b"-D__CUDACC_RTC__",
        b"--fmad=false",
        b"--prec-div=true",
        b"--prec-sqrt=true",
    ] + [f"-I{d}".encode("utf-8") for d in INC_DIRS]
    c_opts = (ctypes.c_char_p * len(opts))(*opts)
    rc_comp = lib.nvrtcCompileProgram(prog, len(opts), c_opts)

    log_sz = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
    if log_sz.value > 1:
        lib.nvrtcGetProgramLog(prog, log_buf)
    nvrtc_log = log_buf.value.decode("utf-8", errors="replace").strip()

    if rc_comp != 0:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"NVRTC compile failed rc={rc_comp}:\n{nvrtc_log}")

    ptx_sz = ctypes.c_size_t()
    lib.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    lib.nvrtcGetPTX(prog, ptx_buf)
    lib.nvrtcDestroyProgram(ctypes.byref(prog))

    ptx_path = out_dir / "hzv_sm75.ptx"
    cubin_path = out_dir / "hzv_sm75.cubin"
    ptx_path.write_bytes(ptx_buf.raw.rstrip(b"\x00"))

    multiarch_results: dict[str, dict] = {}
    sm75_ptxas_out = ""
    sm75_kernels: dict[str, dict[str, int]] = {}
    sm75_zero = False

    for arch in MULTIARCH_TARGETS:
        target_cubin = cubin_path if arch == "sm_75" else (out_dir / f"_tmp_hzv_{arch}.cubin")
        try:
            proc = subprocess.run(
                [str(PTXAS_EXE), f"--gpu-name={arch}", "-O3", "-v", str(ptx_path), "-o", str(target_cubin)],
                capture_output=True,
                text=True,
                timeout=90,
            )
            ptxas_out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            if proc.returncode != 0:
                raise RuntimeError(f"ptxas {arch} failed rc={proc.returncode}:\n{ptxas_out}")
            kernels, zero_spills = _parse_ptxas_verbose(ptxas_out)
            cubin_bytes = int(target_cubin.stat().st_size) if target_cubin.is_file() else 0
            multiarch_results[arch] = {
                "arch": arch,
                "cubin_bytes": cubin_bytes,
                "kernel_count": len(kernels),
                "max_registers": max((k["registers"] for k in kernels.values()), default=0),
                "zero_spills": zero_spills,
                "kernels": kernels,
            }
            if arch == "sm_75":
                sm75_ptxas_out = ptxas_out
                sm75_kernels = kernels
                sm75_zero = zero_spills
        finally:
            if arch != "sm_75" and target_cubin.exists():
                target_cubin.unlink()

    all_zero_spills = all(v["zero_spills"] for v in multiarch_results.values())

    multiarch_meta = {
        "ptx_path": str(ptx_path),
        "ptx_bytes": int(ptx_path.stat().st_size),
        "cubin_sm75_path": str(cubin_path),
        "cubin_sm75_bytes": int(cubin_path.stat().st_size),
        "nvrtc_flags": ["--gpu-architecture=compute_75", "--std=c++17", "--fmad=false", "--prec-div=true", "--prec-sqrt=true"],
        "nvrtc_log": nvrtc_log,
        "targets": list(MULTIARCH_TARGETS),
        "all_zero_spills": all_zero_spills,
        "architectures": multiarch_results,
    }
    (out_dir / "hzv_cuda_multiarch_compile.json").write_text(json.dumps(multiarch_meta, indent=2), encoding="utf-8")

    # Conservar build/hzv_sm75_compile.json con todas sus claves previas + resumen multiarch
    meta = {
        "ptx_path": str(ptx_path),
        "cubin_path": str(cubin_path),
        "cubin_bytes": int(cubin_path.stat().st_size),
        "nvrtc_log": nvrtc_log,
        "ptxas_verbose": sm75_ptxas_out,
        "kernels": sm75_kernels,
        "zero_spills": sm75_zero,
        "multiarch_targets": list(MULTIARCH_TARGETS),
        "multiarch_zero_spills": all_zero_spills,
        "multiarch_report": str(out_dir / "hzv_cuda_multiarch_compile.json"),
    }
    (out_dir / "hzv_sm75_compile.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for arch in MULTIARCH_TARGETS:
        r = multiarch_results[arch]
        print(f"[{arch}] kernels={r['kernel_count']} max_regs={r['max_registers']} cubin={r['cubin_bytes']} B zero_spills={r['zero_spills']}")

    if not all_zero_spills:
        bad = {a: v["kernels"] for a, v in multiarch_results.items() if not v["zero_spills"]}
        raise RuntimeError(f"Spills detected in ptxas multi-arch output! {bad}")
    return meta


if __name__ == "__main__":
    compile_hzv_sm75()
