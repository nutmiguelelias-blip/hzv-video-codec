#!/usr/bin/env python3
"""HZV v1.1.0 (HZ-Video + VIDA + VIDA Forge + ANTIVIDA + HZ2 Audio) Motor Principal.

Co-Creator & Orchestrator: Miguel Elías Flores.

Unifica en un unico motor de produccion sin dependencia pesada (0 imports de torch):
  1. Runtime CUDA Driver API (`nvcuda.dll`) para `build/hzv_sm75.cubin` (GTX 1650 sm_75, 0 spills).
  2. Puente C11 (`build/hzv_native.dll`) para:
       - Audio lossless HZ2 (`Mid/Side + prefiltro + LPC-32 + NLMS + rango + CRC-32`).
       - Modo L video lossless GOP multihilo (`SKIP + MED + Delta temporal + Rice + CRC-32`).
       - Modo V (`VIDA Forge AskLargest + pack/unpack uint2 E2b / LOW64 + CRC-32`),
         con deteccion automatica de cortes de escena (I-frame), presupuesto adaptativo
         para P-frames de alto movimiento y relleno edge universal para resoluciones pares.
  3. Reconstructor acotado por fibra para video + audio comprimidos (estilo Instagram H.264/HE-AAC).
  4. Contenedor binario `.hzv` (`HZV1`, 100% retrocompatible) verificable por CRC-32.

Subcomandos CLI:
  verify | encode | decode | reconstruct | bench
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(pathlib.Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from hzv_audio_restore import compute_audio_metrics, restore_heaac_stereo  # noqa: E402

CUBIN_PATH = ROOT / "build" / "hzv_sm75.cubin"
NATIVE_DLL_PATH = ROOT / "build" / "hzv_native.dll"

_WINGET_FFMPEG_BIN = pathlib.Path(
    r"C:\Users\alner\AppData\Local\Microsoft\WinGet\Packages"
    r"\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin"
)

HZV_VERSION = "1.2.0"
HZV_MAGIC = b"HZV1"
HZV_HDR_FMT = "<4sBBBBIIIIIIHHIQ"  # 4+1+1+1+1 + 6*4 + 2*2 + 4 + 8 = 48 bytes (+4B CRC = 52B)
HZV_HDR_BYTES = 52
HZV_MODE_L = 1
HZV_MODE_V = 2
HZV_MODE_V12 = 3

QUALITY_PROFILES: dict[str, int] = {
    "master": 10,
    "balanced": 14,
    "compact": 18,
}


def _resolve_qp(qp: int | None, profile: str | None) -> int:
    """Resuelve QP efectivo: --qp explicito tiene precedencia sobre --profile (default balanced=14)."""
    if qp is not None:
        return int(qp)
    if profile is not None:
        return QUALITY_PROFILES[profile]
    return QUALITY_PROFILES["balanced"]

# Presets acotados por fibra para restauracion Instagram H.264 + HE-AAC
RECON_PRESETS: dict[str, dict[str, float | int]] = {
    "instagram": {
        "deblock_strength": 4,
        "sigma_noise": 0.5,
        "detail_boost": 0.0,
        "radius_max": 4.0,
        "motion_thresh": 7.0,
        "max_neighbor_w": 0.35,
        "chroma_sigma_y": 8.0,
        "chroma_sigma_c": 14.0,
        "chroma_radius": 4.0,
    },
    "suave": {
        "deblock_strength": 0,
        "sigma_noise": 0.4,
        "detail_boost": 0.0,
        "radius_max": 3.5,
        "motion_thresh": 6.0,
        "max_neighbor_w": 0.28,
        "chroma_sigma_y": 9.0,
        "chroma_sigma_c": 12.0,
        "chroma_radius": 3.0,
    },
}


def find_ffmpeg_tools() -> tuple[str, str]:
    """Localiza ffmpeg.exe y ffprobe.exe priorizando el paquete ffmpeg-9.1 verificado."""
    ffm = _WINGET_FFMPEG_BIN / "ffmpeg.exe"
    ffp = _WINGET_FFMPEG_BIN / "ffprobe.exe"
    if ffm.is_file() and ffp.is_file():
        return str(ffm), str(ffp)
    w_ffm = shutil.which("ffmpeg")
    w_ffp = shutil.which("ffprobe")
    if w_ffm and w_ffp:
        return w_ffm, w_ffp
    raise FileNotFoundError("No se encontraron ffmpeg/ffprobe en el sistema")


def check_nvidia_gpu_guard() -> dict[str, Any]:
    """Inspecciona nvidia-smi antes de reservar CUDA y calcula el presupuesto seguro de VRAM."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.free,memory.total,power.limit,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"nvidia-smi fallo (rc={res.returncode}): {res.stderr.strip()}")
    line = res.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    free_mib = int(float(parts[1]))
    total_mib = int(float(parts[2]))

    apps_res = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    apps = [a.strip() for a in apps_res.stdout.splitlines() if a.strip()]
    restricted = free_mib < 2800
    vram_budget_mib = min(700, int(total_mib * 0.18)) if restricted else min(1536, int(free_mib * 0.65))
    def _safe_float(s: str, default: float | None = None) -> float | None:
        try:
            return float(s)
        except (ValueError, TypeError):
            return default

    return {
        "name": parts[0],
        "free_mib": free_mib,
        "total_mib": total_mib,
        "power_limit_w": _safe_float(parts[3], None),
        "temp_c": int(float(parts[4])) if _safe_float(parts[4], None) is not None else -1,
        "active_compute_apps": apps,
        "restricted_mode": restricted,
        "vram_budget_mib": vram_budget_mib,
    }


def ffprobe_media(path: pathlib.Path) -> dict[str, Any]:
    """Obtiene metadatos exactos de video y audio via ffprobe."""
    _, ffprobe = find_ffmpeg_tools()
    cmd = [
        ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout)
    v_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        raise ValueError(f"Sin flujo de video en {path}")
    fps_str = v_stream.get("r_frame_rate") or v_stream.get("avg_frame_rate") or "30/1"
    if "/" in fps_str:
        num_s, den_s = fps_str.split("/", 1)
        fps_num, fps_den = int(num_s), max(1, int(den_s))
    else:
        fps_num, fps_den = int(round(float(fps_str) * 1000)), 1000
    nb_frames = int(v_stream["nb_frames"]) if v_stream.get("nb_frames") else 0
    return {
        "width": int(v_stream["width"]),
        "height": int(v_stream["height"]),
        "pix_fmt": v_stream.get("pix_fmt", "yuv420p"),
        "v_codec": v_stream.get("codec_name", ""),
        "fps_num": fps_num,
        "fps_den": fps_den,
        "fps": fps_num / fps_den,
        "nb_frames": nb_frames,
        "duration_s": float(info.get("format", {}).get("duration", 0.0)),
        "size_bytes": int(path.stat().st_size),
        "has_audio": a_stream is not None,
        "a_codec": a_stream.get("codec_name", "") if a_stream else "",
        "sample_rate": int(a_stream.get("sample_rate", 44100)) if a_stream else 0,
        "channels": int(a_stream.get("channels", 2)) if a_stream else 0,
    }


def read_exact(stream: Any, nbytes: int) -> bytes:
    """Lee exactamente nbytes de un pipe binario salvo EOF limpio."""
    chunks: list[bytes] = []
    rem = nbytes
    while rem > 0:
        chunk = stream.read(rem)
        if not chunk:
            break
        chunks.append(chunk)
        rem -= len(chunk)
    return b"".join(chunks)


def _pick_tile_shape(w: int, h: int) -> tuple[int, int]:
    """Elige geometria de tile de exactamente 256 pixeles que divide limpiamente W x H."""
    for tw, th in ((16, 16), (8, 32), (32, 8)):
        if w % tw == 0 and h % th == 0:
            return tw, th
    raise ValueError(f"Dimensiones de plano {w}x{h} no divisibles por tiles 256px (16x16, 8x32 o 32x8)")


def _modev_padded_dims(w: int, h: int) -> tuple[int, int]:
    """Calcula dimensiones pares alineadas para Modo V v1.1 (0 overhead en 720x1280; 1920x1080 -> 1920x1088)."""
    if w % 2 != 0 or h % 2 != 0:
        raise ValueError(f"Modo V requiere dimensiones YUV420p pares, recibido {w}x{h}")
    pad_w = (w + 15) & ~15
    if (pad_w // 2) % 16 == 0:
        pad_h = (h + 31) & ~31
    else:
        pad_h = (h + 63) & ~63
    return pad_w, pad_h


def _modev12_padded_dims(w: int, h: int) -> tuple[int, int]:
    """Alinea dimensiones pares a multiplos de 32 para Modo V v1.2.0 (16x16 exacto en Y, U y V)."""
    if w % 2 != 0 or h % 2 != 0:
        raise ValueError(f"Modo V v1.2 requiere dimensiones YUV420p pares, recibido {w}x{h}")
    pad_w = (w + 31) & ~31
    pad_h = (h + 31) & ~31
    return pad_w, pad_h


def _vida_q_to_lambda(quality: int) -> float:
    """Mapeo exponencial suave de --vida-q (10..100) a multiplicador Lagrangiano lambda_P_Y."""
    q = max(10, min(100, int(quality)))
    return float(80.0 * math.exp(-0.042 * (q - 80)))


class HzvV12SubSizes(ctypes.Structure):
    _fields_ = [
        ("header_crc_bytes", ctypes.c_uint32),
        ("tiers_bytes", ctypes.c_uint32),
        ("mv_bytes", ctypes.c_uint32),
        ("dc_bytes", ctypes.c_uint32),
        ("sb_scales_bytes", ctypes.c_uint32),
        ("ac_bytes", ctypes.c_uint32),
        ("total_bytes", ctypes.c_uint32),
    ]


def _pad_plane_edge(plane: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Rellena un plano 2D por replicacion de borde (edge) hasta (target_h, target_w)."""
    ph, pw = plane.shape
    if ph == target_h and pw == target_w:
        return plane
    return np.ascontiguousarray(np.pad(plane, ((0, target_h - ph), (0, target_w - pw)), mode="edge"))


class HzvNativeBridge:
    """Enlace ctypes a build/hzv_native.dll (C11 AVX2 + Win32 + HZ2)."""

    def __init__(self, dll_path: pathlib.Path = NATIVE_DLL_PATH):
        if not dll_path.is_file():
            raise FileNotFoundError(f"Falta DLL nativa: {dll_path}")
        lib_dir = str(dll_path.parent)
        try:
            os.add_dll_directory(lib_dir)
        except (OSError, AttributeError):
            pass
        self.lib = ctypes.CDLL(str(dll_path))
        self._bind()
        rc = self.lib.hzv_native_init()
        if rc != 0:
            raise RuntimeError(f"hzv_native_init fallo rc={rc}")

    def _bind(self) -> None:
        l = self.lib
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_u16_p = ctypes.POINTER(ctypes.c_uint16)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)
        c_i16_p = ctypes.POINTER(ctypes.c_int16)
        c_f32_p = ctypes.POINTER(ctypes.c_float)

        l.hzv_native_init.argtypes = []
        l.hzv_native_init.restype = ctypes.c_int
        l.hzv_crc32_mem.argtypes = [c_u8_p, ctypes.c_size_t]
        l.hzv_crc32_mem.restype = ctypes.c_uint32
        l.hzv_native_free.argtypes = [ctypes.c_void_p]
        l.hzv_native_free.restype = None

        l.hz2_free.argtypes = [ctypes.c_void_p]
        l.hz2_free.restype = None
        l.hz2_encode_pcm16_mem.argtypes = [
            c_i16_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ]
        l.hz2_encode_pcm16_mem.restype = ctypes.c_int
        l.hz2_decode_pcm16_mem.argtypes = [
            c_u8_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint32),
        ]
        l.hz2_decode_pcm16_mem.restype = ctypes.c_int

        l.hzv_encode_lossless_batch_mt.argtypes = [
            c_u8_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ]
        l.hzv_encode_lossless_batch_mt.restype = ctypes.c_int
        l.hzv_decode_lossless_batch_mt.argtypes = [
            c_u8_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_u8_p, ctypes.POINTER(ctypes.c_int),
        ]
        l.hzv_decode_lossless_batch_mt.restype = ctypes.c_int

        l.hzv_modev_asklargest_assign.argtypes = [
            c_f32_p, c_i16_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u8_p,
        ]
        l.hzv_modev_asklargest_assign.restype = ctypes.c_int

        l.hzv_modev_pack_plane.argtypes = [
            c_u8_p, c_i16_p, c_u16_p, c_u16_p, c_u32_p, c_u32_p, c_u32_p,
            ctypes.c_int, c_u8_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
        ]
        l.hzv_modev_pack_plane.restype = ctypes.c_int

        l.hzv_modev_unpack_plane.argtypes = [
            c_u8_p, ctypes.c_size_t, ctypes.c_int,
            c_u8_p, c_i16_p, c_u16_p, c_u16_p, c_u32_p, c_u32_p, c_u32_p,
        ]
        l.hzv_modev_unpack_plane.restype = ctypes.c_int

        # Bindings HZV v1.2.0 (entropia C11 Range Coder + CRC-32 + hist64 + compact/expand)
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_sub_p = ctypes.POINTER(HzvV12SubSizes)

        l.hzv_v12_hist64_l1.argtypes = [c_u8_p, c_u8_p, ctypes.c_size_t]
        l.hzv_v12_hist64_l1.restype = ctypes.c_float

        l.hzv_v12_compact_frame.argtypes = [
            ctypes.c_uint32, c_u8_p, c_u16_p, c_u8_p,
            c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p,
            c_u32_p,
        ]
        l.hzv_v12_compact_frame.restype = ctypes.c_int32

        l.hzv_v12_expand_frame.argtypes = [
            ctypes.c_uint32, c_u8_p,
            c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p,
            c_u32_p, c_u16_p, c_u8_p,
        ]
        l.hzv_v12_expand_frame.restype = ctypes.c_int32

        l.hzv_v12_encode_plane_gop.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            c_u8_p, c_i8_p, c_i8_p, c_i16_p, c_u8_p, c_u32_p,
            c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p,
            c_u8_p, ctypes.c_uint32, c_sub_p,
        ]
        l.hzv_v12_encode_plane_gop.restype = ctypes.c_int32

        l.hzv_v12_peek_plane_gop.argtypes = [
            c_u8_p, ctypes.c_uint32, c_u32_p, c_u32_p, c_u32_p, c_u32_p,
        ]
        l.hzv_v12_peek_plane_gop.restype = ctypes.c_int32

        l.hzv_v12_decode_plane_gop.argtypes = [
            c_u8_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            c_u8_p, c_i8_p, c_i8_p, c_i16_p, c_u8_p, c_u32_p,
            c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p,
            c_sub_p,
        ]
        l.hzv_v12_decode_plane_gop.restype = ctypes.c_int32

    def hist64_l1(self, y_cur: np.ndarray, y_prev: np.ndarray) -> float:
        ac = np.ascontiguousarray(y_cur, dtype=np.uint8)
        ap = np.ascontiguousarray(y_prev, dtype=np.uint8)
        return float(
            self.lib.hzv_v12_hist64_l1(
                ac.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ac.size,
            )
        )

    def crc32(self, data: bytes | bytearray | memoryview | np.ndarray) -> int:
        arr = np.frombuffer(data, dtype=np.uint8)
        if arr.size == 0:
            return 0
        return int(self.lib.hzv_crc32_mem(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), arr.size))

    def hz2_encode(self, pcm_i16: np.ndarray, sample_rate: int) -> bytes:
        pcm = np.ascontiguousarray(pcm_i16, dtype=np.int16)
        channels = 1 if pcm.ndim == 1 else int(pcm.shape[1])
        frames = int(pcm.shape[0])
        out_ptr = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        rc = self.lib.hz2_encode_pcm16_mem(
            pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            frames, channels, sample_rate,
            ctypes.byref(out_ptr), ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"hz2_encode_pcm16_mem fallo rc={rc}")
        try:
            return ctypes.string_at(out_ptr.value, out_len.value)
        finally:
            self.lib.hz2_free(out_ptr)

    def hz2_decode(self, blob: bytes) -> tuple[np.ndarray, int]:
        arr = np.frombuffer(blob, dtype=np.uint8)
        out_ptr = ctypes.c_void_p()
        out_frames = ctypes.c_size_t()
        out_ch = ctypes.c_int()
        out_sr = ctypes.c_uint32()
        rc = self.lib.hz2_decode_pcm16_mem(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), arr.size,
            ctypes.byref(out_ptr), ctypes.byref(out_frames),
            ctypes.byref(out_ch), ctypes.byref(out_sr),
        )
        if rc != 0:
            raise RuntimeError(f"hz2_decode_pcm16_mem fallo rc={rc} (corrupcion/CRC si rc<0)")
        try:
            n_samp = int(out_frames.value) * int(out_ch.value)
            raw = ctypes.string_at(out_ptr.value, n_samp * 2)
            pcm = np.frombuffer(raw, dtype=np.int16).reshape(int(out_frames.value), int(out_ch.value)).copy()
            return pcm, int(out_sr.value)
        finally:
            self.lib.hz2_free(out_ptr)

    def encode_lossless_batch(
        self, yuv_batch: np.ndarray, width: int, height: int, gop_size: int = 16, n_threads: int = 0
    ) -> bytes:
        arr = np.ascontiguousarray(yuv_batch, dtype=np.uint8)
        n_frames = int(arr.shape[0])
        if n_threads <= 0:
            n_threads = min(12, max(1, os.cpu_count() or 4))
        out_ptr = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        rc = self.lib.hzv_encode_lossless_batch_mt(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_frames, width, height, gop_size, n_threads,
            ctypes.byref(out_ptr), ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"hzv_encode_lossless_batch_mt fallo rc={rc}")
        try:
            return ctypes.string_at(out_ptr.value, out_len.value)
        finally:
            self.lib.hzv_native_free(out_ptr)

    def decode_lossless_batch(
        self, blob: bytes, n_frames_expected: int, width: int, height: int, n_threads: int = 0
    ) -> np.ndarray:
        arr = np.frombuffer(blob, dtype=np.uint8)
        if n_threads <= 0:
            n_threads = min(12, max(1, os.cpu_count() or 4))
        frame_bytes = (width * height * 3) // 2
        out = np.empty((n_frames_expected, frame_bytes), dtype=np.uint8)
        out_n = ctypes.c_int()
        rc = self.lib.hzv_decode_lossless_batch_mt(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), arr.size,
            width, height, n_threads,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.byref(out_n),
        )
        if rc == -2:
            raise ValueError("CRC-32 invalido en bloque lossless Modo L (HZLB)")
        if rc != 0 or out_n.value != n_frames_expected:
            raise RuntimeError(f"hzv_decode_lossless_batch_mt fallo rc={rc}, out={out_n.value}")
        return out


class CudaSm75Runtime:
    """Driver API directo sobre nvcuda.dll para kernels sm_75 de HZV."""

    def __init__(self, cubin_path: pathlib.Path = CUBIN_PATH):
        if not cubin_path.is_file():
            raise FileNotFoundError(f"Falta cubin sm_75: {cubin_path}")
        self.guard = check_nvidia_gpu_guard()
        self.cu = ctypes.WinDLL("nvcuda.dll")
        self._bind()
        self._check(self.cu.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        self._check(self.cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        self.dev = dev
        self.ctx = ctypes.c_void_p()
        self._check(self.cu.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, self.dev), "cuCtxCreate_v2")
        self.mod = ctypes.c_void_p()
        self._check(self.cu.cuModuleLoad(ctypes.byref(self.mod), str(cubin_path).encode("utf-8")), "cuModuleLoad")
        self.funcs: dict[str, ctypes.c_void_p] = {}
        self.allocated_bytes = 0
        self.budget_bytes = int(self.guard["vram_budget_mib"]) * 1024 * 1024
        self._allocs: list[int] = []

    def _bind(self) -> None:
        c = self.cu
        c.cuInit.argtypes = [ctypes.c_uint]
        c.cuInit.restype = ctypes.c_int
        c.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        c.cuDeviceGet.restype = ctypes.c_int
        c.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
        c.cuCtxCreate_v2.restype = ctypes.c_int
        c.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        c.cuCtxSetCurrent.restype = ctypes.c_int
        c.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
        c.cuCtxDestroy_v2.restype = ctypes.c_int
        c.cuCtxSynchronize.argtypes = []
        c.cuCtxSynchronize.restype = ctypes.c_int
        c.cuModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        c.cuModuleLoad.restype = ctypes.c_int
        c.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        c.cuModuleGetFunction.restype = ctypes.c_int
        c.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        c.cuMemAlloc_v2.restype = ctypes.c_int
        c.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        c.cuMemFree_v2.restype = ctypes.c_int
        c.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        c.cuMemcpyHtoD_v2.restype = ctypes.c_int
        c.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        c.cuMemcpyDtoH_v2.restype = ctypes.c_int
        c.cuMemcpyDtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t]
        c.cuMemcpyDtoD_v2.restype = ctypes.c_int
        c.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ]
        c.cuLaunchKernel.restype = ctypes.c_int
        c.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        c.cuEventCreate.restype = ctypes.c_int
        c.cuEventDestroy_v2.argtypes = [ctypes.c_void_p]
        c.cuEventDestroy_v2.restype = ctypes.c_int
        c.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        c.cuEventRecord.restype = ctypes.c_int
        c.cuEventSynchronize.argtypes = [ctypes.c_void_p]
        c.cuEventSynchronize.restype = ctypes.c_int
        c.cuEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
        c.cuEventElapsedTime.restype = ctypes.c_int

    @staticmethod
    def _check(rc: int, name: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA error {name}: code={rc}")

    def ensure_current(self) -> None:
        if getattr(self, "ctx", None):
            self._check(self.cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

    def get_func(self, name: str) -> ctypes.c_void_p:
        self.ensure_current()
        if name not in self.funcs:
            fn = ctypes.c_void_p()
            self._check(self.cu.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode("utf-8")), f"GetFunc({name})")
            self.funcs[name] = fn
        return self.funcs[name]

    def alloc(self, nbytes: int) -> ctypes.c_uint64:
        self.ensure_current()
        size = max(256, int(nbytes))
        if self.allocated_bytes + size > self.budget_bytes:
            raise MemoryError(
                f"Presupuesto seguro VRAM excedido ({(self.allocated_bytes + size) / 1048576:.1f} MiB > "
                f"{self.budget_bytes / 1048576:.1f} MiB)"
            )
        ptr = ctypes.c_uint64()
        self._check(self.cu.cuMemAlloc_v2(ctypes.byref(ptr), size), "cuMemAlloc_v2")
        self.allocated_bytes += size
        self._allocs.append(ptr.value)
        return ptr

    def htod(self, dst_dev: ctypes.c_uint64, arr: np.ndarray) -> None:
        self.ensure_current()
        c_arr = np.ascontiguousarray(arr)
        self._check(self.cu.cuMemcpyHtoD_v2(dst_dev, c_arr.ctypes.data, c_arr.nbytes), "cuMemcpyHtoD_v2")

    def dtoh(self, dst_host: np.ndarray, src_dev: ctypes.c_uint64, nbytes: int | None = None) -> np.ndarray:
        self.ensure_current()
        nb = dst_host.nbytes if nbytes is None else nbytes
        self._check(self.cu.cuMemcpyDtoH_v2(dst_host.ctypes.data, src_dev, nb), "cuMemcpyDtoH_v2")
        return dst_host

    def dtod(self, dst_dev: ctypes.c_uint64, src_dev: ctypes.c_uint64, nbytes: int) -> None:
        self.ensure_current()
        self._check(self.cu.cuMemcpyDtoD_v2(dst_dev, src_dev, nbytes), "cuMemcpyDtoD_v2")

    def launch(self, name: str, grid: tuple[int, int, int], block: tuple[int, int, int], args: list[Any]) -> None:
        fn = self.get_func(name)
        c_arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        self._check(
            self.cu.cuLaunchKernel(
                fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, None, c_arr, None
            ),
            f"Launch({name})",
        )

    def sync(self) -> None:
        self.ensure_current()
        self._check(self.cu.cuCtxSynchronize(), "cuCtxSynchronize")

    def create_event(self) -> ctypes.c_void_p:
        self.ensure_current()
        ev = ctypes.c_void_p()
        self._check(self.cu.cuEventCreate(ctypes.byref(ev), 0), "cuEventCreate")
        return ev

    def record_event(self, ev: ctypes.c_void_p) -> None:
        self.ensure_current()
        self._check(self.cu.cuEventRecord(ev, None), "cuEventRecord")

    def elapsed_ms(self, ev_start: ctypes.c_void_p, ev_end: ctypes.c_void_p) -> float:
        self.ensure_current()
        self._check(self.cu.cuEventSynchronize(ev_end), "cuEventSynchronize")
        ms = ctypes.c_float()
        self._check(self.cu.cuEventElapsedTime(ctypes.byref(ms), ev_start, ev_end), "cuEventElapsedTime")
        return float(ms.value)

    def destroy_event(self, ev: ctypes.c_void_p) -> None:
        self.cu.cuEventDestroy_v2(ev)

    def close(self) -> None:
        if getattr(self, "ctx", None):
            try:
                self.cu.cuCtxSetCurrent(self.ctx)
            except Exception:
                pass
        for ptr in self._allocs:
            try:
                self.cu.cuMemFree_v2(ctypes.c_uint64(ptr))
            except Exception:
                pass
        self._allocs.clear()
        if getattr(self, "ctx", None):
            try:
                self.cu.cuCtxDestroy_v2(self.ctx)
            except Exception:
                pass
            self.ctx = None

    def __enter__(self) -> "CudaSm75Runtime":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class FiberReconstructorGpu:
    """Ejecuta deblocking 8x8 + doble FWHT_256 + fusion temporal + croma guiado en sm_75."""

    def __init__(self, cuda: CudaSm75Runtime, width: int, height: int, max_batch: int = 34, preset: str = "instagram"):
        if width % 2 != 0 or height % 2 != 0:
            raise ValueError(f"Se requiere YUV420p par, recibido {width}x{height}")
        self.cuda = cuda
        self.w = width
        self.h = height
        self.wc = width // 2
        self.hc = height // 2
        self.max_batch = max_batch
        self.params = dict(RECON_PRESETS[preset])

        y_elems = max_batch * height * width
        c_elems = (max_batch - 2 if max_batch > 4 else max_batch) * self.hc * self.wc
        c_elems = max(max_batch * self.hc * self.wc, c_elems)

        self.d_y_raw = cuda.alloc(y_elems)
        self.d_y_deb = cuda.alloc(y_elems)
        self.d_y_acc = cuda.alloc(y_elems * 4)
        self.d_y_out = cuda.alloc(y_elems)
        self.d_c_in = cuda.alloc(c_elems)
        self.d_c_out = cuda.alloc(c_elems)
        self.ev0 = cuda.create_event()
        self.ev1 = cuda.create_event()
        self.gpu_kernel_ms = 0.0
        self.gpu_frames = 0

    def process_batch(
        self, y_batch: np.ndarray, u_out_in: np.ndarray, v_out_in: np.ndarray, t_offset: int, b_out: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reconstruye `b_out` cuadros centrales usando ventana completa `y_batch` [B_total, H, W]."""
        b_tot = int(y_batch.shape[0])
        if b_tot > self.max_batch:
            raise ValueError(f"Lote B_total={b_tot} excede max_batch={self.max_batch}")
        p = self.params
        w, h, wc, hc = self.w, self.h, self.wc, self.hc
        cuda = self.cuda

        y_bytes = b_tot * h * w
        c_bytes = b_out * hc * wc
        cuda.htod(self.d_y_raw, y_batch)

        cuda.record_event(self.ev0)
        cuda.dtod(self.d_y_deb, self.d_y_raw, y_bytes)

        c_B = ctypes.c_int(b_tot)
        c_H = ctypes.c_int(h)
        c_W = ctypes.c_int(w)
        deb_val = int(p["deblock_strength"])
        c_deb = ctypes.c_int(deb_val)

        if deb_val > 0:
            gx_v = ((w // 8) + 15) // 16
            gy_v = (h + 15) // 16
            if gx_v > 0:
                cuda.launch(
                    "hzv_deblock8x8_vert_sm75", (gx_v, gy_v, b_tot), (16, 16, 1),
                    [self.d_y_raw, self.d_y_deb, c_B, c_H, c_W, c_deb],
                )
            gx_h = (w + 31) // 32
            gy_h = ((h // 8) + 7) // 8
            if gy_h > 0:
                cuda.launch(
                    "hzv_deblock8x8_horiz_sm75", (gx_h, gy_h, b_tot), (32, 8, 1),
                    [self.d_y_deb, c_B, c_H, c_W, c_deb],
                )

        c_sig = ctypes.c_float(float(p["sigma_noise"]))
        c_bst = ctypes.c_float(float(p["detail_boost"]))
        c_rad = ctypes.c_float(float(p["radius_max"]))

        for shift_px, acc_half in ((0, 0), (8, 1)):
            nx = (w + shift_px + 15) >> 4
            ny = (h + shift_px + 15) >> 4
            grid_x = (nx * ny + 3) // 4
            c_sh = ctypes.c_int(shift_px)
            c_acc = ctypes.c_int(acc_half)
            cuda.launch(
                "hzv_fwht256_restore_luma_pass_sm75", (grid_x, b_tot, 1), (128, 1, 1),
                [self.d_y_deb, self.d_y_acc, c_B, c_H, c_W, c_sh, c_sig, c_bst, c_rad, c_acc],
            )

        c_toff = ctypes.c_int(t_offset)
        c_bout = ctypes.c_int(b_out)
        c_mthr = ctypes.c_float(float(p["motion_thresh"]))
        c_mw = ctypes.c_float(float(p["max_neighbor_w"]))
        cuda.launch(
            "hzv_temporal_blend_luma_sm75", ((w + 31) // 32, (h + 7) // 8, b_out), (32, 8, 1),
            [self.d_y_acc, self.d_y_out, c_B, c_toff, c_bout, c_H, c_W, c_mthr, c_mw],
        )

        # Croma U y V guiado por la luma Y reconstituida (solo los b_out cuadros finales)
        y_out_host = np.empty((b_out, h, w), dtype=np.uint8)
        u_out_host = np.empty((b_out, hc, wc), dtype=np.uint8)
        v_out_host = np.empty((b_out, hc, wc), dtype=np.uint8)

        c_Hc = ctypes.c_int(hc)
        c_Wc = ctypes.c_int(wc)
        c_sy = ctypes.c_float(float(p["chroma_sigma_y"]))
        c_sc = ctypes.c_float(float(p["chroma_sigma_c"]))
        c_crad = ctypes.c_float(float(p["chroma_radius"]))
        c_grid = ((wc + 31) // 32, (hc + 7) // 8, b_out)

        cuda.htod(self.d_c_in, u_out_in)
        cuda.launch(
            "hzv_chroma_guided_420_sm75", c_grid, (32, 8, 1),
            [self.d_c_in, self.d_y_out, self.d_c_out, c_bout, c_Hc, c_Wc, c_sy, c_sc, c_crad],
        )
        cuda.record_event(self.ev1)
        cuda.dtoh(u_out_host, self.d_c_out, c_bytes)
        kernel_ms = cuda.elapsed_ms(self.ev0, self.ev1)

        cuda.htod(self.d_c_in, v_out_in)
        cuda.record_event(self.ev0)
        cuda.launch(
            "hzv_chroma_guided_420_sm75", c_grid, (32, 8, 1),
            [self.d_c_in, self.d_y_out, self.d_c_out, c_bout, c_Hc, c_Wc, c_sy, c_sc, c_crad],
        )
        cuda.record_event(self.ev1)
        cuda.dtoh(v_out_host, self.d_c_out, c_bytes)
        kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)
        cuda.dtoh(y_out_host, self.d_y_out, b_out * h * w)

        self.gpu_kernel_ms += kernel_ms
        self.gpu_frames += b_out
        return y_out_host, u_out_host, v_out_host


class ModeVGpuSession:
    """Codificador/decodificador GPU sm_75 de bucle cerrado para Modo V (VIDA E2b + AskLargest)."""

    def __init__(self, cuda: CudaSm75Runtime, bridge: HzvNativeBridge, width: int, height: int):
        self.cuda = cuda
        self.bridge = bridge
        self.w = width
        self.h = height
        self.wc = width // 2
        self.hc = height // 2
        self.tw_y, self.th_y = _pick_tile_shape(self.w, self.h)
        self.tw_c, self.th_c = _pick_tile_shape(self.wc, self.hc)
        self.nt_y = (self.w // self.tw_y) * (self.h // self.th_y)
        self.nt_c = (self.wc // self.tw_c) * (self.hc // self.th_c)

        max_nt = max(self.nt_y, self.nt_c)
        y_bytes = self.w * self.h
        c_bytes = self.wc * self.hc

        # Buffers de referencia reconstruida doble (ping-pong Y, U, V en VRAM)
        self.d_prev = [cuda.alloc(y_bytes), cuda.alloc(c_bytes), cuda.alloc(c_bytes)]
        self.d_curr = [cuda.alloc(y_bytes), cuda.alloc(c_bytes), cuda.alloc(c_bytes)]
        self.d_in_p = [cuda.alloc(y_bytes), cuda.alloc(c_bytes), cuda.alloc(c_bytes)]

        # Scratch reutilizable por plano (sin cudaMalloc dentro del bucle de cuadros)
        self.d_wht = cuda.alloc(max_nt * 256 * 4)
        self.d_dc_q = cuda.alloc(max_nt * 2)
        self.d_ac_e = cuda.alloc(max_nt * 4)
        self.d_tiers = cuda.alloc(max_nt)
        self.d_low_sc = cuda.alloc(max_nt * 2)
        self.d_low_q12 = cuda.alloc(max_nt * 16 * 2)
        self.d_e2b_sel = cuda.alloc(max_nt * 4)
        self.d_e2b_meta = cuda.alloc(max_nt * 4)
        self.d_e2b_q24 = cuda.alloc(max_nt * 32 * 4)

        self.h_dc_q = np.empty(max_nt, dtype=np.int16)
        self.h_ac_e = np.empty(max_nt, dtype=np.float32)
        self.h_tiers = np.empty(max_nt, dtype=np.uint8)
        self.h_low_sc = np.empty(max_nt, dtype=np.uint16)
        self.h_low_q12 = np.empty(max_nt * 16, dtype=np.uint16)
        self.h_e2b_sel = np.empty(max_nt, dtype=np.uint32)
        self.h_e2b_meta = np.empty(max_nt, dtype=np.uint32)
        self.h_e2b_q24 = np.empty(max_nt * 32, dtype=np.uint32)
        self.h_pack = np.empty(128 + max_nt * 116, dtype=np.uint8)

        self.ev0 = cuda.create_event()
        self.ev1 = cuda.create_event()
        self.gpu_kernel_ms = 0.0
        self.c_pack_ms = 0.0
        self.tier_counts = [0, 0, 0, 0]

    @staticmethod
    def _budgets_for_plane(n_tiles: int, is_pframe: int, is_chroma: bool, quality: int) -> tuple[int, int, float, int]:
        q = max(10, min(100, int(quality))) / 100.0
        if not is_pframe:
            e2b_frac = 0.72 * q if not is_chroma else 0.30 * q
            low_frac = 0.25 if not is_chroma else 0.45
        else:
            e2b_frac = 0.14 * q if not is_chroma else 0.04 * q
            low_frac = 0.24 * q if not is_chroma else 0.18 * q
        k_e2b = min(n_tiles, max(0, int(round(n_tiles * e2b_frac))))
        k_low64 = min(max(0, n_tiles - k_e2b), int(round(n_tiles * low_frac)))
        skip_ac = 48.0 if not is_chroma else 24.0
        skip_dc = 3 if not is_chroma else 2
        return k_e2b, k_low64, skip_ac, skip_dc

    def _plane_meta(self, p_idx: int) -> tuple[int, int, int, int, int]:
        if p_idx == 0:
            return self.w, self.h, self.tw_y, self.th_y, self.nt_y
        return self.wc, self.hc, self.tw_c, self.th_c, self.nt_c

    def encode_frame(self, y_u8: np.ndarray, u_u8: np.ndarray, v_u8: np.ndarray, is_pframe: int, quality: int) -> bytes:
        planes = (y_u8, u_u8, v_u8)
        out_chunks: list[bytes] = []
        lib = self.bridge.lib
        cuda = self.cuda

        for p_idx, arr in enumerate(planes):
            pw, ph, tw, th, nt = self._plane_meta(p_idx)
            grid = ((nt + 3) // 4, 1, 1)
            cuda.htod(self.d_in_p[p_idx], arr)

            c_pw = ctypes.c_int(pw)
            c_ph = ctypes.c_int(ph)
            c_tw = ctypes.c_int(tw)
            c_th = ctypes.c_int(th)
            c_pf = ctypes.c_int(is_pframe)

            cuda.record_event(self.ev0)
            cuda.launch(
                "hzv_modev_analyze_plane_sm75", grid, (128, 1, 1),
                [
                    self.d_in_p[p_idx], self.d_prev[p_idx], self.d_wht,
                    self.d_dc_q, self.d_ac_e, c_pw, c_ph, c_tw, c_th, c_pf,
                ],
            )
            cuda.record_event(self.ev1)
            cuda.dtoh(self.h_dc_q, self.d_dc_q, nt * 2)
            cuda.dtoh(self.h_ac_e, self.d_ac_e, nt * 4)
            self.gpu_kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)

            t_c0 = time.perf_counter()
            k_e2b, k_low64, skip_ac, skip_dc = self._budgets_for_plane(nt, is_pframe, p_idx > 0, quality)
            if is_pframe == 1 and float(np.mean(self.h_ac_e[:nt])) > 750.0:
                q = max(10, min(100, int(quality))) / 100.0
                k_e2b = min(nt, max(k_e2b, int(round(nt * 0.34 * q))))
                k_low64 = min(nt - k_e2b, max(k_low64, int(round(nt * 0.36 * q))))
            rc = lib.hzv_modev_asklargest_assign(
                self.h_ac_e.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.h_dc_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                nt, is_pframe, ctypes.c_float(skip_ac), skip_dc, k_e2b, k_low64,
                self.h_tiers.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            if rc != 0:
                raise RuntimeError(f"hzv_modev_asklargest_assign rc={rc}")
            self.c_pack_ms += (time.perf_counter() - t_c0) * 1000.0

            cuda.htod(self.d_tiers, self.h_tiers[:nt])
            cuda.record_event(self.ev0)
            cuda.launch(
                "hzv_modev_quant_recon_plane_sm75", grid, (128, 1, 1),
                [
                    self.d_wht, self.d_tiers, self.d_prev[p_idx], self.d_dc_q,
                    self.d_low_sc, self.d_low_q12,
                    self.d_e2b_sel, self.d_e2b_meta, self.d_e2b_q24,
                    self.d_curr[p_idx], c_pw, c_ph, c_tw, c_th, c_pf,
                ],
            )
            cuda.record_event(self.ev1)

            counts = np.bincount(self.h_tiers[:nt], minlength=4)
            for ti in range(4):
                self.tier_counts[ti] += int(counts[ti])
            if counts[2] > 0:
                cuda.dtoh(self.h_low_sc, self.d_low_sc, nt * 2)
                cuda.dtoh(self.h_low_q12, self.d_low_q12, nt * 16 * 2)
            if counts[3] > 0:
                cuda.dtoh(self.h_e2b_sel, self.d_e2b_sel, nt * 4)
                cuda.dtoh(self.h_e2b_meta, self.d_e2b_meta, nt * 4)
                cuda.dtoh(self.h_e2b_q24, self.d_e2b_q24, nt * 32 * 4)
            self.gpu_kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)

            t_c1 = time.perf_counter()
            out_len = ctypes.c_size_t()
            rc = lib.hzv_modev_pack_plane(
                self.h_tiers.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.h_dc_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                self.h_low_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                self.h_low_q12.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                self.h_e2b_sel.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                self.h_e2b_meta.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                self.h_e2b_q24.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                nt,
                self.h_pack.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.h_pack.nbytes,
                ctypes.byref(out_len),
            )
            self.c_pack_ms += (time.perf_counter() - t_c1) * 1000.0
            if rc != 0:
                raise RuntimeError(f"hzv_modev_pack_plane rc={rc}")
            p_bytes = self.h_pack[: out_len.value].tobytes()
            out_chunks.append(struct.pack("<I", len(p_bytes)))
            out_chunks.append(p_bytes)

            # Bucle cerrado: curr reconstruido pasa a prev_recon del cuadro siguiente
            self.d_prev[p_idx], self.d_curr[p_idx] = self.d_curr[p_idx], self.d_prev[p_idx]

        return b"".join(out_chunks)

    def read_recon_from_gpu(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Descarga la reconstruccion actual (almacenada en d_prev tras el swap de cierre)."""
        y = np.empty((self.h, self.w), dtype=np.uint8)
        u = np.empty((self.hc, self.wc), dtype=np.uint8)
        v = np.empty((self.hc, self.wc), dtype=np.uint8)
        self.cuda.dtoh(y, self.d_prev[0], y.nbytes)
        self.cuda.dtoh(u, self.d_prev[1], u.nbytes)
        self.cuda.dtoh(v, self.d_prev[2], v.nbytes)
        return y, u, v

    def decode_frame(self, frame_blob: bytes, is_pframe: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lib = self.bridge.lib
        cuda = self.cuda
        pos = 0
        out_planes: list[np.ndarray] = []

        for p_idx in range(3):
            pw, ph, tw, th, nt = self._plane_meta(p_idx)
            if pos + 4 > len(frame_blob):
                raise ValueError("Frame Modo V truncado en cabecera de plano")
            plen = struct.unpack_from("<I", frame_blob, pos)[0]
            pos += 4
            if pos + plen > len(frame_blob):
                raise ValueError("Frame Modo V truncado en payload de plano")
            p_arr = np.frombuffer(frame_blob, dtype=np.uint8, count=plen, offset=pos)
            pos += plen

            t_c0 = time.perf_counter()
            rc = lib.hzv_modev_unpack_plane(
                p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), plen, nt,
                self.h_tiers.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.h_dc_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                self.h_low_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                self.h_low_q12.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                self.h_e2b_sel.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                self.h_e2b_meta.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                self.h_e2b_q24.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            )
            self.c_pack_ms += (time.perf_counter() - t_c0) * 1000.0
            if rc == -2:
                raise ValueError("CRC-32 invalido en plano Modo V")
            if rc != 0:
                raise RuntimeError(f"hzv_modev_unpack_plane rc={rc}")

            cuda.htod(self.d_tiers, self.h_tiers[:nt])
            cuda.htod(self.d_dc_q, self.h_dc_q[:nt])
            has_low = int(np.count_nonzero(self.h_tiers[:nt] == 2)) > 0
            has_e2b = int(np.count_nonzero(self.h_tiers[:nt] == 3)) > 0
            if has_low:
                cuda.htod(self.d_low_sc, self.h_low_sc[:nt])
                cuda.htod(self.d_low_q12, self.h_low_q12[: nt * 16])
            if has_e2b:
                cuda.htod(self.d_e2b_sel, self.h_e2b_sel[:nt])
                cuda.htod(self.d_e2b_meta, self.h_e2b_meta[:nt])
                cuda.htod(self.d_e2b_q24, self.h_e2b_q24[: nt * 32])

            grid = ((nt + 3) // 4, 1, 1)
            cuda.record_event(self.ev0)
            cuda.launch(
                "hzv_modev_decode_plane_sm75", grid, (128, 1, 1),
                [
                    self.d_tiers, self.d_prev[p_idx], self.d_dc_q,
                    self.d_low_sc, self.d_low_q12,
                    self.d_e2b_sel, self.d_e2b_meta, self.d_e2b_q24,
                    self.d_curr[p_idx],
                    ctypes.c_int(pw), ctypes.c_int(ph),
                    ctypes.c_int(tw), ctypes.c_int(th),
                    ctypes.c_int(is_pframe),
                ],
            )
            cuda.record_event(self.ev1)
            host_plane = np.empty((ph, pw), dtype=np.uint8)
            cuda.dtoh(host_plane, self.d_curr[p_idx], pw * ph)
            self.gpu_kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)

            out_planes.append(host_plane)
            self.d_prev[p_idx], self.d_curr[p_idx] = self.d_curr[p_idx], self.d_prev[p_idx]

        if pos != len(frame_blob):
            raise ValueError("Sobran bytes en frame Modo V")
        return out_planes[0], out_planes[1], out_planes[2]


class ModeV12GpuSession:
    """Codificador/decodificador GPU sm_75 + C11 Range Coder de bucle cerrado para HZV v1.2.0 (HZV2)."""

    _SB_SZ = (3, 12, 48, 192)

    def __init__(self, cuda: CudaSm75Runtime, bridge: HzvNativeBridge, pad_w: int, pad_h: int):
        if pad_w % 32 != 0 or pad_h % 32 != 0:
            raise ValueError(f"ModeV12GpuSession requiere multiplos de 32, recibido {pad_w}x{pad_h}")
        self.cuda = cuda
        self.bridge = bridge
        self.w = pad_w
        self.h = pad_h
        self.wc = pad_w // 2
        self.hc = pad_h // 2
        self.nx_y = self.w // 16
        self.ny_y = self.h // 16
        self.nt_y = self.nx_y * self.ny_y
        self.nx_c = self.wc // 16
        self.ny_c = self.hc // 16
        self.nt_c = self.nx_c * self.ny_c
        max_nt = max(self.nt_y, self.nt_c)

        y_bytes = self.w * self.h
        c_bytes = self.wc * self.hc

        # Ping-pong reconstruido y MVs temporales en VRAM para los 3 planos (Y, U, V)
        self.d_prev = [cuda.alloc(y_bytes), cuda.alloc(c_bytes), cuda.alloc(c_bytes)]
        self.d_curr = [cuda.alloc(y_bytes), cuda.alloc(c_bytes), cuda.alloc(c_bytes)]
        self.d_in_p = [cuda.alloc(y_bytes), cuda.alloc(c_bytes), cuda.alloc(c_bytes)]
        self.d_prev_mvx = [cuda.alloc(self.nt_y), cuda.alloc(self.nt_c), cuda.alloc(self.nt_c)]
        self.d_prev_mvy = [cuda.alloc(self.nt_y), cuda.alloc(self.nt_c), cuda.alloc(self.nt_c)]
        self.d_me_mvx = [cuda.alloc(self.nt_y), cuda.alloc(self.nt_c), cuda.alloc(self.nt_c)]
        self.d_me_mvy = [cuda.alloc(self.nt_y), cuda.alloc(self.nt_c), cuda.alloc(self.nt_c)]
        self.d_out_mvx = [cuda.alloc(self.nt_y), cuda.alloc(self.nt_c), cuda.alloc(self.nt_c)]
        self.d_out_mvy = [cuda.alloc(self.nt_y), cuda.alloc(self.nt_c), cuda.alloc(self.nt_c)]

        self.d_mc_sad = cuda.alloc(max_nt * 4)
        self.d_tiers = cuda.alloc(max_nt)
        self.d_dc_q = cuda.alloc(max_nt * 2)
        self.d_sb_mask = cuda.alloc(max_nt)
        self.d_scales = cuda.alloc(max_nt * 4 * 2)
        self.d_ac_sym = cuda.alloc(max_nt * 256)

        # Buffers host reutilizables (1 cuadro)
        self.h_mc_sad = np.empty(max_nt, dtype=np.uint32)
        self.h_tiers = np.empty(max_nt, dtype=np.uint8)
        self.h_mv_dx = np.empty(max_nt, dtype=np.int8)
        self.h_mv_dy = np.empty(max_nt, dtype=np.int8)
        self.h_dc_q = np.empty(max_nt, dtype=np.int16)
        self.h_sb_mask = np.empty(max_nt, dtype=np.uint8)
        self.h_scales = np.empty(max_nt * 4, dtype=np.uint16)
        self.h_ac_sym = np.empty(max_nt * 256, dtype=np.uint8)

        # Buffers host de compactacion por banda (1 cuadro)
        self.h_b_sc = [np.empty(max_nt, dtype=np.uint16) for _ in range(4)]
        self.h_b_sy = [np.empty(max_nt * sz, dtype=np.uint8) for sz in self._SB_SZ]

        self.ev0 = cuda.create_event()
        self.ev1 = cuda.create_event()
        self.gpu_kernel_ms = 0.0
        self.c_cpu_ms = 0.0
        self.tier_counts = [0, 0, 0, 0, 0, 0]
        self.substream_bytes = {
            "header_crc_bytes": 0,
            "tiers_bytes": 0,
            "mv_bytes": 0,
            "dc_bytes": 0,
            "sb_scales_bytes": 0,
            "ac_bytes": 0,
        }
        self._has_prev_mv = [0, 0, 0]
        self._reset_gop_buffers()

    def _reset_gop_buffers(self) -> None:
        self._gop_n_frames = 0
        self._gop_planes: list[dict[str, Any]] = [
            {
                "tiers": [],
                "mv_dx": [],
                "mv_dy": [],
                "dc_q": [],
                "sb_mask": [],
                "b_sc": [[], [], [], []],
                "b_sy": [[], [], [], []],
                "n_b": [0, 0, 0, 0],
            }
            for _ in range(3)
        ]

    def _plane_meta(self, p_idx: int) -> tuple[int, int, int, int, int]:
        if p_idx == 0:
            return self.w, self.h, self.nx_y, self.ny_y, self.nt_y
        return self.wc, self.hc, self.nx_c, self.ny_c, self.nt_c

    def check_scene_cut_and_me_y(
        self, y_pad: np.ndarray, y_orig: np.ndarray, prev_y_orig: np.ndarray, quality: int
    ) -> tuple[bool, float, float]:
        """Evalua hist_L1_orig + mc_mad compensado por movimiento en GPU; deja ME Y lista si no hay corte."""
        t_c0 = time.perf_counter()
        hist_l1 = self.bridge.hist64_l1(y_orig, prev_y_orig)
        self.c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0

        lam_y = _vida_q_to_lambda(quality)
        pw, ph, _, _, nt = self._plane_meta(0)
        grid = ((nt + 3) // 4, 1, 1)
        cuda = self.cuda
        cuda.htod(self.d_in_p[0], y_pad)
        cuda.record_event(self.ev0)
        cuda.launch(
            "hzv_modev12_me_plane_sm75", grid, (128, 1, 1),
            [
                self.d_in_p[0], self.d_prev[0],
                self.d_prev_mvx[0], self.d_prev_mvy[0],
                self.d_me_mvx[0], self.d_me_mvy[0], self.d_mc_sad,
                ctypes.c_int(pw), ctypes.c_int(ph),
                ctypes.c_float(float(lam_y * 1.15)),
                ctypes.c_int(self._has_prev_mv[0]),
            ],
        )
        cuda.record_event(self.ev1)
        cuda.dtoh(self.h_mc_sad, self.d_mc_sad, nt * 4)
        self.gpu_kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)

        mc_mad = float(np.sum(self.h_mc_sad[:nt], dtype=np.uint64)) / float(pw * ph)
        is_cut = (
            (mc_mad > 15.0 and hist_l1 > 0.25)
            or (mc_mad > 26.0)
            or (hist_l1 > 0.50 and mc_mad > 10.0)
        )
        return is_cut, mc_mad, hist_l1

    def encode_frame_to_gop(
        self,
        y_pad: np.ndarray,
        u_pad: np.ndarray,
        v_pad: np.ndarray,
        is_pframe: int,
        quality: int,
        y_me_ready: bool = False,
    ) -> None:
        planes = (y_pad, u_pad, v_pad)
        lam_base = _vida_q_to_lambda(quality)
        cuda = self.cuda
        lib = self.bridge.lib

        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_u16_p = ctypes.POINTER(ctypes.c_uint16)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)

        for p_idx, arr in enumerate(planes):
            pw, ph, _, _, nt = self._plane_meta(p_idx)
            grid = ((nt + 3) // 4, 1, 1)
            if p_idx == 0:
                eff_lam = lam_base if is_pframe else lam_base * 0.45
            else:
                eff_lam = lam_base * 1.45 if is_pframe else lam_base * 0.70

            if is_pframe:
                if not (p_idx == 0 and y_me_ready):
                    cuda.htod(self.d_in_p[p_idx], arr)
                    cuda.record_event(self.ev0)
                    cuda.launch(
                        "hzv_modev12_me_plane_sm75", grid, (128, 1, 1),
                        [
                            self.d_in_p[p_idx], self.d_prev[p_idx],
                            self.d_prev_mvx[p_idx], self.d_prev_mvy[p_idx],
                            self.d_me_mvx[p_idx], self.d_me_mvy[p_idx], self.d_mc_sad,
                            ctypes.c_int(pw), ctypes.c_int(ph),
                            ctypes.c_float(float(eff_lam * 1.15)),
                            ctypes.c_int(self._has_prev_mv[p_idx]),
                        ],
                    )
                    cuda.record_event(self.ev1)
                    self.gpu_kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)
            else:
                cuda.htod(self.d_in_p[p_idx], arr)
                self._has_prev_mv[p_idx] = 0

            cuda.record_event(self.ev0)
            cuda.launch(
                "hzv_modev12_encode_plane_sm75", grid, (128, 1, 1),
                [
                    self.d_in_p[p_idx], self.d_prev[p_idx],
                    self.d_me_mvx[p_idx], self.d_me_mvy[p_idx],
                    self.d_prev_mvx[p_idx], self.d_prev_mvy[p_idx],
                    self.d_tiers, self.d_out_mvx[p_idx], self.d_out_mvy[p_idx],
                    self.d_dc_q, self.d_sb_mask, self.d_scales, self.d_ac_sym,
                    self.d_curr[p_idx],
                    ctypes.c_int(pw), ctypes.c_int(ph),
                    ctypes.c_float(float(eff_lam)),
                    ctypes.c_int(is_pframe),
                    ctypes.c_int(self._has_prev_mv[p_idx]),
                ],
            )
            cuda.record_event(self.ev1)

            cuda.dtoh(self.h_tiers, self.d_tiers, nt)
            cuda.dtoh(self.h_mv_dx, self.d_out_mvx[p_idx], nt)
            cuda.dtoh(self.h_mv_dy, self.d_out_mvy[p_idx], nt)
            cuda.dtoh(self.h_dc_q, self.d_dc_q, nt * 2)
            cuda.dtoh(self.h_sb_mask, self.d_sb_mask, nt)
            self.gpu_kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)

            tiers_f = self.h_tiers[:nt].copy()
            mvx_f = self.h_mv_dx[:nt].copy()
            mvy_f = self.h_mv_dy[:nt].copy()
            dc_f = self.h_dc_q[:nt].copy()
            sbm_f = self.h_sb_mask[:nt].copy()

            counts = np.bincount(tiers_f, minlength=6)
            for ti in range(6):
                self.tier_counts[ti] += int(counts[ti])

            gp = self._gop_planes[p_idx]
            gp["tiers"].append(tiers_f)
            gp["mv_dx"].append(mvx_f)
            gp["mv_dy"].append(mvy_f)
            gp["dc_q"].append(dc_f)
            gp["sb_mask"].append(sbm_f)

            if np.any(sbm_f):
                cuda.dtoh(self.h_scales, self.d_scales, nt * 4 * 2)
                cuda.dtoh(self.h_ac_sym, self.d_ac_sym, nt * 256)
                t_c0 = time.perf_counter()
                out_cnt = (ctypes.c_uint32 * 4)()
                rc = lib.hzv_v12_compact_frame(
                    nt,
                    sbm_f.ctypes.data_as(c_u8_p),
                    self.h_scales.ctypes.data_as(c_u16_p),
                    self.h_ac_sym.ctypes.data_as(c_u8_p),
                    self.h_b_sc[0].ctypes.data_as(c_u16_p), self.h_b_sy[0].ctypes.data_as(c_u8_p),
                    self.h_b_sc[1].ctypes.data_as(c_u16_p), self.h_b_sy[1].ctypes.data_as(c_u8_p),
                    self.h_b_sc[2].ctypes.data_as(c_u16_p), self.h_b_sy[2].ctypes.data_as(c_u8_p),
                    self.h_b_sc[3].ctypes.data_as(c_u16_p), self.h_b_sy[3].ctypes.data_as(c_u8_p),
                    ctypes.cast(out_cnt, c_u32_p),
                )
                self.c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0
                if rc != 0:
                    raise RuntimeError(f"hzv_v12_compact_frame rc={rc}")
                for b in range(4):
                    nb = int(out_cnt[b])
                    if nb > 0:
                        gp["b_sc"][b].append(self.h_b_sc[b][:nb].copy())
                        gp["b_sy"][b].append(self.h_b_sy[b][: nb * self._SB_SZ[b]].copy())
                        gp["n_b"][b] += nb

            # Cierre de bucle exacto: curr -> prev y MVs actuales -> prev_mv
            self.d_prev[p_idx], self.d_curr[p_idx] = self.d_curr[p_idx], self.d_prev[p_idx]
            self.d_prev_mvx[p_idx], self.d_out_mvx[p_idx] = self.d_out_mvx[p_idx], self.d_prev_mvx[p_idx]
            self.d_prev_mvy[p_idx], self.d_out_mvy[p_idx] = self.d_out_mvy[p_idx], self.d_prev_mvy[p_idx]
            self._has_prev_mv[p_idx] = 1 if is_pframe else 0

        self._gop_n_frames += 1

    def read_recon_from_gpu(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Descarga la reconstruccion actual (almacenada en d_prev tras el swap de cierre)."""
        y = np.empty((self.h, self.w), dtype=np.uint8)
        u = np.empty((self.hc, self.wc), dtype=np.uint8)
        v = np.empty((self.hc, self.wc), dtype=np.uint8)
        self.cuda.dtoh(y, self.d_prev[0], y.nbytes)
        self.cuda.dtoh(u, self.d_prev[1], u.nbytes)
        self.cuda.dtoh(v, self.d_prev[2], v.nbytes)
        return y, u, v

    def flush_gop(self) -> bytes:
        """Comprime el GOP acumulado de los 3 planos con C11 Range Coder + CRC-32 en payload HZV2."""
        nf = self._gop_n_frames
        if nf <= 0:
            return b""
        lib = self.bridge.lib
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_i16_p = ctypes.POINTER(ctypes.c_int16)
        c_u16_p = ctypes.POINTER(ctypes.c_uint16)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)

        blobs: list[bytes] = []
        for p_idx in range(3):
            _, _, nx, ny, nt = self._plane_meta(p_idx)
            gp = self._gop_planes[p_idx]
            t_c0 = time.perf_counter()

            tiers_all = np.ascontiguousarray(np.concatenate(gp["tiers"]), dtype=np.uint8)
            mvx_all = np.ascontiguousarray(np.concatenate(gp["mv_dx"]), dtype=np.int8)
            mvy_all = np.ascontiguousarray(np.concatenate(gp["mv_dy"]), dtype=np.int8)
            dc_all = np.ascontiguousarray(np.concatenate(gp["dc_q"]), dtype=np.int16)
            sbm_all = np.ascontiguousarray(np.concatenate(gp["sb_mask"]), dtype=np.uint8)

            n_b = gp["n_b"]
            b_sc_arrs = [
                np.ascontiguousarray(np.concatenate(gp["b_sc"][b]), dtype=np.uint16) if n_b[b] > 0 else None
                for b in range(4)
            ]
            b_sy_arrs = [
                np.ascontiguousarray(np.concatenate(gp["b_sy"][b]), dtype=np.uint8) if n_b[b] > 0 else None
                for b in range(4)
            ]
            n_b_c = (ctypes.c_uint32 * 4)(*n_b)

            raw_est = nf * nt * 8 + sum(n_b[b] * (4 + self._SB_SZ[b]) for b in range(4))
            out_cap = max(4096, int(raw_est * 1.5) + 4096)
            out_buf = np.empty(out_cap, dtype=np.uint8)
            sub_sz = HzvV12SubSizes()

            rc = lib.hzv_v12_encode_plane_gop(
                nf, ny, nx,
                tiers_all.ctypes.data_as(c_u8_p),
                mvx_all.ctypes.data_as(c_i8_p),
                mvy_all.ctypes.data_as(c_i8_p),
                dc_all.ctypes.data_as(c_i16_p),
                sbm_all.ctypes.data_as(c_u8_p),
                ctypes.cast(n_b_c, c_u32_p),
                b_sc_arrs[0].ctypes.data_as(c_u16_p) if b_sc_arrs[0] is not None else None,
                b_sy_arrs[0].ctypes.data_as(c_u8_p) if b_sy_arrs[0] is not None else None,
                b_sc_arrs[1].ctypes.data_as(c_u16_p) if b_sc_arrs[1] is not None else None,
                b_sy_arrs[1].ctypes.data_as(c_u8_p) if b_sy_arrs[1] is not None else None,
                b_sc_arrs[2].ctypes.data_as(c_u16_p) if b_sc_arrs[2] is not None else None,
                b_sy_arrs[2].ctypes.data_as(c_u8_p) if b_sy_arrs[2] is not None else None,
                b_sc_arrs[3].ctypes.data_as(c_u16_p) if b_sc_arrs[3] is not None else None,
                b_sy_arrs[3].ctypes.data_as(c_u8_p) if b_sy_arrs[3] is not None else None,
                out_buf.ctypes.data_as(c_u8_p),
                out_cap,
                ctypes.byref(sub_sz),
            )
            self.c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0
            if rc < 0:
                raise RuntimeError(f"hzv_v12_encode_plane_gop fallo rc={rc} (plane={p_idx})")
            self.substream_bytes["header_crc_bytes"] += int(sub_sz.header_crc_bytes)
            self.substream_bytes["tiers_bytes"] += int(sub_sz.tiers_bytes)
            self.substream_bytes["mv_bytes"] += int(sub_sz.mv_bytes)
            self.substream_bytes["dc_bytes"] += int(sub_sz.dc_bytes)
            self.substream_bytes["sb_scales_bytes"] += int(sub_sz.sb_scales_bytes)
            self.substream_bytes["ac_bytes"] += int(sub_sz.ac_bytes)
            blobs.append(out_buf[:rc].tobytes())

        self._reset_gop_buffers()
        return struct.pack("<IIII", nf, len(blobs[0]), len(blobs[1]), len(blobs[2])) + blobs[0] + blobs[1] + blobs[2]

    def decode_gop(self, gop_payload: bytes):
        """Decodifica un chunk HZV2 (verificando CRC-32) y genera (y_pad, u_pad, v_pad) por cuadro."""
        if len(gop_payload) < 16:
            raise ValueError("Payload HZV2 truncado en cabecera de GOP")
        nf, ly, lu, lv = struct.unpack_from("<IIII", gop_payload, 0)
        if 16 + ly + lu + lv != len(gop_payload) or nf == 0:
            raise ValueError("Longitudes inconsistentes en chunk HZV2")

        lib = self.bridge.lib
        cuda = self.cuda
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_i16_p = ctypes.POINTER(ctypes.c_int16)
        c_u16_p = ctypes.POINTER(ctypes.c_uint16)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)

        offs = (16, 16 + ly, 16 + ly + lu)
        lens = (ly, lu, lv)
        dec_planes: list[dict[str, Any]] = []

        for p_idx in range(3):
            _, _, nx, ny, nt = self._plane_meta(p_idx)
            p_arr = np.frombuffer(gop_payload, dtype=np.uint8, count=lens[p_idx], offset=offs[p_idx])

            t_c0 = time.perf_counter()
            p_nf = ctypes.c_uint32()
            p_ny = ctypes.c_uint32()
            p_nx = ctypes.c_uint32()
            p_nb = (ctypes.c_uint32 * 4)()
            rc = lib.hzv_v12_peek_plane_gop(
                p_arr.ctypes.data_as(c_u8_p), lens[p_idx],
                ctypes.byref(p_nf), ctypes.byref(p_ny), ctypes.byref(p_nx),
                ctypes.cast(p_nb, c_u32_p),
            )
            if rc == -2:
                raise ValueError(f"CRC-32 invalido en plano HZV2 (plane={p_idx})")
            if rc != 0:
                raise RuntimeError(f"hzv_v12_peek_plane_gop rc={rc}")
            if p_nf.value != nf or p_ny.value != ny or p_nx.value != nx:
                raise ValueError("Dimensiones HZV2 discrepantes en cabecera de plano")

            n_b = [int(p_nb[b]) for b in range(4)]
            tot_tiles = nf * nt
            tiers_all = np.empty(tot_tiles, dtype=np.uint8)
            mvx_all = np.empty(tot_tiles, dtype=np.int8)
            mvy_all = np.empty(tot_tiles, dtype=np.int8)
            dc_all = np.empty(tot_tiles, dtype=np.int16)
            sbm_all = np.empty(tot_tiles, dtype=np.uint8)
            b_sc = [np.empty(n_b[b], dtype=np.uint16) if n_b[b] > 0 else None for b in range(4)]
            b_sy = [np.empty(n_b[b] * self._SB_SZ[b], dtype=np.uint8) if n_b[b] > 0 else None for b in range(4)]
            sub_sz = HzvV12SubSizes()

            rc = lib.hzv_v12_decode_plane_gop(
                p_arr.ctypes.data_as(c_u8_p), lens[p_idx],
                nf, ny, nx,
                tiers_all.ctypes.data_as(c_u8_p),
                mvx_all.ctypes.data_as(c_i8_p),
                mvy_all.ctypes.data_as(c_i8_p),
                dc_all.ctypes.data_as(c_i16_p),
                sbm_all.ctypes.data_as(c_u8_p),
                ctypes.cast(p_nb, c_u32_p),
                b_sc[0].ctypes.data_as(c_u16_p) if b_sc[0] is not None else None,
                b_sy[0].ctypes.data_as(c_u8_p) if b_sy[0] is not None else None,
                b_sc[1].ctypes.data_as(c_u16_p) if b_sc[1] is not None else None,
                b_sy[1].ctypes.data_as(c_u8_p) if b_sy[1] is not None else None,
                b_sc[2].ctypes.data_as(c_u16_p) if b_sc[2] is not None else None,
                b_sy[2].ctypes.data_as(c_u8_p) if b_sy[2] is not None else None,
                b_sc[3].ctypes.data_as(c_u16_p) if b_sc[3] is not None else None,
                b_sy[3].ctypes.data_as(c_u8_p) if b_sy[3] is not None else None,
                ctypes.byref(sub_sz),
            )
            self.c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0
            if rc == -2:
                raise ValueError(f"CRC-32 invalido en plano HZV2 (plane={p_idx})")
            if rc != 0:
                raise RuntimeError(f"hzv_v12_decode_plane_gop rc={rc}")

            dec_planes.append({
                "tiers": tiers_all,
                "mv_dx": mvx_all,
                "mv_dy": mvy_all,
                "dc_q": dc_all,
                "sb_mask": sbm_all,
                "b_sc": b_sc,
                "b_sy": b_sy,
                "offs": (ctypes.c_uint32 * 4)(0, 0, 0, 0),
            })

        for fi in range(nf):
            is_pf = 0 if fi == 0 else 1
            out_p: list[np.ndarray] = []
            for p_idx in range(3):
                pw, ph, _, _, nt = self._plane_meta(p_idx)
                dp = dec_planes[p_idx]
                s0 = fi * nt
                s1 = s0 + nt

                tiers_f = np.ascontiguousarray(dp["tiers"][s0:s1])
                mvx_f = np.ascontiguousarray(dp["mv_dx"][s0:s1])
                mvy_f = np.ascontiguousarray(dp["mv_dy"][s0:s1])
                dc_f = np.ascontiguousarray(dp["dc_q"][s0:s1])
                sbm_f = np.ascontiguousarray(dp["sb_mask"][s0:s1])

                cuda.htod(self.d_tiers, tiers_f)
                cuda.htod(self.d_me_mvx[p_idx], mvx_f)
                cuda.htod(self.d_me_mvy[p_idx], mvy_f)
                cuda.htod(self.d_dc_q, dc_f)
                cuda.htod(self.d_sb_mask, sbm_f)

                if np.any(sbm_f):
                    t_c0 = time.perf_counter()
                    b_sc = dp["b_sc"]
                    b_sy = dp["b_sy"]
                    rc = lib.hzv_v12_expand_frame(
                        nt,
                        sbm_f.ctypes.data_as(c_u8_p),
                        b_sc[0].ctypes.data_as(c_u16_p) if b_sc[0] is not None else None,
                        b_sy[0].ctypes.data_as(c_u8_p) if b_sy[0] is not None else None,
                        b_sc[1].ctypes.data_as(c_u16_p) if b_sc[1] is not None else None,
                        b_sy[1].ctypes.data_as(c_u8_p) if b_sy[1] is not None else None,
                        b_sc[2].ctypes.data_as(c_u16_p) if b_sc[2] is not None else None,
                        b_sy[2].ctypes.data_as(c_u8_p) if b_sy[2] is not None else None,
                        b_sc[3].ctypes.data_as(c_u16_p) if b_sc[3] is not None else None,
                        b_sy[3].ctypes.data_as(c_u8_p) if b_sy[3] is not None else None,
                        ctypes.cast(dp["offs"], c_u32_p),
                        self.h_scales.ctypes.data_as(c_u16_p),
                        self.h_ac_sym.ctypes.data_as(c_u8_p),
                    )
                    self.c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0
                    if rc != 0:
                        raise RuntimeError(f"hzv_v12_expand_frame rc={rc}")
                    cuda.htod(self.d_scales, self.h_scales[: nt * 4])
                    cuda.htod(self.d_ac_sym, self.h_ac_sym[: nt * 256])

                grid = ((nt + 3) // 4, 1, 1)
                cuda.record_event(self.ev0)
                cuda.launch(
                    "hzv_modev12_decode_plane_sm75", grid, (128, 1, 1),
                    [
                        self.d_tiers,
                        self.d_me_mvx[p_idx], self.d_me_mvy[p_idx],
                        self.d_dc_q, self.d_sb_mask, self.d_scales, self.d_ac_sym,
                        self.d_prev[p_idx], self.d_curr[p_idx],
                        ctypes.c_int(pw), ctypes.c_int(ph), ctypes.c_int(is_pf),
                    ],
                )
                cuda.record_event(self.ev1)
                host_plane = np.empty((ph, pw), dtype=np.uint8)
                cuda.dtoh(host_plane, self.d_curr[p_idx], pw * ph)
                self.gpu_kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)

                out_p.append(host_plane)
                self.d_prev[p_idx], self.d_curr[p_idx] = self.d_curr[p_idx], self.d_prev[p_idx]

            yield out_p[0], out_p[1], out_p[2]


def extract_pcm16_pipe(path: pathlib.Path) -> tuple[np.ndarray, int, int, float]:
    """Decodifica el flujo de audio completo a PCM16 intercalado en memoria via pipe ffmpeg."""
    t0 = time.perf_counter()
    info = ffprobe_media(path)
    if not info["has_audio"]:
        return np.zeros((0, 2), dtype=np.int16), 44100, 2, 0.0
    ffmpeg, _ = find_ffmpeg_tools()
    sr = info["sample_rate"] or 44100
    ch = info["channels"] or 2
    cmd = [ffmpeg, "-v", "error", "-i", str(path), "-vn", "-ac", str(ch), "-ar", str(sr), "-f", "s16le", "-"]
    res = subprocess.run(cmd, capture_output=True, check=True)
    raw = res.stdout
    n_samples = len(raw) // (2 * ch)
    pcm = np.frombuffer(raw[: n_samples * 2 * ch], dtype=np.int16).reshape(n_samples, ch).copy()
    return pcm, sr, ch, (time.perf_counter() - t0) * 1000.0


def open_yuv420p_reader(path: pathlib.Path, info: dict[str, Any], prefer_cuvid: bool = True) -> subprocess.Popen[bytes]:
    """Abre un pipe de lectura rawvideo YUV420p priorizando h264_cuvid cuando aplica."""
    ffmpeg, _ = find_ffmpeg_tools()
    cmd = [ffmpeg, "-v", "error"]
    if prefer_cuvid and info.get("v_codec") == "h264":
        cmd += ["-c:v", "h264_cuvid"]
    cmd += ["-i", str(path), "-an", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=16 * 1024 * 1024)


def _mux_video_and_audio_mp4(
    yuv_gen_fn: Any,
    width: int,
    height: int,
    fps_num: int,
    fps_den: int,
    out_mp4: pathlib.Path,
    pcm_i16: np.ndarray | None,
    sample_rate: int,
    video_encoder: str = "auto",
    qp: int = 14,
) -> dict[str, Any]:
    """Codifica un flujo rawvideo YUV420p y opcionalmente multiplexa audio restaurado a MP4."""
    ffmpeg, _ = find_ffmpeg_tools()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav: pathlib.Path | None = None
    if pcm_i16 is not None and pcm_i16.shape[0] > 0:
        import wave

        tmp_wav = out_mp4.with_suffix(".tmp_audio.wav")
        with wave.open(str(tmp_wav), "wb") as wf:
            wf.setnchannels(int(pcm_i16.shape[1]) if pcm_i16.ndim == 2 else 1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(np.ascontiguousarray(pcm_i16, dtype=np.int16).tobytes())

    use_nvenc = video_encoder in ("auto", "nvenc")
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "yuv420p",
        "-s:v", f"{width}x{height}",
        "-r", f"{fps_num}/{fps_den}",
        "-i", "-",
    ]
    if tmp_wav is not None:
        cmd += ["-i", str(tmp_wav)]
    if use_nvenc:
        cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "constqp", "-qp", str(qp), "-pix_fmt", "yuv420p"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(qp), "-pix_fmt", "yuv420p"]
    if tmp_wav is not None:
        cmd += ["-c:a", "aac", "-b:a", "320k"]
    cmd += ["-movflags", "+faststart", str(out_mp4)]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    t_pipe = time.perf_counter()
    n_written = 0
    try:
        n_written = int(yuv_gen_fn(proc.stdin))
    finally:
        proc.stdin.close()
    stderr_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if tmp_wav is not None and tmp_wav.exists():
        tmp_wav.unlink()
    if rc != 0:
        raise RuntimeError(f"ffmpeg mux fallo (rc={rc}): {stderr_txt}")
    return {
        "frames_written": n_written,
        "mux_wall_ms": (time.perf_counter() - t_pipe) * 1000.0,
        "encoder": "h264_nvenc" if use_nvenc else "libx264",
        "qp": qp,
        "output_bytes": int(out_mp4.stat().st_size),
    }


def _split_yuv_batch(raw_frames: list[bytes], w: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convierte lista de buffers YUV420p planos a 3 arreglos [B, H, W], [B, Hc, Wc], [B, Hc, Wc]."""
    b = len(raw_frames)
    y_sz = w * h
    c_sz = (w // 2) * (h // 2)
    flat = np.frombuffer(b"".join(raw_frames), dtype=np.uint8).reshape(b, y_sz + 2 * c_sz)
    y = np.ascontiguousarray(flat[:, :y_sz].reshape(b, h, w))
    u = np.ascontiguousarray(flat[:, y_sz : y_sz + c_sz].reshape(b, h // 2, w // 2))
    v = np.ascontiguousarray(flat[:, y_sz + c_sz :].reshape(b, h // 2, w // 2))
    return y, u, v


def _pack_yuv_interleaved(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> bytes:
    b = y.shape[0]
    yf = y.reshape(b, -1)
    uf = u.reshape(b, -1)
    vf = v.reshape(b, -1)
    return np.concatenate([yf, uf, vf], axis=1).tobytes()


def run_reconstruct(
    in_path: pathlib.Path,
    out_mp4: pathlib.Path,
    preset: str = "instagram",
    batch_size: int = 32,
    video_encoder: str = "auto",
    prefer_cuvid: bool = True,
    qp: int = 14,
) -> dict[str, Any]:
    """Reconstruye video y audio comprimidos estilo Instagram mediante GPU sm_75 + DSP audio."""
    t_wall0 = time.perf_counter()
    info = ffprobe_media(in_path)
    w, h = info["width"], info["height"]
    frame_bytes = (w * h * 3) // 2

    pcm_restored = None
    audio_stats: dict[str, Any] = {}
    t_aud0 = time.perf_counter()
    if info["has_audio"]:
        pcm_in, sr, _, dec_ms = extract_pcm16_pipe(in_path)
        pcm_restored, a_stats = restore_heaac_stereo(pcm_in, sample_rate=sr)
        audio_stats = {"decode_ms": dec_ms, "sample_rate": sr, "samples": int(pcm_in.shape[0]), **a_stats}
    audio_wall_ms = (time.perf_counter() - t_aud0) * 1000.0

    stats_gpu: dict[str, Any] = {}
    with CudaSm75Runtime() as cuda:
        recon_gpu = FiberReconstructorGpu(cuda, w, h, max_batch=batch_size + 2, preset=preset)

        def stream_reconstructed(out_pipe: Any) -> int:
            proc_in = open_yuv420p_reader(in_path, info, prefer_cuvid=prefer_cuvid)
            assert proc_in.stdout is not None
            written = 0
            prev_raw: bytes | None = None
            buf: list[bytes] = []

            for _ in range(batch_size + 1):
                f = read_exact(proc_in.stdout, frame_bytes)
                if len(f) < frame_bytes:
                    break
                buf.append(f)

            while buf:
                take = min(batch_size, len(buf))
                has_next = len(buf) > take
                win_list: list[bytes] = []
                t_off = 0
                if prev_raw is not None:
                    win_list.append(prev_raw)
                    t_off = 1
                win_list.extend(buf[:take])
                if has_next:
                    win_list.append(buf[take])

                y_win, u_win, v_win = _split_yuv_batch(win_list, w, h)
                u_core = np.ascontiguousarray(u_win[t_off : t_off + take])
                v_core = np.ascontiguousarray(v_win[t_off : t_off + take])
                y_rec, u_rec, v_rec = recon_gpu.process_batch(y_win, u_core, v_core, t_off, take)
                out_pipe.write(_pack_yuv_interleaved(y_rec, u_rec, v_rec))
                written += take

                prev_raw = buf[take - 1]
                buf = buf[take:]
                while len(buf) < batch_size + 1:
                    f = read_exact(proc_in.stdout, frame_bytes)
                    if len(f) < frame_bytes:
                        break
                    buf.append(f)

            proc_in.stdout.close()
            rc_in = proc_in.wait()
            if rc_in != 0:
                err_in = proc_in.stderr.read().decode("utf-8", errors="replace") if proc_in.stderr else ""
                raise RuntimeError(f"ffmpeg lector fallo rc={rc_in}: {err_in}")
            return written

        mux_info = _mux_video_and_audio_mp4(
            stream_reconstructed, w, h, info["fps_num"], info["fps_den"], out_mp4,
            pcm_restored, info["sample_rate"] or 44100, video_encoder=video_encoder, qp=qp,
        )
        stats_gpu = {
            "gpu_guard": cuda.guard,
            "gpu_kernel_ms": recon_gpu.gpu_kernel_ms,
            "gpu_frames": recon_gpu.gpu_frames,
            "gpu_kernel_fps": (recon_gpu.gpu_frames * 1000.0 / recon_gpu.gpu_kernel_ms) if recon_gpu.gpu_kernel_ms > 0 else 0.0,
            "preset": preset,
        }

    total_wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    n_frames = mux_info["frames_written"]
    return {
        "input": str(in_path),
        "output": str(out_mp4),
        "width": w,
        "height": h,
        "fps": info["fps"],
        "frames": n_frames,
        "audio": audio_stats,
        "audio_wall_ms": audio_wall_ms,
        "video_gpu": stats_gpu,
        "mux": mux_info,
        "total_wall_ms": total_wall_ms,
        "end_to_end_fps": (n_frames * 1000.0 / total_wall_ms) if total_wall_ms > 0 else 0.0,
    }


def _pack_hzv_header(
    mode: int, has_audio: bool, width: int, height: int, fps_num: int, fps_den: int,
    total_frames: int, gop_size: int, sample_rate: int, channels: int, vida_q: int,
    audio_offset: int, bridge: HzvNativeBridge,
) -> bytes:
    raw48 = struct.pack(
        HZV_HDR_FMT,
        HZV_MAGIC, 1, mode, 0, 1 if has_audio else 0,
        width, height, fps_num, fps_den, total_frames, gop_size,
        sample_rate, channels, vida_q, audio_offset,
    )
    crc = bridge.crc32(raw48)
    return raw48 + struct.pack("<I", crc)


def _unpack_hzv_header(data: bytes, bridge: HzvNativeBridge) -> dict[str, Any]:
    if len(data) < HZV_HDR_BYTES:
        raise ValueError("Cabecera HZV1 incompleta")
    raw48 = data[:48]
    stored_crc = struct.unpack_from("<I", data, 48)[0]
    if bridge.crc32(raw48) != stored_crc:
        raise ValueError("CRC-32 invalido en cabecera global HZV1")
    fields = struct.unpack(HZV_HDR_FMT, raw48)
    if fields[0] != HZV_MAGIC or fields[1] != 1:
        raise ValueError(f"Firma/version HZV1 invalida: {fields[:2]}")
    return {
        "mode": fields[2],
        "pix_fmt": fields[3],
        "has_audio": bool(fields[4] & 1),
        "width": fields[5],
        "height": fields[6],
        "fps_num": fields[7],
        "fps_den": fields[8],
        "total_frames": fields[9],
        "gop_size": fields[10],
        "sample_rate": fields[11],
        "channels": fields[12],
        "vida_quality": fields[13],
        "audio_offset": fields[14],
    }


def _write_crc_chunk(f_out: Any, magic: bytes, payload: bytes, bridge: HzvNativeBridge) -> int:
    hdr = magic + struct.pack("<I", len(payload))
    # CRC cubre [magic + len + payload]
    crc = bridge.crc32(hdr + payload)
    f_out.write(hdr)
    f_out.write(payload)
    f_out.write(struct.pack("<I", crc))
    return 8 + len(payload) + 4


def _read_crc_chunk(f_in: Any, bridge: HzvNativeBridge) -> tuple[bytes, bytes] | None:
    hdr = f_in.read(8)
    if not hdr:
        return None
    if len(hdr) < 8:
        raise ValueError("Chunk HZV truncado en cabecera")
    magic = hdr[:4]
    plen = struct.unpack_from("<I", hdr, 4)[0]
    payload = f_in.read(plen)
    crc_raw = f_in.read(4)
    if len(payload) != plen or len(crc_raw) != 4:
        raise ValueError("Chunk HZV truncado en datos/CRC")
    stored_crc = struct.unpack("<I", crc_raw)[0]
    if bridge.crc32(hdr + payload) != stored_crc:
        raise ValueError(f"CRC-32 invalido en chunk {magic!r}")
    return magic, payload


def run_encode_hzv(
    in_path: pathlib.Path,
    out_hzv: pathlib.Path,
    mode: str = "vida",
    vida_quality: int = 80,
    gop_size: int | None = None,
    sub_gop: int = 15,
    max_frames: int = 0,
    prefer_cuvid: bool = True,
    track_inloop_sha256: bool = False,
) -> dict[str, Any]:
    """Codifica un video en `.hzv` (`vida` v1.2 HZV2, `vida-v11` HZVG o `lossless` Modo L + audio HZ2 lossless)."""
    t0 = time.perf_counter()
    info = ffprobe_media(in_path)
    w, h = info["width"], info["height"]
    frame_bytes = (w * h * 3) // 2
    bridge = HzvNativeBridge()
    if mode == "lossless":
        mode_id = HZV_MODE_L
    elif mode == "vida-v11":
        mode_id = HZV_MODE_V
    elif mode == "vida":
        mode_id = HZV_MODE_V12
    else:
        raise ValueError(f"Modo HZV desconocido: {mode}")

    if gop_size is None:
        gop_size = 150 if mode_id == HZV_MODE_V12 else 30
    out_hzv.parent.mkdir(parents=True, exist_ok=True)

    pcm_bytes_hz2 = b""
    pcm_raw_bytes = 0
    hz2_ms = 0.0
    if info["has_audio"]:
        pcm_in, sr, ch, _ = extract_pcm16_pipe(in_path)
        if max_frames > 0 and info["fps"] > 0:
            lim_samp = min(pcm_in.shape[0], int(round(max_frames / info["fps"] * sr)))
            pcm_in = np.ascontiguousarray(pcm_in[:lim_samp])
        pcm_raw_bytes = pcm_in.nbytes
        t_h0 = time.perf_counter()
        pcm_bytes_hz2 = bridge.hz2_encode(pcm_in, sr)
        hz2_ms = (time.perf_counter() - t_h0) * 1000.0
    else:
        sr, ch = 0, 0

    proc_in = open_yuv420p_reader(in_path, info, prefer_cuvid=prefer_cuvid)
    assert proc_in.stdout is not None

    total_frames = 0
    video_payload_bytes = 0
    video_chunk_bytes = 0
    cuda_guard: dict[str, Any] = {}
    gpu_kernel_ms = 0.0
    c_cpu_ms = 0.0
    tier_counts: list[int] = [0, 0, 0, 0, 0, 0] if mode_id == HZV_MODE_V12 else [0, 0, 0, 0]
    scene_cuts_detected = 0
    hzvg_chunks = 0
    hzv2_chunks = 0
    substream_bytes: dict[str, int] = {}
    inloop_hasher = hashlib.sha256() if track_inloop_sha256 else None
    if mode_id == HZV_MODE_V12:
        pad_w, pad_h = _modev12_padded_dims(w, h)
    elif mode_id == HZV_MODE_V:
        pad_w, pad_h = _modev_padded_dims(w, h)
    else:
        pad_w, pad_h = w, h

    with open(out_hzv, "w+b") as f_out:
        f_out.write(b"\x00" * HZV_HDR_BYTES)

        if mode_id == HZV_MODE_L:
            batch_limit = max(gop_size, 32)
            while True:
                frames_buf: list[bytes] = []
                for _ in range(batch_limit):
                    if max_frames > 0 and total_frames + len(frames_buf) >= max_frames:
                        break
                    fb = read_exact(proc_in.stdout, frame_bytes)
                    if len(fb) < frame_bytes:
                        break
                    frames_buf.append(fb)
                if not frames_buf:
                    break
                arr = np.frombuffer(b"".join(frames_buf), dtype=np.uint8).reshape(len(frames_buf), frame_bytes)
                t_c0 = time.perf_counter()
                blob = bridge.encode_lossless_batch(arr, w, h, gop_size=sub_gop)
                c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0
                video_payload_bytes += len(blob)
                video_chunk_bytes += _write_crc_chunk(f_out, b"HZLG", blob, bridge)
                total_frames += len(frames_buf)
        elif mode_id == HZV_MODE_V:
            pad_wc, pad_hc = pad_w // 2, pad_h // 2
            with CudaSm75Runtime() as cuda:
                cuda_guard = cuda.guard
                sess = ModeVGpuSession(cuda, bridge, pad_w, pad_h)
                while True:
                    gop_frames: list[bytes] = []
                    for _ in range(gop_size):
                        if max_frames > 0 and total_frames + len(gop_frames) >= max_frames:
                            break
                        fb = read_exact(proc_in.stdout, frame_bytes)
                        if len(fb) < frame_bytes:
                            break
                        gop_frames.append(fb)
                    if not gop_frames:
                        break
                    y_arr, u_arr, v_arr = _split_yuv_batch(gop_frames, w, h)
                    cur_chunks: list[bytes] = []
                    cur_count = 0
                    for i in range(len(gop_frames)):
                        if i > 0 and cur_count > 0:
                            diff_y = np.abs(y_arr[i].astype(np.int16) - y_arr[i - 1].astype(np.int16))
                            mad_y = float(np.mean(diff_y))
                            p90_y = float(np.percentile(diff_y, 90))
                            if mad_y > 14.0 or p90_y > 38.0:
                                gop_blob = struct.pack("<I", cur_count) + b"".join(cur_chunks)
                                video_payload_bytes += len(gop_blob)
                                video_chunk_bytes += _write_crc_chunk(f_out, b"HZVG", gop_blob, bridge)
                                hzvg_chunks += 1
                                scene_cuts_detected += 1
                                cur_chunks = []
                                cur_count = 0
                        is_pf = 0 if cur_count == 0 else 1
                        yi = _pad_plane_edge(y_arr[i], pad_h, pad_w)
                        ui = _pad_plane_edge(u_arr[i], pad_hc, pad_wc)
                        vi = _pad_plane_edge(v_arr[i], pad_hc, pad_wc)
                        f_blob = sess.encode_frame(yi, ui, vi, is_pf, vida_quality)
                        cur_chunks.append(struct.pack("<I", len(f_blob)))
                        cur_chunks.append(f_blob)
                        cur_count += 1
                    if cur_count > 0:
                        gop_blob = struct.pack("<I", cur_count) + b"".join(cur_chunks)
                        video_payload_bytes += len(gop_blob)
                        video_chunk_bytes += _write_crc_chunk(f_out, b"HZVG", gop_blob, bridge)
                        hzvg_chunks += 1
                    total_frames += len(gop_frames)

                gpu_kernel_ms = sess.gpu_kernel_ms
                c_cpu_ms = sess.c_pack_ms
                tier_counts = list(sess.tier_counts)
        else:
            # HZV v1.2.0 (HZV_MODE_V12 = 3, chunks HZV2, streaming GOP con detector MC+Hist)
            pad_wc, pad_hc = pad_w // 2, pad_h // 2
            wc, hc = w // 2, h // 2
            y_sz = w * h
            c_sz = wc * hc
            need_crop = (pad_w != w) or (pad_h != h)
            with CudaSm75Runtime() as cuda:
                cuda_guard = cuda.guard
                sess12 = ModeV12GpuSession(cuda, bridge, pad_w, pad_h)
                prev_y_orig: np.ndarray | None = None
                cur_gop_count = 0

                while True:
                    if max_frames > 0 and total_frames >= max_frames:
                        break
                    fb = read_exact(proc_in.stdout, frame_bytes)
                    if len(fb) < frame_bytes:
                        break
                    flat = np.frombuffer(fb, dtype=np.uint8)
                    y_orig = np.ascontiguousarray(flat[:y_sz].reshape(h, w))
                    u_orig = np.ascontiguousarray(flat[y_sz : y_sz + c_sz].reshape(hc, wc))
                    v_orig = np.ascontiguousarray(flat[y_sz + c_sz :].reshape(hc, wc))

                    y_pad = _pad_plane_edge(y_orig, pad_h, pad_w)
                    u_pad = _pad_plane_edge(u_orig, pad_hc, pad_wc)
                    v_pad = _pad_plane_edge(v_orig, pad_hc, pad_wc)

                    y_me_ready = False
                    if cur_gop_count >= gop_size:
                        gop_blob = sess12.flush_gop()
                        video_payload_bytes += len(gop_blob)
                        video_chunk_bytes += _write_crc_chunk(f_out, b"HZV2", gop_blob, bridge)
                        hzv2_chunks += 1
                        cur_gop_count = 0
                    elif cur_gop_count > 0 and prev_y_orig is not None:
                        is_cut, _, _ = sess12.check_scene_cut_and_me_y(y_pad, y_orig, prev_y_orig, vida_quality)
                        if is_cut:
                            gop_blob = sess12.flush_gop()
                            video_payload_bytes += len(gop_blob)
                            video_chunk_bytes += _write_crc_chunk(f_out, b"HZV2", gop_blob, bridge)
                            hzv2_chunks += 1
                            scene_cuts_detected += 1
                            cur_gop_count = 0
                        else:
                            y_me_ready = True

                    is_pf = 0 if cur_gop_count == 0 else 1
                    sess12.encode_frame_to_gop(y_pad, u_pad, v_pad, is_pf, vida_quality, y_me_ready=y_me_ready)

                    if inloop_hasher is not None:
                        ry, ru, rv = sess12.read_recon_from_gpu()
                        if need_crop:
                            ry = np.ascontiguousarray(ry[:h, :w])
                            ru = np.ascontiguousarray(ru[:hc, :wc])
                            rv = np.ascontiguousarray(rv[:hc, :wc])
                        inloop_hasher.update(ry.tobytes() + ru.tobytes() + rv.tobytes())

                    prev_y_orig = y_orig
                    cur_gop_count += 1
                    total_frames += 1

                if cur_gop_count > 0:
                    gop_blob = sess12.flush_gop()
                    video_payload_bytes += len(gop_blob)
                    video_chunk_bytes += _write_crc_chunk(f_out, b"HZV2", gop_blob, bridge)
                    hzv2_chunks += 1

                gpu_kernel_ms = sess12.gpu_kernel_ms
                c_cpu_ms = sess12.c_cpu_ms
                tier_counts = list(sess12.tier_counts)
                substream_bytes = dict(sess12.substream_bytes)

        proc_in.stdout.close()
        if max_frames > 0 and proc_in.poll() is None:
            proc_in.terminate()
        rc_in = proc_in.wait()
        if rc_in != 0 and max_frames == 0:
            err_in = proc_in.stderr.read().decode("utf-8", errors="replace") if proc_in.stderr else ""
            raise RuntimeError(f"ffmpeg lector fallo rc={rc_in}: {err_in}")

        audio_offset = 0
        audio_chunk_bytes = 0
        if pcm_bytes_hz2:
            audio_offset = f_out.tell()
            audio_chunk_bytes = _write_crc_chunk(f_out, b"HZAU", pcm_bytes_hz2, bridge)

        f_out.seek(0)
        hdr = _pack_hzv_header(
            mode_id, bool(pcm_bytes_hz2), w, h, info["fps_num"], info["fps_den"],
            total_frames, gop_size, sr, ch, vida_quality if mode_id in (HZV_MODE_V, HZV_MODE_V12) else 0,
            audio_offset, bridge,
        )
        f_out.write(hdr)

    total_ms = (time.perf_counter() - t0) * 1000.0
    file_bytes = int(out_hzv.stat().st_size)
    raw_yuv_bytes = total_frames * frame_bytes
    dur_s = total_frames / info["fps"] if info["fps"] > 0 else 1.0
    res: dict[str, Any] = {
        "input": str(in_path),
        "output": str(out_hzv),
        "version": HZV_VERSION,
        "mode": mode,
        "mode_id": mode_id,
        "width": w,
        "height": h,
        "padded_width": pad_w,
        "padded_height": pad_h,
        "frames": total_frames,
        "fps": info["fps"],
        "gop_size": gop_size,
        "scene_cuts_detected": scene_cuts_detected,
        "hzvg_chunks": hzvg_chunks,
        "hzv2_chunks": hzv2_chunks,
        "vida_quality": vida_quality if mode_id in (HZV_MODE_V, HZV_MODE_V12) else 0,
        "file_bytes": file_bytes,
        "header_bytes": HZV_HDR_BYTES,
        "video_bytes": video_chunk_bytes,
        "audio_hz2_bytes": audio_chunk_bytes,
        "raw_yuv_bytes": raw_yuv_bytes,
        "raw_pcm_bytes": pcm_raw_bytes,
        "video_ratio": (raw_yuv_bytes / max(1, video_chunk_bytes)),
        "audio_ratio": (pcm_raw_bytes / max(1, len(pcm_bytes_hz2))) if pcm_bytes_hz2 else 0.0,
        "video_mbps": (video_chunk_bytes * 8.0) / (dur_s * 1e6),
        "video_bpp": (video_chunk_bytes * 8.0) / max(1, total_frames * w * h),
        "tier_counts": tier_counts,
        "substream_bytes": substream_bytes,
        "gpu_kernel_ms": gpu_kernel_ms,
        "gpu_kernel_fps": (total_frames * 1000.0 / gpu_kernel_ms) if gpu_kernel_ms > 0 else 0.0,
        "c_cpu_ms": c_cpu_ms,
        "hz2_audio_ms": hz2_ms,
        "total_wall_ms": total_ms,
        "end_to_end_fps": (total_frames * 1000.0 / total_ms) if total_ms > 0 else 0.0,
        "realtime_x": ((total_frames / info["fps"]) * 1000.0 / total_ms) if total_ms > 0 else 0.0,
        "gpu_guard": cuda_guard,
    }
    if inloop_hasher is not None:
        res["inloop_yuv_sha256"] = inloop_hasher.hexdigest()
    return res


def run_decode_hzv(
    in_hzv: pathlib.Path,
    out_mp4: pathlib.Path | None = None,
    out_raw_yuv: pathlib.Path | None = None,
    out_wav: pathlib.Path | None = None,
    video_encoder: str = "auto",
    qp: int = 14,
) -> dict[str, Any]:
    """Decodifica `.hzv` (Modo L, Modo V v1.1 HZVG o Modo V v1.2 HZV2) verificando todos los CRC-32."""
    t0 = time.perf_counter()
    bridge = HzvNativeBridge()

    with open(in_hzv, "rb") as f_in:
        hdr = _unpack_hzv_header(f_in.read(HZV_HDR_BYTES), bridge)
        w, h = hdr["width"], hdr["height"]

        pcm_decoded = None
        hz2_dec_ms = 0.0
        if hdr["has_audio"] and hdr["audio_offset"] > 0:
            cur_pos = f_in.tell()
            f_in.seek(hdr["audio_offset"])
            achunk = _read_crc_chunk(f_in, bridge)
            if achunk is None or achunk[0] != b"HZAU":
                raise ValueError("Chunk de audio HZAU faltante o invalido")
            t_a0 = time.perf_counter()
            pcm_decoded, sr_dec = bridge.hz2_decode(achunk[1])
            hz2_dec_ms = (time.perf_counter() - t_a0) * 1000.0
            if sr_dec != hdr["sample_rate"]:
                raise ValueError(f"Sample rate audio discrepante: {sr_dec} != {hdr['sample_rate']}")
            f_in.seek(cur_pos)

        if out_wav is not None and pcm_decoded is not None:
            import wave

            out_wav.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(out_wav), "wb") as wf:
                wf.setnchannels(hdr["channels"])
                wf.setsampwidth(2)
                wf.setframerate(hdr["sample_rate"])
                wf.writeframes(pcm_decoded.tobytes())

        decoded_frames = 0
        gpu_kernel_ms = 0.0
        c_cpu_ms = 0.0
        hasher = hashlib.sha256()

        def emit_decoded_frames(out_stream: Any | None) -> int:
            nonlocal decoded_frames, gpu_kernel_ms, c_cpu_ms
            end_pos = hdr["audio_offset"] if hdr["has_audio"] else os.path.getsize(in_hzv)
            if hdr["mode"] == HZV_MODE_L:
                while f_in.tell() < end_pos:
                    chunk = _read_crc_chunk(f_in, bridge)
                    if chunk is None:
                        break
                    magic, payload = chunk
                    if magic != b"HZLG":
                        raise ValueError(f"Chunk inesperado en Modo L: {magic!r}")
                    n_gframes = struct.unpack_from("<I", payload, 4)[0]
                    t_c0 = time.perf_counter()
                    arr = bridge.decode_lossless_batch(payload, n_gframes, w, h)
                    c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0
                    raw_b = arr.tobytes()
                    hasher.update(raw_b)
                    if out_stream is not None:
                        out_stream.write(raw_b)
                    decoded_frames += n_gframes
            elif hdr["mode"] == HZV_MODE_V:
                pad_w, pad_h = _modev_padded_dims(w, h)
                hc, wc = h // 2, w // 2
                need_crop = (pad_w != w) or (pad_h != h)
                with CudaSm75Runtime() as cuda:
                    sess = ModeVGpuSession(cuda, bridge, pad_w, pad_h)
                    while f_in.tell() < end_pos:
                        chunk = _read_crc_chunk(f_in, bridge)
                        if chunk is None:
                            break
                        magic, payload = chunk
                        if magic != b"HZVG":
                            raise ValueError(f"Chunk inesperado en Modo V v1.1: {magic!r}")
                        n_gframes = struct.unpack_from("<I", payload, 0)[0]
                        pos = 4
                        for i in range(n_gframes):
                            fl = struct.unpack_from("<I", payload, pos)[0]
                            pos += 4
                            y, u, v = sess.decode_frame(payload[pos : pos + fl], 0 if i == 0 else 1)
                            pos += fl
                            if need_crop:
                                y = np.ascontiguousarray(y[:h, :w])
                                u = np.ascontiguousarray(u[:hc, :wc])
                                v = np.ascontiguousarray(v[:hc, :wc])
                            raw_f = y.tobytes() + u.tobytes() + v.tobytes()
                            hasher.update(raw_f)
                            if out_stream is not None:
                                out_stream.write(raw_f)
                            decoded_frames += 1
                    gpu_kernel_ms = sess.gpu_kernel_ms
                    c_cpu_ms = sess.c_pack_ms
            elif hdr["mode"] == HZV_MODE_V12:
                pad_w, pad_h = _modev12_padded_dims(w, h)
                hc, wc = h // 2, w // 2
                need_crop = (pad_w != w) or (pad_h != h)
                with CudaSm75Runtime() as cuda:
                    sess12 = ModeV12GpuSession(cuda, bridge, pad_w, pad_h)
                    while f_in.tell() < end_pos:
                        chunk = _read_crc_chunk(f_in, bridge)
                        if chunk is None:
                            break
                        magic, payload = chunk
                        if magic != b"HZV2":
                            raise ValueError(f"Chunk inesperado en Modo V v1.2: {magic!r}")
                        for y, u, v in sess12.decode_gop(payload):
                            if need_crop:
                                y = np.ascontiguousarray(y[:h, :w])
                                u = np.ascontiguousarray(u[:hc, :wc])
                                v = np.ascontiguousarray(v[:hc, :wc])
                            raw_f = y.tobytes() + u.tobytes() + v.tobytes()
                            hasher.update(raw_f)
                            if out_stream is not None:
                                out_stream.write(raw_f)
                            decoded_frames += 1
                    gpu_kernel_ms = sess12.gpu_kernel_ms
                    c_cpu_ms = sess12.c_cpu_ms
            else:
                raise ValueError(f"Modo HZV no soportado en cabecera: {hdr['mode']}")
            return decoded_frames

        mux_info: dict[str, Any] = {}
        if out_mp4 is not None:
            mux_info = _mux_video_and_audio_mp4(
                emit_decoded_frames, w, h, hdr["fps_num"], hdr["fps_den"],
                out_mp4, pcm_decoded, hdr["sample_rate"] or 44100, video_encoder=video_encoder, qp=qp,
            )
        elif out_raw_yuv is not None:
            out_raw_yuv.parent.mkdir(parents=True, exist_ok=True)
            with open(out_raw_yuv, "wb") as f_raw:
                emit_decoded_frames(f_raw)
        else:
            emit_decoded_frames(None)

    if decoded_frames != hdr["total_frames"]:
        raise ValueError(f"Conteo de cuadros decodificados ({decoded_frames}) != cabecera ({hdr['total_frames']})")

    total_ms = (time.perf_counter() - t0) * 1000.0
    fps = hdr["fps_num"] / hdr["fps_den"]
    mode_name = "lossless" if hdr["mode"] == HZV_MODE_L else ("vida-v11" if hdr["mode"] == HZV_MODE_V else "vida")
    return {
        "input": str(in_hzv),
        "mode": mode_name,
        "mode_id": hdr["mode"],
        "width": w,
        "height": h,
        "frames": decoded_frames,
        "yuv_sha256": hasher.hexdigest(),
        "pcm_sha256": hashlib.sha256(pcm_decoded.tobytes()).hexdigest() if pcm_decoded is not None else "",
        "crc_all_passed": True,
        "gpu_kernel_ms": gpu_kernel_ms,
        "gpu_kernel_fps": (decoded_frames * 1000.0 / gpu_kernel_ms) if gpu_kernel_ms > 0 else 0.0,
        "c_cpu_ms": c_cpu_ms,
        "hz2_decode_ms": hz2_dec_ms,
        "total_wall_ms": total_ms,
        "end_to_end_fps": (decoded_frames * 1000.0 / total_ms) if total_ms > 0 else 0.0,
        "realtime_x": ((decoded_frames / fps) * 1000.0 / total_ms) if total_ms > 0 else 0.0,
        "mux": mux_info,
    }


def measure_hzv_quality_streaming(
    ref_mp4: pathlib.Path,
    hzv_path: pathlib.Path,
    prefer_cuvid: bool = True,
) -> dict[str, Any]:
    """Mide PSNR_Y (pooled/mean/min), PSNR_U, PSNR_V y SHA-256 en streaming RAM (0 archivos .yuv en disco)."""
    info = ffprobe_media(ref_mp4)
    bridge = HzvNativeBridge()
    with open(hzv_path, "rb") as f_in:
        hdr = _unpack_hzv_header(f_in.read(HZV_HDR_BYTES), bridge)
        w, h = hdr["width"], hdr["height"]
        wc, hc = w // 2, h // 2
        y_sz = w * h
        c_sz = wc * hc
        frame_bytes = y_sz + 2 * c_sz
        end_pos = hdr["audio_offset"] if hdr["has_audio"] else os.path.getsize(hzv_path)

        proc_ref = open_yuv420p_reader(ref_mp4, info, prefer_cuvid=prefer_cuvid)
        assert proc_ref.stdout is not None

        sum_se_y = 0.0
        sum_se_u = 0.0
        sum_se_v = 0.0
        psnr_y_frames: list[float] = []
        hasher = hashlib.sha256()
        n_frames = 0

        def _accum_frame(dy: np.ndarray, du: np.ndarray, dv: np.ndarray) -> None:
            nonlocal sum_se_y, sum_se_u, sum_se_v, n_frames
            fb = read_exact(proc_ref.stdout, frame_bytes)
            if len(fb) < frame_bytes:
                raise RuntimeError(f"Referencia truncada en cuadro {n_frames}")
            flat = np.frombuffer(fb, dtype=np.uint8)
            ry = flat[:y_sz].reshape(h, w)
            ru = flat[y_sz : y_sz + c_sz].reshape(hc, wc)
            rv = flat[y_sz + c_sz :].reshape(hc, wc)

            diff_y = ry.astype(np.int32) - dy.astype(np.int32)
            diff_u = ru.astype(np.int32) - du.astype(np.int32)
            diff_v = rv.astype(np.int32) - dv.astype(np.int32)
            se_y = float(np.sum(diff_y * diff_y, dtype=np.int64))
            se_u = float(np.sum(diff_u * diff_u, dtype=np.int64))
            se_v = float(np.sum(diff_v * diff_v, dtype=np.int64))
            sum_se_y += se_y
            sum_se_u += se_u
            sum_se_v += se_v
            mse_f = se_y / float(y_sz)
            psnr_y_frames.append(99.0 if mse_f <= 1e-12 else float(10.0 * math.log10((255.0 ** 2) / mse_f)))
            hasher.update(dy.tobytes() + du.tobytes() + dv.tobytes())
            n_frames += 1

        try:
            if hdr["mode"] == HZV_MODE_V12:
                pad_w, pad_h = _modev12_padded_dims(w, h)
                need_crop = (pad_w != w) or (pad_h != h)
                with CudaSm75Runtime() as cuda:
                    sess12 = ModeV12GpuSession(cuda, bridge, pad_w, pad_h)
                    while f_in.tell() < end_pos:
                        chunk = _read_crc_chunk(f_in, bridge)
                        if chunk is None:
                            break
                        magic, payload = chunk
                        if magic != b"HZV2":
                            raise ValueError(f"Chunk inesperado en Modo V v1.2: {magic!r}")
                        for y, u, v in sess12.decode_gop(payload):
                            if need_crop:
                                y = np.ascontiguousarray(y[:h, :w])
                                u = np.ascontiguousarray(u[:hc, :wc])
                                v = np.ascontiguousarray(v[:hc, :wc])
                            _accum_frame(y, u, v)
            elif hdr["mode"] == HZV_MODE_V:
                pad_w, pad_h = _modev_padded_dims(w, h)
                need_crop = (pad_w != w) or (pad_h != h)
                with CudaSm75Runtime() as cuda:
                    sess = ModeVGpuSession(cuda, bridge, pad_w, pad_h)
                    while f_in.tell() < end_pos:
                        chunk = _read_crc_chunk(f_in, bridge)
                        if chunk is None:
                            break
                        magic, payload = chunk
                        if magic != b"HZVG":
                            raise ValueError(f"Chunk inesperado en Modo V v1.1: {magic!r}")
                        n_gf = struct.unpack_from("<I", payload, 0)[0]
                        pos = 4
                        for i in range(n_gf):
                            fl = struct.unpack_from("<I", payload, pos)[0]
                            pos += 4
                            y, u, v = sess.decode_frame(payload[pos : pos + fl], 0 if i == 0 else 1)
                            pos += fl
                            if need_crop:
                                y = np.ascontiguousarray(y[:h, :w])
                                u = np.ascontiguousarray(u[:hc, :wc])
                                v = np.ascontiguousarray(v[:hc, :wc])
                            _accum_frame(y, u, v)
            else:
                raise ValueError("measure_hzv_quality_streaming soporta Modo V v1.1 y v1.2")
        finally:
            proc_ref.stdout.close()
            if proc_ref.poll() is None:
                proc_ref.terminate()
            proc_ref.wait()

    mse_y_pool = sum_se_y / max(1.0, float(n_frames * y_sz))
    mse_u_pool = sum_se_u / max(1.0, float(n_frames * c_sz))
    mse_v_pool = sum_se_v / max(1.0, float(n_frames * c_sz))
    psnr_y_pool = 99.0 if mse_y_pool <= 1e-12 else float(10.0 * math.log10((255.0 ** 2) / mse_y_pool))
    psnr_u_pool = 99.0 if mse_u_pool <= 1e-12 else float(10.0 * math.log10((255.0 ** 2) / mse_u_pool))
    psnr_v_pool = 99.0 if mse_v_pool <= 1e-12 else float(10.0 * math.log10((255.0 ** 2) / mse_v_pool))
    return {
        "frames": n_frames,
        "psnr_y_pooled_db": psnr_y_pool,
        "psnr_y_mean_frame_db": float(np.mean(psnr_y_frames)) if psnr_y_frames else 0.0,
        "psnr_y_min_frame_db": float(np.min(psnr_y_frames)) if psnr_y_frames else 0.0,
        "psnr_u_db": psnr_u_pool,
        "psnr_v_db": psnr_v_pool,
        "yuv_sha256": hasher.hexdigest(),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="hzv", description=f"Codec y Reconstructor HZV v{HZV_VERSION} (VIDA + HZ2 + sm_75)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s_rec = sub.add_parser("reconstruct", help="Reconstruye video y audio comprimidos (Instagram -> MP4)")
    s_rec.add_argument("input", type=pathlib.Path)
    s_rec.add_argument("output", type=pathlib.Path)
    s_rec.add_argument("--preset", choices=sorted(RECON_PRESETS), default="instagram")
    s_rec.add_argument("--batch-size", type=int, default=32)
    s_rec.add_argument("--encoder", choices=["auto", "nvenc", "x264"], default="auto")
    s_rec.add_argument("--profile", choices=["master", "balanced", "compact"], default=None)
    s_rec.add_argument("--qp", type=int, default=None, help="QP explicito (default balanced=14; sobreescribe --profile)")

    s_enc = sub.add_parser("encode", help="Codifica video+audio al formato nativo de bits .hzv")
    s_enc.add_argument("input", type=pathlib.Path)
    s_enc.add_argument("output", type=pathlib.Path)
    s_enc.add_argument("--mode", choices=["vida", "vida-v11", "lossless"], default="vida")
    s_enc.add_argument("--vida-q", type=int, default=80)
    s_enc.add_argument("--gop", type=int, default=None, help="GOP (default 150 en vida v1.2, 30 en lossless/vida-v11)")
    s_enc.add_argument("--max-frames", type=int, default=0)

    s_dec = sub.add_parser("decode", help="Decodifica y verifica .hzv hacia MP4 / YUV / solo verificacion")
    s_dec.add_argument("input", type=pathlib.Path)
    s_dec.add_argument("--out-mp4", type=pathlib.Path, default=None)
    s_dec.add_argument("--out-yuv", type=pathlib.Path, default=None)
    s_dec.add_argument("--out-wav", type=pathlib.Path, default=None)
    s_dec.add_argument("--profile", choices=["master", "balanced", "compact"], default=None)
    s_dec.add_argument("--qp", type=int, default=None, help="QP explicito (default balanced=14; sobreescribe --profile)")

    s_ver = sub.add_parser("verify", help="Ejecuta la suite de verificacion algebraica, lossless, CRC, Test A, v1.1 y v1.2")
    s_ver.add_argument("--json-out", type=pathlib.Path, default=ROOT / "out" / "hzv_verification_report_v12.json")

    s_ben = sub.add_parser("bench", help="Corre el benchmark v1.2.0 completo sobre el video de referencia")
    s_ben.add_argument("input", type=pathlib.Path)
    s_ben.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "out")
    s_ben.add_argument("--vida-q", type=int, default=80)
    s_ben.add_argument("--gop", type=int, default=150)
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    if args.cmd == "reconstruct":
        eff_qp = _resolve_qp(args.qp, args.profile)
        res = run_reconstruct(
            args.input, args.output, preset=args.preset, batch_size=args.batch_size,
            video_encoder=args.encoder, qp=eff_qp,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "encode":
        res = run_encode_hzv(
            args.input, args.output, mode=args.mode, vida_quality=args.vida_q,
            gop_size=args.gop, max_frames=args.max_frames,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "decode":
        eff_qp = _resolve_qp(args.qp, args.profile)
        res = run_decode_hzv(args.input, out_mp4=args.out_mp4, out_raw_yuv=args.out_yuv, out_wav=args.out_wav, qp=eff_qp)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "verify":
        import tests.verify_hzv as vh  # noqa: PLC0415

        return vh.run_all_and_exit(args.json_out)
    if args.cmd == "bench":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        vida_hzv = args.out_dir / "numb_tarot_vida_v12.hzv"
        r_enc = run_encode_hzv(
            args.input, vida_hzv, mode="vida", vida_quality=args.vida_q,
            gop_size=args.gop, track_inloop_sha256=True,
        )
        r_dec = run_decode_hzv(vida_hzv)
        r_qual = measure_hzv_quality_streaming(args.input, vida_hzv)
        zero_drift = (r_enc.get("inloop_yuv_sha256") == r_dec.get("yuv_sha256")) and (
            r_dec.get("yuv_sha256") == r_qual.get("yuv_sha256")
        )
        report = {
            "version": HZV_VERSION,
            "encode_vida_v12": r_enc,
            "decode_vida_v12": r_dec,
            "modo_v12_quality_vs_input": {
                **r_qual,
                "max_abs_pixel_diff": 0 if zero_drift else -1,
                "closed_loop_sha256_exact": zero_drift,
            },
        }
        (args.out_dir / "hzv_full_benchmark_v12.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
